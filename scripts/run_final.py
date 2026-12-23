"""Check the preregistered panel. Only --score constructs and evaluates the holdout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from driving.features import sha256
from driving.holdout import (
    MANIFEST,
    holdout_inputs,
    predict_panel,
    prediction_rows,
    preflight,
    score_panel,
)
from driving.study import write_report

OUTPUT = Path("results/final")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score and OUTPUT.exists():
        parser.error("Final output already exists. Review the saved results.")
    torch.set_num_threads(1)
    panel, modes, source = preflight()
    print(f"Verified {len(panel)} checkpoints and training modes {modes}.")
    if not args.score:
        return
    torch.set_num_threads(4)
    start = perf_counter()
    data, times = holdout_inputs(source)
    prepared = perf_counter()
    torch.set_num_threads(1)
    predictions = predict_panel(panel, modes, data)
    predicted = perf_counter()
    report = {
        "source": source,
        "manifest_sha256": sha256(MANIFEST),
        "windows": len(data),
        "images": len(data.embeddings),
        "preparation_seconds": prepared - start,
        "prediction_seconds": predicted - prepared,
        "models": score_panel(data, predictions),
    }
    rows = list(prediction_rows(data, times, predictions))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "predictions.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_report(OUTPUT / "metrics.json", report)
    print(f"Saved {len(predictions)} prediction sets on {len(data)} windows in {OUTPUT}.")


if __name__ == "__main__":
    main()

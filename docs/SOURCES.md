# Source and design notes

Reviewed on 21 December 2026. The links identify the upstream implementations consulted. No third-party source files are vendored.

## Data and tooling

[nuScenes](https://arxiv.org/abs/1903.11027) by Caesar et al. provides the observations. The [official tutorial](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html) points to the [mini archive](https://www.nuscenes.org/data/v1.0-mini.tgz). This specific object was 4,167,696,325 bytes on inspection. Keep raw and processed sensor data local and check the [dataset terms](https://www.nuscenes.org/terms-of-use) before any redistribution. The SDK license is separate.

Use [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit/tree/b40adc467b919192899405d9b77871afee8efa07), installed release 1.2.0. [Apache 2.0](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/LICENSE.txt), copyright 2021 Motional. [Schema](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/docs/schema_nuscenes.md) and [reverse index](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/nuscenes.py) establish how a sample gets its sensor-token lookup. Follow the sample chain, join the front keyframe to its own ego pose, and record the actual timestamps. Position is in meters and quaternion order is w, x, y, z. A 2 Hz sample cadence does not guarantee equal time gaps.

The [official mini split](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/utils/splits.py) offers eight training scenes and two validation scenes for debugging. Our [custom split](../configs/mini_split.toml) holds both mini_val scenes for final project testing and divides mini_train into six fit and two dev scenes. We audited source logs and fixed the manifest before generating behavior labels. The limited scene count constrains generalization claims.

The local SHA-256 for the official full archive is `943037abbb3b26b3070dc76504a43eb440503b00baf9ac2f1538d9c03fc9298f`. We independently checked that materializing from a 608 MiB prefix and from the complete file produced the same 421-entry file inventory. These are project integrity checks, separate from publisher signatures.

## Modeling and experiments

[OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) · Radford et al., [ICML 2021](https://arxiv.org/abs/2103.00020). The Python package is pinned to this commit. [MIT license](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE), copyright 2021 OpenAI. Use the authors' preprocessing and ViT-B/32 weights. The [loader](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) names the checkpoint by its SHA-256, `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`. Its archive needs a working torch.jit.load even in eager mode. Keep one verified copy in a configurable local cache. Never include the weights in Git.

[Is Ego Status All You Need?](https://arxiv.org/abs/2312.03031) motivates a state-only control. It studies open-loop planning. This project instead defines two categorical behavior targets and tests whether visual features help beyond causal ego history. These are proxy labels derived from motion.

[LESS](https://github.com/princeton-nlp/LESS/tree/8abf9628b9a814ac3045445eebc8ba3c908fdc78) · Xia et al., [ICML 2024](https://arxiv.org/abs/2402.04333). [MIT license](https://github.com/princeton-nlp/LESS/blob/8abf9628b9a814ac3045445eebc8ba3c908fdc78/LICENSE), copyright 2021 Princeton Natural Language Processing. Its instruction-tuning workflow warms up a model, stores [projected gradient representations](https://github.com/princeton-nlp/LESS/blob/8abf9628b9a814ac3045445eebc8ba3c908fdc78/less/data_selection/collect_grad_reps.py) and [weights train–target inner products across checkpoints](https://github.com/princeton-nlp/LESS/blob/8abf9628b9a814ac3045445eebc8ba3c908fdc78/less/data_selection/matching.py). The documented recipe uses Adam-based train representations and SGD target gradients. It depends on an older LLM/LoRA stack including traker. We borrow the research question. Random, balanced and hard-example selectors are independent controls. A future head-gradient approximation must be labeled LESS-inspired.

[SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) is an optional Apache 2.0 checkpoint from Hugging Face. See the [SmolVLM paper](https://arxiv.org/abs/2504.05299). Its model.safetensors endpoint advertised 2,029,990,624 bytes. Training also needs activation and optimizer memory. No download, inference or LoRA run is claimed.

## Local work

Runtime setup, acquisition utilities, tests and project protocol are local work. The labeling rules, causal window builder, model heads, visual controls and fixed-budget selection experiments were implemented locally. See the [development reports](../experiments/README.md). Credit the data, SDK, encoder and research ideas in any report.

## Argoverse 2 Sensor

[Argoverse 2](https://www.argoverse.org/av2.html) data © 2021 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Review the [terms of use](https://www.argoverse.org/about.html#terms-of-use) before use. This project uses the data for local noncommercial research. [Wilson et al., NeurIPS Datasets and Benchmarks](https://arxiv.org/abs/2301.00493) describe the sensors and coverage. The Sensor dataset has 1,000 scenarios from six US cities. The Motion Forecasting collection is a different dataset.

Follow the authors' [public S3 instructions](https://argoverse.github.io/user-guide/getting_started.html) and [sensor schema](https://github.com/argoverse/user-guide/blob/main/guide/src/datasets/sensor.md). Restrict access to Sensor train. Read the city and camera inventory from object listings, vehicle poses from city_SE3_egovehicle.feather and only selected ring_front_center JPEGs. The ring front-center images are portrait. The inherited CLIP center crop can discard vertical context. We subsample the camera stream to 2 Hz, derive motion proxy labels and report local comparisons. This experiment has no official benchmark status. No dataset files, derived labels, features or trained weights are distributed.

The [factorial protocol](../experiments/av2_protocol.md) is local work. The reading on ego-state shortcuts and DRIVING_RESEARCH_PLAN.md inform future studies. Independent research directions include [scaling-aware data selection](https://arxiv.org/abs/2604.08366) and [CausalVAD](https://openaccess.thecvf.com/content/CVPR2026/papers/Tang_CausalVAD_De-confounding_End-to-End_Autonomous_Driving_via_Causal_Intervention_CVPR_2026_paper.pdf). Neither method was implemented here.

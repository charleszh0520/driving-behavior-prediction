# Secondary control for the AV2 fused selection run

Prespecified before fitting the AV2 fusion panel. The main question and [decision rule](diversity_fused_protocol.md) stay unchanged. To separate changes in the training examples from changes in the final predictor, train one additional set of fused classifiers using the saved Diverse Hard subsets from the [state-only panel](diversity.md). There are 288 fits (4 folds × 12 selections × 2 budgets × 3 fitting seeds), with the same 390 updates and data order. Do not rerank or retrain on any validation outcomes.

Require the same pool, splits, seeds, grouping and pilot rows. Verify that Random and Diversity select identical rows across model families. Compare the following paired differences in pooled macro-F1 using the same spatial bootstrap and fitting seeds as the main study.

- Fused minus state on the identical Random subsets.
- Fused minus state on the identical state-mined subsets.
- Fused mining minus state mining with the final model fixed to fusion.
- The difference in Diverse Hard gains over Random between the two pipelines.

Report this control separately. These comparisons are descriptive. They do not change the primary verdict or identify a unique causal mechanism.

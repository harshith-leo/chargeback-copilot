# ML Model Comparison Table (Synthetic Demo Estimate)

- **Splits (chronological)**: train=1800, val=600, test=600
- **Selected model (by validation PR-AUC, Brier tie-break)**: `xgboost` (calibrated=False)
- **Test set report (evaluated once for chosen model)**: PR-AUC=`0.8780`, Brier=`0.1579`, single-row latency=`0.373 ms`

| Model | Status | Calibrated | Val PR-AUC | Val Brier | Val Batch Latency (ms) | Val Single Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `logistic_regression` | evaluated | False | 0.8871 | 0.1628 | 0.29 | 0.184 |
| `xgboost` | evaluated | False | 0.8975 | 0.1541 | 1.61 | 0.298 |
| `tabpfn` | skipped (TABPFN_TOKEN unset) | False | N/A | N/A | N/A | N/A |

> Note: All scores are computed on synthetic historical cases and labeled `synthetic demo estimate`.

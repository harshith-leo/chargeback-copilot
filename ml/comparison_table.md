# ML Model Comparison Table (Synthetic Demo Estimate)

- **Splits (chronological)**: train=1800, val=600, test=600
- **Selected model (by validation PR-AUC, Brier tie-break)**: `tabpfn` (calibrated=False)
- **Test set report (evaluated once for chosen model)**: PR-AUC=`0.8882`, Brier=`0.1515`, single-row latency=`74.304 ms`

| Model | Status | Calibrated | Val PR-AUC | Val Brier | Val Batch Latency (ms) | Val Single Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `logistic_regression` | evaluated | False | 0.8871 | 0.1628 | 0.21 | 0.161 |
| `xgboost` | evaluated | False | 0.8975 | 0.1541 | 0.80 | 0.127 |
| `tabpfn` | evaluated | False | 0.9152 | 0.1455 | 4892.55 | 75.574 |

> Note: All scores are computed on synthetic historical cases and labeled `synthetic demo estimate`.

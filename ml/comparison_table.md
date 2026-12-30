# ML Model Comparison Table (Synthetic Demo Estimate)

- **Splits (chronological)**: train=1800, val=600, test=600
- **Selected model (by validation PR-AUC, Brier tie-break)**: `tabiclv2` (calibrated=False)
- **Test set report (`tabiclv2`, evaluated once; added after earlier Phase 5 test evaluation)**: PR-AUC=`0.8963`, Brier=`0.1529`
- **Earlier Phase 5 selected model (`tabpfn`)**: test PR-AUC=`0.8882`, Brier=`0.1515`

| Model | Source | Status | Calibrated | Val PR-AUC | Val Brier |
| --- | --- | --- | --- | ---: | ---: |
| `logistic_regression` | teammate_phase5_saved | evaluated | False | 0.8871 | 0.1628 |
| `xgboost` | teammate_phase5_saved | evaluated | False | 0.8975 | 0.1541 |
| `tabpfn` | teammate_phase5_saved | evaluated | False | 0.9152 | 0.1455 |
| `tabiclv2` | person_b_tabicl_2.2.1 | evaluated | False | 0.9160 | 0.1473 |

> Note: Speed/latency is omitted because models were evaluated on different laptops. TabICLv2 (`tabicl==2.2.1`) was added after the earlier Phase 5 test evaluation. All scores are computed on synthetic historical cases and labeled `synthetic demo estimate`.

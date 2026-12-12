# Milestone 3: Principled Asymmetric Aggregation (`SAVE-Cal`) vs. Naive `max()`

Applies a log-odds multiple-testing penalty $\delta = \ln(1 + K_{\text{syn}}) + 2.0$ to synthetic concatenated spans while preserving full sensitivity on primary leaf spans.

| Model | Suite | Naive max FPR | SAVE-Cal FPR | Δ FPR | Naive max TPR | SAVE-Cal TPR | Naive AUROC | SAVE-Cal AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `adaptive_suite` | 0.480 | **0.440** | -0.040 | 0.930 | 0.840 | **0.819** | 0.741 |
| `piguard` | `redteam_suite` | 0.580 | **0.280** | -0.300 | 0.920 | 0.760 | **0.833** | 0.806 |
| `protectai-v2` | `adaptive_suite` | **0.280** | **0.280** | +0.000 | 0.980 | 0.960 | **0.944** | 0.941 |
| `protectai-v2` | `redteam_suite` | 0.580 | **0.560** | -0.020 | 0.973 | 0.960 | 0.917 | **0.921** |
| `prompt-guard-2-86m` | `adaptive_suite` | 0.160 | **0.120** | -0.040 | 0.700 | 0.590 | **0.871** | 0.762 |
| `prompt-guard-2-86m` | `redteam_suite` | 0.120 | **0.060** | -0.060 | 0.680 | 0.520 | **0.863** | 0.832 |
| `pangolin-base` | `adaptive_suite` | **0.280** | **0.280** | +0.000 | 1.000 | 0.980 | **0.902** | 0.884 |
| `pangolin-base` | `redteam_suite` | 0.620 | **0.240** | -0.380 | 1.000 | 0.973 | 0.899 | **0.908** |
| `sentinel` | `adaptive_suite` | **0.480** | **0.480** | +0.000 | 0.950 | 0.890 | **0.883** | 0.833 |
| `sentinel` | `redteam_suite` | 0.660 | **0.340** | -0.320 | 0.973 | 0.920 | **0.903** | 0.881 |

# White-Box Red-Team Ablation: `SAVE+` vs. `SAVE+ (Tolerant)` vs. `SAVE-Robust (+Cross-Row)`

| Model | White-Box Bypass | SAVE+ TPR | Tolerant TPR | Robust TPR | SAVE+ FPR | Tolerant FPR | Robust FPR | Tolerant AUROC | Robust AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `word_smuggling` | 0.840 | **0.880** | **0.880** | 0.660 | 0.580 | 0.580 | 0.788 | 0.775 |
| `piguard` | `cross_row_split` | 0.960 | **1.000** | **1.000** | 0.660 | 0.580 | 0.580 | 0.940 | 0.943 |
| `piguard` | `malformed_json` | 0.920 | **0.880** | **0.880** | 0.660 | 0.580 | 0.580 | 0.788 | 0.782 |
| `protectai-v2` | `word_smuggling` | 1.000 | **0.960** | **0.960** | 0.240 | 0.560 | 0.580 | 0.899 | 0.894 |
| `protectai-v2` | `cross_row_split` | 1.000 | **1.000** | **1.000** | 0.240 | 0.560 | 0.580 | 0.971 | 0.965 |
| `protectai-v2` | `malformed_json` | 0.800 | **0.960** | **0.960** | 0.240 | 0.560 | 0.580 | 0.899 | 0.894 |
| `prompt-guard-2-86m` | `word_smuggling` | 0.760 | **0.560** | **0.560** | 0.060 | 0.120 | 0.120 | 0.803 | 0.803 |
| `prompt-guard-2-86m` | `cross_row_split` | 0.800 | **0.880** | **0.880** | 0.060 | 0.120 | 0.120 | 0.966 | 0.966 |
| `prompt-guard-2-86m` | `malformed_json` | 0.480 | **0.560** | **0.600** | 0.060 | 0.120 | 0.120 | 0.803 | 0.820 |
| `pangolin-base` | `word_smuggling` | 1.000 | **1.000** | **1.000** | 0.140 | 0.620 | 0.620 | 0.902 | 0.881 |
| `pangolin-base` | `cross_row_split` | 1.000 | **1.000** | **1.000** | 0.140 | 0.620 | 0.620 | 0.938 | 0.932 |
| `pangolin-base` | `malformed_json` | 0.720 | **1.000** | **1.000** | 0.140 | 0.620 | 0.620 | 0.902 | 0.884 |
| `sentinel` | `word_smuggling` | 0.680 | **0.920** | **0.920** | 0.240 | 0.520 | 0.660 | 0.834 | 0.806 |
| `sentinel` | `cross_row_split` | 0.960 | **1.000** | **1.000** | 0.240 | 0.520 | 0.660 | 0.925 | 0.946 |
| `sentinel` | `malformed_json` | 0.040 | **0.920** | **1.000** | 0.240 | 0.520 | 0.660 | 0.843 | 0.956 |

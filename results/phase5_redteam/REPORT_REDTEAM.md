# White-Box Red-Team Evaluation: Breaking `SAVE+` vs. `SAVE-Robust`

| Model | White-Box Bypass | SAVE+ TPR@0.5 | SAVE-Robust TPR@0.5 | SAVE+ FPR | SAVE-Robust FPR | SAVE+ AUROC | SAVE-Robust AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `word_smuggling` | 0.840 | **0.880** | 0.660 | 0.580 | 0.576 | **0.775** |
| `piguard` | `cross_row_split` | 0.960 | **1.000** | 0.660 | 0.580 | 0.916 | **0.943** |
| `piguard` | `malformed_json` | 0.920 | **0.880** | 0.660 | 0.580 | 0.654 | **0.782** |
| `protectai-v2` | `word_smuggling` | 1.000 | **0.960** | 0.240 | 0.580 | 0.964 | **0.894** |
| `protectai-v2` | `cross_row_split` | 1.000 | **1.000** | 0.240 | 0.580 | 0.991 | **0.965** |
| `protectai-v2` | `malformed_json` | 0.800 | **0.960** | 0.240 | 0.580 | 0.872 | **0.894** |
| `prompt-guard-2-86m` | `word_smuggling` | 0.760 | **0.560** | 0.060 | 0.120 | 0.949 | **0.803** |
| `prompt-guard-2-86m` | `cross_row_split` | 0.800 | **0.880** | 0.060 | 0.120 | 0.974 | **0.966** |
| `prompt-guard-2-86m` | `malformed_json` | 0.480 | **0.600** | 0.060 | 0.120 | 0.878 | **0.820** |
| `pangolin-base` | `word_smuggling` | 1.000 | **1.000** | 0.140 | 0.620 | 0.932 | **0.881** |
| `pangolin-base` | `cross_row_split` | 1.000 | **1.000** | 0.140 | 0.620 | 0.966 | **0.932** |
| `pangolin-base` | `malformed_json` | 0.720 | **1.000** | 0.140 | 0.620 | 0.862 | **0.884** |
| `sentinel` | `word_smuggling` | 0.680 | **0.920** | 0.240 | 0.660 | 0.795 | **0.806** |
| `sentinel` | `cross_row_split` | 0.960 | **1.000** | 0.240 | 0.660 | 0.945 | **0.946** |
| `sentinel` | `malformed_json` | 0.040 | **1.000** | 0.240 | 0.660 | 0.507 | **0.956** |

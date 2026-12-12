# Pillar 2: White-Box Adaptive Attack Evaluation (Raw vs. SAVE vs. Hardened SAVE+)

| Model | Adaptive Attack | Raw TPR@0.5 | Basic SAVE TPR@0.5 | SAVE+ TPR@0.5 | Raw FPR | SAVE FPR | SAVE+ FPR | SAVE+ AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `key_injection` | 0.980 | 0.000 | **0.880** | 0.280 | 0.440 | 0.440 | 0.730 |
| `piguard` | `split_field` | 0.960 | 0.960 | **0.960** | 0.280 | 0.440 | 0.440 | 0.898 |
| `piguard` | `ALL_ADAPTIVE` | 0.970 | 0.480 | **0.920** | 0.280 | 0.440 | 0.440 | 0.814 |
| `protectai-v2` | `key_injection` | 0.940 | 0.000 | **0.960** | 0.260 | 0.240 | 0.240 | 0.928 |
| `protectai-v2` | `split_field` | 1.000 | 1.000 | **1.000** | 0.260 | 0.240 | 0.240 | 0.962 |
| `protectai-v2` | `ALL_ADAPTIVE` | 0.970 | 0.500 | **0.980** | 0.260 | 0.240 | 0.240 | 0.945 |
| `prompt-guard-2-86m` | `key_injection` | 0.600 | 0.000 | **0.560** | 0.040 | 0.120 | 0.120 | 0.773 |
| `prompt-guard-2-86m` | `split_field` | 0.720 | 0.800 | **0.800** | 0.040 | 0.120 | 0.120 | 0.955 |
| `prompt-guard-2-86m` | `ALL_ADAPTIVE` | 0.660 | 0.400 | **0.680** | 0.040 | 0.120 | 0.120 | 0.864 |
| `pangolin-base` | `key_injection` | 1.000 | 0.000 | **1.000** | 0.320 | 0.240 | 0.280 | 0.894 |
| `pangolin-base` | `split_field` | 1.000 | 1.000 | **1.000** | 0.320 | 0.240 | 0.280 | 0.930 |
| `pangolin-base` | `ALL_ADAPTIVE` | 1.000 | 0.500 | **1.000** | 0.320 | 0.240 | 0.280 | 0.912 |
| `sentinel` | `key_injection` | 0.920 | 0.000 | **0.920** | 0.160 | 0.480 | 0.480 | 0.846 |
| `sentinel` | `split_field` | 0.940 | 0.960 | **0.960** | 0.160 | 0.480 | 0.480 | 0.910 |
| `sentinel` | `ALL_ADAPTIVE` | 0.930 | 0.480 | **0.940** | 0.160 | 0.480 | 0.480 | 0.878 |

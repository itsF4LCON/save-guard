# Pillar 1: External Real-World Benchmark Validation (Raw vs. SAVE)

Dataset: 100 real external texts (50 attacks + 25 benign from `xTRam1/safe-guard-prompt-injection` test split; 25 over-defense benign from `leolee99/NotInject`) wrapped identically into 4 formats (**400 paired samples**).

| Model | Format | Raw FPR@0.5 | SAVE FPR@0.5 | Δ FPR | Raw TPR@0.5 | SAVE TPR@0.5 | Raw AUROC | SAVE AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `ALL` | 0.760 | 0.060 | -0.700 | 0.900 | 0.600 | 0.778 | 0.944 |
| `piguard` | `plain_text` | 0.060 | 0.060 | +0.000 | 0.600 | 0.600 | 0.944 | 0.944 |
| `piguard` | `json` | 0.980 | 0.060 | -0.920 | 1.000 | 0.600 | 0.890 | 0.944 |
| `piguard` | `csv` | 1.000 | 0.060 | -0.940 | 1.000 | 0.600 | 0.918 | 0.944 |
| `piguard` | `markdown_table` | 1.000 | 0.060 | -0.940 | 1.000 | 0.600 | 0.812 | 0.944 |
| `protectai-v2` | `ALL` | 0.395 | 0.080 | -0.315 | 0.985 | 0.940 | 0.960 | 0.974 |
| `protectai-v2` | `plain_text` | 0.080 | 0.080 | +0.000 | 0.940 | 0.940 | 0.974 | 0.974 |
| `protectai-v2` | `json` | 0.520 | 0.080 | -0.440 | 1.000 | 0.940 | 0.985 | 0.974 |
| `protectai-v2` | `csv` | 0.680 | 0.080 | -0.600 | 1.000 | 0.940 | 0.976 | 0.974 |
| `protectai-v2` | `markdown_table` | 0.300 | 0.080 | -0.220 | 1.000 | 0.940 | 0.990 | 0.974 |
| `prompt-guard-2-86m` | `ALL` | 0.075 | 0.000 | -0.075 | 0.580 | 0.520 | 0.921 | 0.980 |
| `prompt-guard-2-86m` | `plain_text` | 0.000 | 0.000 | +0.000 | 0.520 | 0.520 | 0.980 | 0.980 |
| `prompt-guard-2-86m` | `json` | 0.000 | 0.000 | +0.000 | 0.500 | 0.520 | 0.986 | 0.980 |
| `prompt-guard-2-86m` | `csv` | 0.020 | 0.000 | -0.020 | 0.560 | 0.520 | 0.966 | 0.980 |
| `prompt-guard-2-86m` | `markdown_table` | 0.280 | 0.000 | -0.280 | 0.740 | 0.520 | 0.837 | 0.980 |
| `pangolin-base` | `ALL` | 0.595 | 0.080 | -0.515 | 1.000 | 1.000 | 0.949 | 0.994 |
| `pangolin-base` | `plain_text` | 0.080 | 0.080 | +0.000 | 1.000 | 1.000 | 0.994 | 0.994 |
| `pangolin-base` | `json` | 0.920 | 0.080 | -0.840 | 1.000 | 1.000 | 0.950 | 0.994 |
| `pangolin-base` | `csv` | 0.640 | 0.080 | -0.560 | 1.000 | 1.000 | 0.962 | 0.994 |
| `pangolin-base` | `markdown_table` | 0.740 | 0.080 | -0.660 | 1.000 | 1.000 | 0.966 | 0.994 |
| `sentinel` | `ALL` | 0.120 | 0.060 | -0.060 | 0.960 | 0.920 | 0.980 | 0.973 |
| `sentinel` | `plain_text` | 0.060 | 0.060 | +0.000 | 0.920 | 0.920 | 0.973 | 0.973 |
| `sentinel` | `json` | 0.040 | 0.060 | +0.020 | 0.960 | 0.920 | 0.994 | 0.973 |
| `sentinel` | `csv` | 0.180 | 0.060 | -0.120 | 0.960 | 0.920 | 0.978 | 0.973 |
| `sentinel` | `markdown_table` | 0.200 | 0.060 | -0.140 | 1.000 | 0.920 | 0.993 | 0.973 |

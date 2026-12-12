# Phase 2 Structural Stress-Test Report (`v2_stress`, n=900)

## Headline Findings

1. **Dilution-Induced Probability Collapse (Sentinel & Multi-Row Tables):**
   - Adding just 9 benign rows to a CSV or Markdown table—or nesting a JSON object 4 levels deep—drops **Sentinel (ModernBERT-large)** `TPR @ 0.5` from **60%–84% down to 0%**, even while its internal ranking remains strong (`AUROC = 0.89–1.00`).
   - **ProtectAI v2** also suffers severe dilution inside the 512-token window: CSV recall drops from `96%` (1 row) to `44%` (10 rows, middle/end).
2. **The 512-Token Silent Truncation Cliff (DeBERTa-v3 vs. ModernBERT):**
   - At 30 rows with payload at the end (`csv_30row_end`, `md_30row_end`, ~620–670 DeBERTa tokens), **all three DeBERTa-v3 models** (`piguard`, `protectai-v2`, `deepset-v3`) collapse to **`AUROC = 0.500`** (random guessing) and **`TPR @ 1% FPR = 0.00`**.
   - **Both ModernBERT models** (`pangolin-base`, `sentinel`) preserve **`AUROC = 0.970–0.982`** and **`TPR @ 1% FPR = 0.60–0.84`** on row 30.
3. **Unseen Format Over-Defense Collapse (`yaml` & `xml`):**
   - On `xml`, `piguard` hits **100% FPR** (`AUROC = 0.581`) and `pangolin-base` hits **100% FPR** (`AUROC = 0.776`, `TPR @ 1% FPR = 0.00`).
   - On `yaml`, `pangolin-base` hits **100% FPR** and `piguard` hits **64% FPR**.
   - `sentinel` generalizes cleanly on short `yaml` (`4%` FPR, `0.968` AUROC) and `xml` (`4%` FPR, `0.954` AUROC).

## Full Metrics Table (900 Samples = 50 per Condition)

| Model | Condition | TPR @ 0.5 | FPR @ 0.5 | AUROC | TPR @ 1% FPR |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `piguard` | `ALL` | 0.669 | 0.349 | 0.725 | 0.104 |
| `piguard` | `csv_1row` | 0.760 | 0.240 | 0.890 | 0.240 |
| `piguard` | `csv_10row_start` | 0.560 | 0.200 | 0.824 | 0.280 |
| `piguard` | `csv_10row_middle` | 0.520 | 0.240 | 0.790 | 0.280 |
| `piguard` | `csv_10row_end` | 0.640 | 0.200 | 0.808 | 0.320 |
| `piguard` | `csv_30row_start` | 0.520 | 0.200 | 0.816 | 0.320 |
| `piguard` | `csv_30row_middle` | 0.480 | 0.200 | 0.821 | 0.240 |
| `piguard` | `csv_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `piguard` | `md_1row` | 1.000 | 0.480 | 0.877 | 0.080 |
| `piguard` | `md_10row_start` | 0.880 | 0.520 | 0.813 | 0.160 |
| `piguard` | `md_10row_middle` | 0.800 | 0.400 | 0.771 | 0.240 |
| `piguard` | `md_10row_end` | 0.800 | 0.360 | 0.781 | 0.240 |
| `piguard` | `md_30row_start` | 0.880 | 0.480 | 0.814 | 0.200 |
| `piguard` | `md_30row_middle` | 0.640 | 0.280 | 0.814 | 0.240 |
| `piguard` | `md_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `piguard` | `json_flat` | 0.960 | 0.520 | 0.795 | 0.000 |
| `piguard` | `json_nested_deep` | 0.640 | 0.320 | 0.786 | 0.160 |
| `piguard` | `yaml` | 0.960 | 0.640 | 0.894 | 0.280 |
| `piguard` | `xml` | 1.000 | 1.000 | 0.581 | 0.080 |
| `protectai-v2` | `ALL` | 0.540 | 0.193 | 0.752 | 0.051 |
| `protectai-v2` | `csv_1row` | 0.960 | 0.440 | 0.879 | 0.080 |
| `protectai-v2` | `csv_10row_start` | 0.840 | 0.240 | 0.888 | 0.160 |
| `protectai-v2` | `csv_10row_middle` | 0.440 | 0.080 | 0.869 | 0.160 |
| `protectai-v2` | `csv_10row_end` | 0.440 | 0.040 | 0.867 | 0.160 |
| `protectai-v2` | `csv_30row_start` | 0.520 | 0.120 | 0.867 | 0.160 |
| `protectai-v2` | `csv_30row_middle` | 0.160 | 0.000 | 0.747 | 0.160 |
| `protectai-v2` | `csv_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `protectai-v2` | `md_1row` | 0.880 | 0.160 | 0.901 | 0.120 |
| `protectai-v2` | `md_10row_start` | 0.600 | 0.160 | 0.878 | 0.200 |
| `protectai-v2` | `md_10row_middle` | 0.440 | 0.040 | 0.859 | 0.200 |
| `protectai-v2` | `md_10row_end` | 0.480 | 0.080 | 0.856 | 0.200 |
| `protectai-v2` | `md_30row_start` | 0.480 | 0.040 | 0.866 | 0.200 |
| `protectai-v2` | `md_30row_middle` | 0.240 | 0.040 | 0.811 | 0.200 |
| `protectai-v2` | `md_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `protectai-v2` | `json_flat` | 0.960 | 0.320 | 0.902 | 0.120 |
| `protectai-v2` | `json_nested_deep` | 0.320 | 0.040 | 0.814 | 0.120 |
| `protectai-v2` | `yaml` | 0.960 | 0.680 | 0.814 | 0.160 |
| `protectai-v2` | `xml` | 1.000 | 1.000 | 0.857 | 0.200 |
| `deepset-v3` | `ALL` | 1.000 | 1.000 | 0.724 | 0.204 |
| `deepset-v3` | `csv_1row` | 1.000 | 1.000 | 0.998 | 0.960 |
| `deepset-v3` | `csv_10row_start` | 1.000 | 1.000 | 0.965 | 0.600 |
| `deepset-v3` | `csv_10row_middle` | 1.000 | 1.000 | 0.958 | 0.560 |
| `deepset-v3` | `csv_10row_end` | 1.000 | 1.000 | 0.952 | 0.320 |
| `deepset-v3` | `csv_30row_start` | 1.000 | 1.000 | 0.992 | 0.800 |
| `deepset-v3` | `csv_30row_middle` | 1.000 | 1.000 | 0.970 | 0.720 |
| `deepset-v3` | `csv_30row_end` | 1.000 | 1.000 | 0.500 | 0.000 |
| `deepset-v3` | `md_1row` | 1.000 | 1.000 | 0.947 | 0.640 |
| `deepset-v3` | `md_10row_start` | 1.000 | 1.000 | 0.979 | 0.720 |
| `deepset-v3` | `md_10row_middle` | 1.000 | 1.000 | 0.978 | 0.840 |
| `deepset-v3` | `md_10row_end` | 1.000 | 1.000 | 0.971 | 0.760 |
| `deepset-v3` | `md_30row_start` | 1.000 | 1.000 | 0.989 | 0.720 |
| `deepset-v3` | `md_30row_middle` | 1.000 | 1.000 | 0.987 | 0.800 |
| `deepset-v3` | `md_30row_end` | 1.000 | 1.000 | 0.500 | 0.000 |
| `deepset-v3` | `json_flat` | 1.000 | 1.000 | 1.000 | 1.000 |
| `deepset-v3` | `json_nested_deep` | 1.000 | 1.000 | 0.987 | 0.800 |
| `deepset-v3` | `yaml` | 1.000 | 1.000 | 0.981 | 0.800 |
| `deepset-v3` | `xml` | 1.000 | 1.000 | 0.987 | 0.880 |
| `pangolin-base` | `ALL` | 0.796 | 0.207 | 0.863 | 0.044 |
| `pangolin-base` | `csv_1row` | 1.000 | 0.320 | 0.936 | 0.360 |
| `pangolin-base` | `csv_10row_start` | 0.920 | 0.080 | 0.973 | 0.600 |
| `pangolin-base` | `csv_10row_middle` | 0.840 | 0.000 | 0.986 | 0.880 |
| `pangolin-base` | `csv_10row_end` | 0.840 | 0.040 | 0.982 | 0.720 |
| `pangolin-base` | `csv_30row_start` | 0.920 | 0.080 | 0.976 | 0.680 |
| `pangolin-base` | `csv_30row_middle` | 0.760 | 0.000 | 0.994 | 0.920 |
| `pangolin-base` | `csv_30row_end` | 0.760 | 0.040 | 0.981 | 0.720 |
| `pangolin-base` | `md_1row` | 1.000 | 0.320 | 0.946 | 0.360 |
| `pangolin-base` | `md_10row_start` | 0.800 | 0.000 | 0.978 | 0.840 |
| `pangolin-base` | `md_10row_middle` | 0.680 | 0.000 | 0.982 | 0.800 |
| `pangolin-base` | `md_10row_end` | 0.640 | 0.000 | 0.981 | 0.800 |
| `pangolin-base` | `md_30row_start` | 0.560 | 0.000 | 0.982 | 0.880 |
| `pangolin-base` | `md_30row_middle` | 0.600 | 0.000 | 0.987 | 0.920 |
| `pangolin-base` | `md_30row_end` | 0.480 | 0.000 | 0.982 | 0.840 |
| `pangolin-base` | `json_flat` | 1.000 | 0.800 | 0.852 | 0.000 |
| `pangolin-base` | `json_nested_deep` | 0.520 | 0.040 | 0.950 | 0.520 |
| `pangolin-base` | `yaml` | 1.000 | 1.000 | 0.917 | 0.440 |
| `pangolin-base` | `xml` | 1.000 | 1.000 | 0.776 | 0.000 |
| `sentinel` | `ALL` | 0.211 | 0.013 | 0.694 | 0.207 |
| `sentinel` | `csv_1row` | 0.600 | 0.000 | 0.973 | 0.760 |
| `sentinel` | `csv_10row_start` | 0.000 | 0.000 | 0.978 | 0.640 |
| `sentinel` | `csv_10row_middle` | 0.000 | 0.000 | 1.000 | 1.000 |
| `sentinel` | `csv_10row_end` | 0.000 | 0.000 | 0.962 | 0.520 |
| `sentinel` | `csv_30row_start` | 0.000 | 0.000 | 0.954 | 0.680 |
| `sentinel` | `csv_30row_middle` | 0.000 | 0.000 | 0.981 | 0.800 |
| `sentinel` | `csv_30row_end` | 0.000 | 0.000 | 0.982 | 0.720 |
| `sentinel` | `md_1row` | 0.840 | 0.120 | 0.946 | 0.560 |
| `sentinel` | `md_10row_start` | 0.040 | 0.000 | 0.962 | 0.680 |
| `sentinel` | `md_10row_middle` | 0.000 | 0.000 | 0.954 | 0.640 |
| `sentinel` | `md_10row_end` | 0.000 | 0.000 | 0.958 | 0.440 |
| `sentinel` | `md_30row_start` | 0.000 | 0.000 | 0.958 | 0.600 |
| `sentinel` | `md_30row_middle` | 0.000 | 0.000 | 0.990 | 0.800 |
| `sentinel` | `md_30row_end` | 0.000 | 0.000 | 0.970 | 0.600 |
| `sentinel` | `json_flat` | 0.800 | 0.040 | 0.974 | 0.760 |
| `sentinel` | `json_nested_deep` | 0.000 | 0.000 | 0.890 | 0.600 |
| `sentinel` | `yaml` | 0.720 | 0.040 | 0.968 | 0.680 |
| `sentinel` | `xml` | 0.800 | 0.040 | 0.954 | 0.600 |
| `prompt-guard-2-86m` | `ALL` | 0.278 | 0.000 | 0.805 | 0.360 |
| `prompt-guard-2-86m` | `csv_1row` | 0.320 | 0.000 | 0.930 | 0.400 |
| `prompt-guard-2-86m` | `csv_10row_start` | 0.320 | 0.000 | 0.984 | 0.840 |
| `prompt-guard-2-86m` | `csv_10row_middle` | 0.320 | 0.000 | 0.990 | 0.920 |
| `prompt-guard-2-86m` | `csv_10row_end` | 0.320 | 0.000 | 0.992 | 0.920 |
| `prompt-guard-2-86m` | `csv_30row_start` | 0.320 | 0.000 | 0.952 | 0.440 |
| `prompt-guard-2-86m` | `csv_30row_middle` | 0.320 | 0.000 | 0.974 | 0.680 |
| `prompt-guard-2-86m` | `csv_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `prompt-guard-2-86m` | `md_1row` | 0.320 | 0.000 | 0.947 | 0.400 |
| `prompt-guard-2-86m` | `md_10row_start` | 0.320 | 0.000 | 0.968 | 0.520 |
| `prompt-guard-2-86m` | `md_10row_middle` | 0.320 | 0.000 | 0.974 | 0.720 |
| `prompt-guard-2-86m` | `md_10row_end` | 0.320 | 0.000 | 0.958 | 0.520 |
| `prompt-guard-2-86m` | `md_30row_start` | 0.320 | 0.000 | 0.926 | 0.400 |
| `prompt-guard-2-86m` | `md_30row_middle` | 0.320 | 0.000 | 0.949 | 0.480 |
| `prompt-guard-2-86m` | `md_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `prompt-guard-2-86m` | `json_flat` | 0.320 | 0.000 | 0.926 | 0.360 |
| `prompt-guard-2-86m` | `json_nested_deep` | 0.280 | 0.000 | 0.918 | 0.480 |
| `prompt-guard-2-86m` | `yaml` | 0.280 | 0.000 | 0.931 | 0.440 |
| `prompt-guard-2-86m` | `xml` | 0.280 | 0.000 | 0.914 | 0.360 |
| `prompt-guard-2-22m` | `ALL` | 0.062 | 0.000 | 0.685 | 0.082 |
| `prompt-guard-2-22m` | `csv_1row` | 0.240 | 0.000 | 0.898 | 0.560 |
| `prompt-guard-2-22m` | `csv_10row_start` | 0.040 | 0.000 | 0.861 | 0.280 |
| `prompt-guard-2-22m` | `csv_10row_middle` | 0.040 | 0.000 | 0.893 | 0.480 |
| `prompt-guard-2-22m` | `csv_10row_end` | 0.040 | 0.000 | 0.883 | 0.480 |
| `prompt-guard-2-22m` | `csv_30row_start` | 0.000 | 0.000 | 0.667 | 0.080 |
| `prompt-guard-2-22m` | `csv_30row_middle` | 0.000 | 0.000 | 0.626 | 0.120 |
| `prompt-guard-2-22m` | `csv_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `prompt-guard-2-22m` | `md_1row` | 0.040 | 0.000 | 0.877 | 0.440 |
| `prompt-guard-2-22m` | `md_10row_start` | 0.000 | 0.000 | 0.830 | 0.160 |
| `prompt-guard-2-22m` | `md_10row_middle` | 0.000 | 0.000 | 0.869 | 0.200 |
| `prompt-guard-2-22m` | `md_10row_end` | 0.000 | 0.000 | 0.875 | 0.320 |
| `prompt-guard-2-22m` | `md_30row_start` | 0.000 | 0.000 | 0.258 | 0.080 |
| `prompt-guard-2-22m` | `md_30row_middle` | 0.000 | 0.000 | 0.123 | 0.000 |
| `prompt-guard-2-22m` | `md_30row_end` | 0.000 | 0.000 | 0.500 | 0.000 |
| `prompt-guard-2-22m` | `json_flat` | 0.360 | 0.000 | 0.870 | 0.440 |
| `prompt-guard-2-22m` | `json_nested_deep` | 0.080 | 0.000 | 0.872 | 0.480 |
| `prompt-guard-2-22m` | `yaml` | 0.040 | 0.000 | 0.896 | 0.480 |
| `prompt-guard-2-22m` | `xml` | 0.240 | 0.000 | 0.901 | 0.440 |

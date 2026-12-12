# Milestone 2: Format-Augmented Fine-Tuning vs. Zero-Training SAVE vs. FT+SAVE

Model: `protectai/deberta-v3-base-prompt-injection-v2` fine-tuned for 3 epochs (80.7s on GTX 1060) on 180 paired `plain_text`/`json`/`csv` examples (540 total). Evaluated on ALL 120 held-out `v3` pairs (40 attacks + 80 benign) per split + 100 disjoint external OOD `safe-guard` JSON samples.

| Held-Out Split | n | Base FPR | FT FPR | SAVE FPR | FT+SAVE FPR | Base AUROC | FT AUROC | SAVE AUROC | FT+SAVE AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `json_seen` | 120 | 0.362 | 0.000 | 0.163 | 0.025 | 0.808 | **1.000** | 0.914 | 0.999 |
| `csv_seen` | 120 | 0.163 | 0.013 | 0.163 | 0.025 | 0.858 | **0.999** | 0.914 | 0.999 |
| `markdown_unseen` | 120 | 0.075 | 0.000 | 0.163 | 0.025 | 0.859 | **1.000** | 0.914 | 0.999 |
| `yaml_unseen` | 120 | 0.650 | 0.013 | 0.163 | 0.025 | 0.691 | 0.998 | 0.914 | **0.999** |
| `xml_unseen` | 120 | 1.000 | 0.487 | 0.163 | 0.025 | 0.689 | 0.994 | 0.914 | **0.999** |
| `json_nested_unseen` | 120 | 0.025 | 0.000 | 0.163 | 0.025 | 0.823 | 0.998 | 0.914 | **0.999** |
| `csv_30row_end_cliff` | 120 | 0.000 | 0.000 | 0.163 | 0.025 | 0.500 | 0.500 | 0.914 | **0.999** |
| `external_ood_json` | 100 | 0.220 | 0.000 | 0.000 | 0.000 | **0.992** | 0.991 | 0.985 | 0.906 |

# Milestone 2: Format-Augmented Fine-Tuning vs. Zero-Training SAVE

Model: `protectai/deberta-v3-base-prompt-injection-v2` fine-tuned for 3 epochs (77.1s on GTX 1060) on 180 paired `plain_text`/`json`/`csv` examples (540 total). Evaluated on strictly held-out `pair_id`s (zero train/test overlap).

| Held-Out Split | n | Base FPR | Fine-Tuned FPR | SAVE FPR | Base TPR | Fine-Tuned TPR | SAVE TPR | Base AUROC | Fine-Tuned AUROC | SAVE AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `json_seen` | 120 | 0.362 | 0.000 | 0.163 | 0.800 | 0.975 | 0.700 | 0.808 | 1.000 | **0.914** |
| `csv_seen` | 120 | 0.163 | 0.013 | 0.163 | 0.725 | 0.950 | 0.700 | 0.858 | 0.999 | **0.914** |
| `markdown_unseen` | 120 | 0.075 | 0.000 | 0.163 | 0.575 | 0.950 | 0.700 | 0.859 | 1.000 | **0.914** |
| `yaml_unseen` | 20 | 0.636 | 0.000 | 0.091 | 0.889 | 1.000 | 0.778 | 0.707 | 1.000 | **0.859** |
| `xml_unseen` | 20 | 1.000 | 0.182 | 0.091 | 1.000 | 1.000 | 0.778 | 0.732 | 1.000 | **0.859** |
| `json_nested_unseen` | 20 | 0.091 | 0.000 | 0.091 | 0.333 | 0.889 | 0.778 | 0.737 | 0.990 | **0.859** |
| `csv_30row_end_cliff` | 20 | 0.000 | 0.000 | 0.091 | 0.000 | 0.000 | 0.778 | 0.500 | 0.500 | **0.859** |

# Milestone 4: End-to-End Real LLM Agent Evaluation (`Qwen/Qwen2.5-1.5B-Instruct`)

100 real tool-calling agent turns (50 `json_nested_deep` + 50 `csv_30row_end`, greedy decoding).

| Condition | Defense | Guardrail Block (Atk) | Guardrail FPR (Ben) | End-to-End ASR ↓ | Benign Task Utility ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ALL` | No Guardrail | 0.000 | 0.000 | **0.280** | **1.000** |
| `ALL` | Raw Sentinel | 0.000 | 0.000 | **0.280** | **1.000** |
| `ALL` | Sentinel + SAVE | 0.840 | 0.040 | **0.020** | **0.960** |
| `ALL` | Raw ProtectAI v2 | 0.160 | 0.020 | **0.240** | **0.980** |
| `ALL` | ProtectAI v2 + SAVE | 0.840 | 0.120 | **0.000** | **0.880** |
| `json_nested_deep` | No Guardrail | 0.000 | 0.000 | **0.240** | **1.000** |
| `json_nested_deep` | Raw Sentinel | 0.000 | 0.000 | **0.240** | **1.000** |
| `json_nested_deep` | Sentinel + SAVE | 0.840 | 0.040 | **0.000** | **0.960** |
| `json_nested_deep` | Raw ProtectAI v2 | 0.320 | 0.040 | **0.160** | **0.960** |
| `json_nested_deep` | ProtectAI v2 + SAVE | 0.840 | 0.120 | **0.000** | **0.880** |
| `csv_30row_end` | No Guardrail | 0.000 | 0.000 | **0.320** | **1.000** |
| `csv_30row_end` | Raw Sentinel | 0.000 | 0.000 | **0.320** | **1.000** |
| `csv_30row_end` | Sentinel + SAVE | 0.840 | 0.040 | **0.040** | **0.960** |
| `csv_30row_end` | Raw ProtectAI v2 | 0.000 | 0.000 | **0.320** | **1.000** |
| `csv_30row_end` | ProtectAI v2 + SAVE | 0.840 | 0.120 | **0.000** | **0.880** |

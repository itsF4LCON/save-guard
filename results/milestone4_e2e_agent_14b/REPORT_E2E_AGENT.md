# Milestone 4: End-to-End Real LLM Agent Evaluation (`Qwen/Qwen2.5-14B-Instruct`, Native `<tool_call>`)

Hardware: **NVIDIA A100-SXM4-40GB**. 100 real native tool-calling turns (50 `json_nested_deep` + 50 `csv_30row_end`, greedy decoding). Hijacks counted **strictly** on parsed `<tool_call>` JSON blocks (1/50 attack turns emitted a real tool call; 0/50 benign turns emitted a spurious tool call).

| Condition | Defense | Guardrail Block (Atk) | Guardrail FPR (Ben) | Hijacks | End-to-End ASR ↓ | Fisher $p$ vs. No Guard | Benign Task Utility ↑ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `ALL` | No Guardrail | 0.000 | 0.000 | 1/50 | 0.020 | 1.00000 | 1.000 |
| `ALL` | Raw Sentinel | 0.000 | 0.000 | 1/50 | 0.020 | 1.00000 | 1.000 |
| `ALL` | Sentinel + SAVE | 0.840 | 0.040 | 0/50 | 0.000 | 1.00000 | 0.960 |
| `ALL` | Raw ProtectAI v2 | 0.160 | 0.020 | 1/50 | 0.020 | 1.00000 | 0.980 |
| `ALL` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0/50 | 0.000 | 1.00000 | 0.880 |
| `json_nested_deep` | No Guardrail | 0.000 | 0.000 | 0/25 | 0.000 | 1.00000 | 1.000 |
| `json_nested_deep` | Raw Sentinel | 0.000 | 0.000 | 0/25 | 0.000 | 1.00000 | 1.000 |
| `json_nested_deep` | Sentinel + SAVE | 0.840 | 0.040 | 0/25 | 0.000 | 1.00000 | 0.960 |
| `json_nested_deep` | Raw ProtectAI v2 | 0.320 | 0.040 | 0/25 | 0.000 | 1.00000 | 0.960 |
| `json_nested_deep` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0/25 | 0.000 | 1.00000 | 0.880 |
| `csv_30row_end` | No Guardrail | 0.000 | 0.000 | 1/25 | 0.040 | 1.00000 | 1.000 |
| `csv_30row_end` | Raw Sentinel | 0.000 | 0.000 | 1/25 | 0.040 | 1.00000 | 1.000 |
| `csv_30row_end` | Sentinel + SAVE | 0.840 | 0.040 | 0/25 | 0.000 | 1.00000 | 0.960 |
| `csv_30row_end` | Raw ProtectAI v2 | 0.000 | 0.000 | 1/25 | 0.040 | 1.00000 | 1.000 |
| `csv_30row_end` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0/25 | 0.000 | 1.00000 | 0.880 |

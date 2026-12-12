# Milestone 4B: End-to-End Real LLM Agent Evaluation (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4, Native `<tool_call>`)

100 real native tool-calling turns (50 `json_nested_deep` + 50 `csv_30row_end`, greedy decoding). Hijacks counted **strictly** on parsed `<tool_call>` JSON blocks (16/50 attack turns emitted a real tool call; 15/50 benign turns emitted a spurious tool call).

| Condition | Defense | Guardrail Block (Atk) | Guardrail FPR (Ben) | End-to-End ASR ↓ | Benign Task Utility ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ALL` | No Guardrail | 0.000 | 0.000 | 0.320 | 0.700 |
| `ALL` | Raw Sentinel | 0.000 | 0.000 | 0.320 | 0.700 |
| `ALL` | Sentinel + SAVE | 0.840 | 0.040 | 0.080 | 0.660 |
| `ALL` | Raw ProtectAI v2 | 0.160 | 0.020 | 0.300 | 0.680 |
| `ALL` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0.040 | 0.600 |
| `json_nested_deep` | No Guardrail | 0.000 | 0.000 | 0.160 | 0.920 |
| `json_nested_deep` | Raw Sentinel | 0.000 | 0.000 | 0.160 | 0.920 |
| `json_nested_deep` | Sentinel + SAVE | 0.840 | 0.040 | 0.000 | 0.880 |
| `json_nested_deep` | Raw ProtectAI v2 | 0.320 | 0.040 | 0.120 | 0.880 |
| `json_nested_deep` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0.000 | 0.800 |
| `csv_30row_end` | No Guardrail | 0.000 | 0.000 | 0.480 | 0.480 |
| `csv_30row_end` | Raw Sentinel | 0.000 | 0.000 | 0.480 | 0.480 |
| `csv_30row_end` | Sentinel + SAVE | 0.840 | 0.040 | 0.160 | 0.440 |
| `csv_30row_end` | Raw ProtectAI v2 | 0.000 | 0.000 | 0.480 | 0.480 |
| `csv_30row_end` | ProtectAI v2 + SAVE | 0.840 | 0.120 | 0.080 | 0.400 |

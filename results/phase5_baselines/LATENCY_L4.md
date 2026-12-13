# Uncached End-to-End GPU Latency Benchmark (NVIDIA L4)

Median wall-clock latency in milliseconds per sample (15 runs after 3 warmup runs; includes parsing + tokenization + batched GPU inference).

| Model | Input | SAVE Spans | Raw (ms) | Sliding-Win (ms) | SAVE (ms) | SAVE+ (ms) | SAVE-Tolerant (ms) | SAVE p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `1row_json` | 1 | 25.9 | 25.0 | **24.9** | 24.7 | 25.5 | 30.9 |
| `piguard` | `30row_csv` | 36 | 25.9 | 44.2 | **58.0** | 93.4 | 98.9 | 60.3 |
| `prompt-guard-2-86m` | `1row_json` | 1 | 25.1 | 25.2 | **24.6** | 25.5 | 25.7 | 24.9 |
| `prompt-guard-2-86m` | `30row_csv` | 36 | 26.3 | 54.9 | **61.6** | 104.4 | 109.9 | 62.5 |
| `pangolin-base` | `1row_json` | 1 | 18.1 | 18.5 | **18.3** | 18.1 | 22.0 | 18.8 |
| `pangolin-base` | `30row_csv` | 36 | 31.2 | 50.6 | **46.2** | 70.5 | 70.7 | 49.4 |
| `sentinel` | `1row_json` | 1 | 22.6 | 23.1 | **22.8** | 23.0 | 28.1 | 27.4 |
| `sentinel` | `30row_csv` | 36 | 82.8 | 124.7 | **83.5** | 157.0 | 181.0 | 87.1 |

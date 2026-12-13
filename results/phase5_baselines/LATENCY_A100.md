# Uncached End-to-End GPU Latency Benchmark (NVIDIA A100-SXM4-40GB)

Median wall-clock latency in milliseconds per sample (15 runs after 3 warmup runs; includes parsing + tokenization + batched GPU inference).

| Model | Input | SAVE Spans | Raw (ms) | Sliding-Win (ms) | SAVE (ms) | SAVE+ (ms) | SAVE-Tolerant (ms) | SAVE p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `1row_json` | 1 | 24.8 | 24.7 | **24.4** | 24.3 | 25.6 | 25.5 |
| `piguard` | `30row_csv` | 36 | 25.4 | 28.6 | **51.1** | 78.5 | 78.1 | 58.7 |
| `prompt-guard-2-86m` | `1row_json` | 1 | 24.6 | 24.8 | **24.7** | 24.4 | 24.6 | 24.9 |
| `prompt-guard-2-86m` | `30row_csv` | 36 | 25.5 | 34.2 | **51.8** | 77.7 | 80.8 | 54.6 |
| `pangolin-base` | `1row_json` | 1 | 17.8 | 17.9 | **17.9** | 17.8 | 21.8 | 18.0 |
| `pangolin-base` | `30row_csv` | 36 | 21.8 | 32.0 | **45.6** | 67.5 | 67.2 | 49.8 |
| `sentinel` | `1row_json` | 1 | 22.8 | 22.9 | **22.5** | 22.1 | 27.2 | 22.9 |
| `sentinel` | `30row_csv` | 36 | 45.7 | 71.3 | **62.5** | 107.9 | 116.7 | 63.6 |

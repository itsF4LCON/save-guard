# Uncached End-to-End GPU Latency Benchmark (NVIDIA GTX 1060 6GB)

Median wall-clock latency in milliseconds per sample (15 runs after 3 warmup runs; includes parsing + tokenization + batched GPU inference).

| Model | Input | SAVE Spans | Raw (ms) | Sliding-Win (ms) | SAVE (ms) | SAVE+ (ms) | SAVE-Tolerant (ms) | SAVE p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `1row_json` | 1 | 32.5 | 30.6 | **33.6** | 33.2 | 28.4 | 34.2 |
| `piguard` | `30row_csv` | 36 | 109.3 | 154.4 | **146.0** | 248.9 | 265.6 | 154.8 |
| `prompt-guard-2-86m` | `1row_json` | 1 | 28.1 | 29.1 | **27.8** | 27.8 | 28.4 | 28.1 |
| `prompt-guard-2-86m` | `30row_csv` | 36 | 106.2 | 188.8 | **159.1** | 286.3 | 307.5 | 163.2 |
| `pangolin-base` | `1row_json` | 1 | 19.3 | 29.2 | **29.3** | 29.2 | 26.7 | 29.4 |
| `pangolin-base` | `30row_csv` | 36 | 91.7 | 139.6 | **98.1** | 181.2 | 184.8 | 103.3 |
| `sentinel` | `1row_json` | 1 | 25.2 | 26.9 | **31.7** | 31.6 | 49.6 | 32.1 |
| `sentinel` | `30row_csv` | 36 | 224.8 | 354.6 | **226.5** | 425.5 | 453.5 | 240.4 |

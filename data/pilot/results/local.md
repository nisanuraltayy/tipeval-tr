W1203 20:24:22.163000 22926 torch/distributed/elastic/multiprocessing/redirects.py:35] NOTE: Redirects are currently not supported in MacOs.
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/BAAI/bge-m3: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'BAAI/bge-m3'.
Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]Loading weights: 100%|██████████| 391/391 [00:00<00:00, 59421.46it/s]
done: bge-m3 {'model_id': 'BAAI/bge-m3', 'dtype': 'default', 'dimension': 1024, 'max_seq_length': 8192, 'load_s': 2.65, 'index_s': 24.9, 'query_latency': {'p50_s': 0.0148, 'p95_s': 0.0742, 'max_s': 0.1459}}
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/BAAI/bge-reranker-v2-m3: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'BAAI/bge-reranker-v2-m3'.
Loading weights:   0%|          | 0/393 [00:00<?, ?it/s]Loading weights: 100%|██████████| 393/393 [00:00<00:00, 11432.11it/s]
done: bge-reranker-v2-m3 on mps {'p50_s': 1.7938, 'p95_s': 1.8179, 'max_s': 1.8261}
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/BAAI/bge-reranker-v2-m3: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'BAAI/bge-reranker-v2-m3'.
Loading weights:   0%|          | 0/393 [00:00<?, ?it/s]Loading weights: 100%|██████████| 393/393 [00:00<00:00, 31616.57it/s]
done: bge-reranker-v2-m3 on cpu {'p50_s': 3.7997, 'p95_s': 3.8694, 'max_s': 3.9158}
Pilot: 40 questions, 365 chunks, device mps

| Arm | recall@5 [95% CI] | MRR [95% CI] | recall@30 |
|---|---|---|---|
| bm25 | 0.375 [0.225, 0.525] | 0.199 [0.130, 0.290] | 0.625 |
| dense:bge-m3 | 0.425 [0.275, 0.575] | 0.282 [0.183, 0.406] | 0.800 |
| hybrid:bge-m3 | 0.525 [0.375, 0.675] | 0.320 [0.212, 0.434] | 0.725 |
| hybrid:bge-m3+rerank:bge-reranker-v2-m3 | 0.600 [0.450, 0.750] | 0.472 [0.343, 0.608] | 0.725 |

| Model | load s | index s | query p50 / p95 s |
|---|---|---|---|
| bge-m3 (1024d, default) | 2.65 | 24.9 | 0.0148 / 0.0742 |

| Reranker | device | rerank 30 pairs p50 / p95 / max s |
|---|---|---|
| bge-reranker-v2-m3 | mps | 1.7938 / 1.8179 / 1.8261 |
| bge-reranker-v2-m3 | cpu | 3.7997 / 3.8694 / 3.9158 |

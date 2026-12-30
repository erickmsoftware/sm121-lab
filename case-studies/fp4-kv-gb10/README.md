# Data for the NVFP4 KV cache case study

[Case study](../fp4-kv-gb10.md)

- `benchmarks/`: original client results for each of the four serving configurations, including the initial 20-question check.
- `kv_capacity.json`: KV cache capacity recorded in each server log.
- `gsm8k_summary.json`: GSM8K scores, Wilson intervals and paired exact McNemar tests.
- `gsm8k_per_problem.json`: parsed answer and correctness for each problem. Full model completions are not included.
- `rescore.py`: scoring script that reproduces the GSM8K results in the case study from full completions. It writes `rescored.json` in the current directory.

To score full outputs from another run with the same JSON structure (`{"details": [{"i", "gold", "ok", "text"}, ...]}`):

```bash
python3 rescore.py nvfp4_cake.json nvfp4_triton.json bf16.json
```

The standalone FlashInfer kernel timings and test counts in the case study are recorded in [FlashInfer PR #11567](https://github.com/flashinfer-ai/flashinfer/pull/11567); they are not part of these serving results.

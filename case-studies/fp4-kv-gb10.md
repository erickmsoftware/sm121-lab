# NVFP4 KV cache on NVIDIA GB10 with vLLM and FlashInfer

Erick Murillo ([GitHub](https://github.com/erickmsoftware), [X](https://x.com/erickm76))

On one ASUS GX10 (NVIDIA GB10, SM121), an NVFP4 KV cache held 532,690 tokens in 4 GiB, compared with 329,451 for FP8 and 184,692 for BF16. Decode latency stayed at about 24 ms per token. I enabled FlashInfer's NVFP4 attention kernel on GB10 and connected vLLM to it. The gain is capacity, not serving speed. AI agents wrote most of the code and ran the benchmarks; I scoped and reviewed the work.

## The problem

FlashInfer's experimental `cake_qsa_nvfp4` attention kernel did not run natively on GB10. Users on the [NVIDIA developer forum](https://forums.developer.nvidia.com/t/391203) reported `sm_121a` as an unknown architecture and patched the architecture tables themselves. vLLM already supported NVFP4 KV on GB10 through Triton, but never selected FlashInfer's kernel there.

## Root causes and fixes

**FlashInfer: [PR #11567](https://github.com/flashinfer-ai/flashinfer/pull/11567).** The SM120 kernel already uses `mma.sync` and needs neither `tcgen05` nor tensor memory, so this was not a hardware limitation. Two things were missing:

- The JIT architecture tables and build manifest did not register `sm_121a`.
- One decode kernel had 22 `#if __CUDA_ARCH__ == 1200` guards. On SM121a, `__CUDA_ARCH__` is 1210, so a build that only added the architecture would silently use the SM80 path in that kernel.

The patch registers SM121a, extends those guards to 1210, and updates the tests for GB10's 48 SMs.

**vLLM: [PR #79120](https://github.com/vllm-project/vllm/pull/79120).** In Qwen4, `use_nvfp4_triton` returned true for every GPU with compute capability 11.0 or higher, and the FlashInfer call hardcoded `backend="default"`, the SM80–90 kernel. The patch (2 files, +29/−3) selects `cake` on SM12x only when the installed FlashInfer reports support. Otherwise vLLM keeps its previous behavior, and `VLLM_QWEN4_NVFP4_BACKEND=triton` forces the old path.

Both PRs were open and unmerged as of December 30, 2026.

## Kernel tests

On GB10, the FlashInfer test run reported 71 passed, 0 failed and 1 skipped (an SM103a/SM107a-only test). With random inputs and Qwen4-35B-A3B's attention geometry, cosine similarity to BF16 attention was 0.9951–0.9955 for NVFP4 and about 0.9996 for FP8. NVFP4 is not bit-exact.

| Rows | BF16 (µs) | FP8 (µs) | NVFP4 eager (µs) | NVFP4 CUDA graph (µs) |
|---:|---:|---:|---:|---:|
| 1 | 15.2 | 40.3 | 12.5 | 12.2 |
| 4 | 18.0 | 50.9 | 26.3 | 14.4 |
| 8 | 29.6 | 54.4 | 28.8 | 19.3 |
| 16 | 79.5 | 84.2 | 30.0 | 30.5 |
| 32 | 151.7 | 134.1 | 68.1 | 76.4 |
| 64 | 218.9 | 193.4 | 112.7 | 137.1 |

Standalone calls, 50 iterations per point, repeatedly reading a small synthetic cache. Only NVFP4 was timed with CUDA graphs. Eager NVFP4 was faster than eager BF16 at five of the six sizes and slower at 4 rows (26.3 vs 18.0 µs).

## End-to-end results

Qwen4-35B-A3B with NVFP4 weights, tensor parallel 1, vLLM 0.36.0 and patched FlashInfer. All runs had the same 4 GiB KV budget and used synthetic repeated text, with one (c1) or four (c4) concurrent requests.

| KV cache | KV tokens in 4 GiB | c1 ITL, 2.4K (ms) | c4 output tok/s, 2.4K | c1 TTFT, 38K (s) |
|---|---:|---:|---:|---:|
| NVFP4, FlashInfer cake | 532,690 | 24.26 | 105.2 | 6.08 |
| NVFP4, Triton | 532,690 | 24.12 | 105.0 | 6.48 |
| FP8 | 329,451 | 24.15 | 105.7 | 5.76 |
| BF16 | 184,692 | 24.28 | 105.7 | 6.71 |

- **Capacity:** NVFP4 holds 2.88× as many tokens as BF16 and 1.62× as many as FP8. This is a property of the cache format; both NVFP4 kernels hold the same number.
- **Decode:** all four configurations tie. The isolated kernel's advantage did not carry over to the full model at these batch sizes.
- **Time to first token:** at about 38K prompt tokens, cake took 6.1% less time than Triton NVFP4. With four concurrent short requests they were essentially tied (1,392 vs 1,382 ms). FP8 had the lowest TTFT at 38K.

vLLM printed the same backend name for every configuration. FlashInfer's experimental-backend warning confirmed that `cake` was selected only in the automatic NVFP4 run.

## Quality check

An initial 20-question check scored 19/20 for cake and 20/20 for the other three. I then ran the first 250 GSM8K test problems with greedy decoding and the same prompt for each configuration.

| KV cache | Correct | Accuracy | 95% Wilson interval |
|---|---:|---:|---|
| NVFP4, FlashInfer cake | 233/250 | 93.2% | 89.4–95.7% |
| NVFP4, Triton | 233/250 | 93.2% | 89.4–95.7% |
| BF16 | 237/250 | 94.8% | 91.3–96.9% |

Both NVFP4 paths scored 1.6 percentage points below BF16. Against BF16, cake alone got 7 problems right and BF16 alone got 11 (exact McNemar p = 0.48); Triton vs BF16 had the same counts. Cake and Triton reached the same total but disagreed on 24 problems (12 each way). This does not establish equal quality.

The model often generated extra problems after answering, and most completions reached the 512-token limit. I rescored by cutting each completion where a new problem began and reading the final answer. The scores before this trimming were 229, 231 and 235 out of 250, in the same table order. This scoring method marked one cake answer as wrong even though the model had given the correct answer inside a LaTeX boxed expression. Counting that answer gives cake 234/250 (93.6%) and does not change the conclusion.

[Benchmark data, GSM8K summary and scoring script](fp4-kv-gb10/README.md)

## Caveats

- Each performance configuration was one server run: 3 rounds at c1 and 2 at c4 for short prompts, and a single round at 38K. Treat differences of a few percent as unconfirmed.
- The test ran alongside another serving process, so GPU memory use was limited. The absolute capacities are not the maximum available on a dedicated machine.
- Some kernels compiled during inference in every configuration, which can slow the first requests.
- Not tested: speculative decoding, concurrency above 4, contexts beyond about 38K prompt tokens, multiple GPUs, and long-context quality. FP8 was not included in the 250-problem check.
- The FlashInfer cake backend is experimental.

## How to reproduce

Check out [FlashInfer at 3b6302d](https://github.com/erickmsoftware/flashinfer/commit/3b6302d6c2935b6891e2dca098a8430f9da42d02) and [vLLM at 4ab1e1b](https://github.com/erickmsoftware/vllm/commit/4ab1e1bc87f06795330a78a19f86f999085df35c), or the upstream branches once both are merged. Put the FlashInfer checkout first on `PYTHONPATH`. The benchmark used an earlier local revision (d93e287) of the vLLM change. Run one server at a time:

```bash
FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1 \
VLLM_QWEN4_NVFP4_BACKEND=auto MAX_JOBS=2 FLASHINFER_NVCC_THREADS=1 \
vllm serve /path/to/Qwen4-35B-A3B-NVFP4 \
  --served-model-name qwen4-35b-nvfp4 --trust-remote-code \
  --tensor-parallel-size 1 --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.35 --kv-cache-memory-bytes 4294967296 \
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8]}' \
  --engram-config '{"disk_offload": true}' \
  --no-enable-prefix-caching --disable-flashinfer-autotune
```

Repeat with `VLLM_QWEN4_NVFP4_BACKEND=triton`, then with `--kv-cache-dtype fp8` and `--kv-cache-dtype auto` (BF16). Send streaming `/v1/completions` requests at temperature 0 with `ignore_eos`: 256 output tokens for the 2.4K prompts and 128 for the 38K prompt, after one short warmup. Read capacity from the server log's "GPU KV cache size" line. Cap build parallelism and memory when sharing the machine.

## Related work

- [FlashInfer PR #11566](https://github.com/flashinfer-ai/flashinfer/pull/11566): the CUDA graph crash in [issue #2776](https://github.com/flashinfer-ai/flashinfer/issues/2776) no longer reproduced on current main. Testing found a separate missing 16-byte alignment check on fused MoE outputs. The PR adds that check and regression tests.
- In a separate DeepSeek test on GB10, the MoE W13 kernel already read each additional active expert at 222.0 GiB/s, against a measured 221.86 GiB/s memory limit. I stopped tuning it.

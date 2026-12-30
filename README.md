# sm121-lab

[![CI](https://github.com/erickmsoftware/sm121-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/erickmsoftware/sm121-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Reproducible microbenchmarks, NVMe offload stall profiling, and `0-ULP` determinism harnesses for **Blackwell `SM120`/`SM121`** (NVIDIA GB10 / DGX Spark, RTX 50-series) and switchless ConnectX-7 RoCE inference labs.

All numbers below are generated directly from [`results/gb10_sm121_baseline.json`](results/gb10_sm121_baseline.json) on real hardware — no synthetic estimates, no cherry-picked arms.

---

## Hardware Testbed

- **Primary Build & Microbenchmark Node (`gb10`, standalone):**
  - GPU: `NVIDIA GB10` (`SM121`, compute capability `12.1`)
  - CPU / Memory: `20` ARM64 cores, `121.86 GiB` unified memory
  - Software: Linux `7.3.6-47-omarchy` (`aarch64`), driver `620.85.02`, CUDA toolkit `13.4` (`V13.4.92`), PyTorch `2.14.1+cu130` (`CUDA 13.0` wheel)
  - Storage: `nvme0n1` (`931.51 GiB`, `ESL01TBTLCZ-27J2-TYN`, `16.0 GT/s PCIe x4` = **Gen4 x4**)
  - Network HCAs: `rocep1s0f0`, `rocep1s0f1`, `roceP2p1s0f0`, `roceP2p1s0f1` (ConnectX-7 RoCE)
- **3-Node Serving Cluster (`tp3-triangle`):** 3× ASUS Ascent GX10 (`GB10` / `SM121`, switchless ConnectX-7 RoCE, PCIe Gen4 NVMe)

---

## Measured GB10 (`SM121`) Baseline

Captured directly from [`results/gb10_sm121_baseline.json`](results/gb10_sm121_baseline.json) (`warmup=20`, `iters=50`, CUDA events).

### STREAM Bandwidth (`float32`)

| Size (MiB) | Copy (GiB/s) | Copy med (ms) | Triad (GiB/s) | Triad med (ms) |
|---:|---:|---:|---:|---:|
| 64 | 217.56 | 0.5745 | 219.24 | 0.8552 |
| 256 | **221.86** | 2.2537 | **220.98** | 3.3940 |
| 1024 | 198.60 | 10.0705 | 217.36 | 13.8019 |

### Dense GEMM (`torch.mm`)

| Dtype | M | K | N | Median (ms) | TFLOPS | Eff. BW (GiB/s) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 1 | 4096 | 4096 | 0.1413 | 0.24 | 221.25 |
| `bf16` | 4 | 4096 | 4096 | 0.1373 | 0.98 | **228.08** |
| `bf16` | 16 | 4096 | 4096 | 0.1455 | 3.69 | 216.52 |
| `bf16` | 1024 | 4096 | 4096 | 0.3349 | **102.59** | 139.96 |
| `bf16` | 4096 | 4096 | 4096 | 1.6885 | 81.40 | 55.52 |
| `bf16` | 16 | 2048 | 7168 | 0.1301 | 3.61 | 212.27 |
| `bf16` | 1024 | 2048 | 7168 | 0.3492 | 86.10 | 128.64 |
| `fp16` | 1 | 4096 | 4096 | 0.1424 | 0.24 | 219.61 |
| `fp16` | 4 | 4096 | 4096 | 0.1382 | 0.97 | 226.55 |
| `fp16` | 16 | 4096 | 4096 | 0.1434 | 3.74 | 219.64 |
| `fp16` | 1024 | 4096 | 4096 | 0.3431 | **100.14** | 136.61 |
| `fp16` | 4096 | 4096 | 4096 | 1.8939 | 72.57 | 49.50 |
| `fp16` | 16 | 2048 | 7168 | 0.1305 | 3.60 | 211.56 |
| `fp16` | 1024 | 2048 | 7168 | 0.4126 | 72.86 | 108.86 |

### CUDA Graph Launch Overhead (64-op chain) & Determinism Self-Test

- Eager median: **`204.11 µs`** → CUDA Graph replay median: **`52.43 µs`** (**`3.89×` faster**)
- Repeat `0-ULP` check (`bf16` matmul): **`true`** (`max_ulp = 0`)
- Batch invariance (`c1` / `c4` / `c16` row-0 SHA-256): **`true`** (`9ff4ccf68ac03d15...`)

---

## Multi-Node Lab Case Study (3× GX10, DeepSeek-V4.1-Flash-1214)

Using the same unconfounded-control and `/proc/diskstats` NVMe-stall methodology in this repo on `tp3-triangle` (`KV 4.91 GiB`, `dgx-spark-memory-saver 0.4.2`, `TinyERC4`):

- **4-Arm Speculative Decoding Ablation:** A 5,200-line top-2 tree verification stack looked like `+4.01%` (8-point sum) against an older baseline. A 4-arm control showed the real gain was one 2-file (`+289/-13`) MXFP8 per-tile top-2 fix: **`+1.8%–2.4%`** on prose `c1–c4`, **`+0.58%`** 10-pt agg tok/s (`+0.83%` with the 1M Engram cache), `+9.10` unweighted 10-pt pct-sum, at `+3.3–3.7 µs/call`, `0-ULP`. The tree stack was net negative on top of that kernel (`-3.19` median unweighted 8-pt pct-sum vs `TREE=0`). Submitted as [`christopherowen/spark-ds41f#1529`](https://github.com/christopherowen/spark-ds41f/pull/1529).
- **NVMe Offload Stall Reduction (Gen4 NVMe):** Snapshotting `/proc/diskstats` during decode exposed `~21.4 s`/node of cumulative `nvme0n1` read wait at default auto-sized Engram row cache (`262,144` rows/table). Raising `SPARK_DS41F_ENGRAM_CACHE_ROWS=1048576` (`+0.40 GiB`/rank) cut decode NVMe read wait by **`-80%`** (`~21.4 s → ~4.2 s`/node) and hit **`3,664.6` agg tok/s** (`10/10` points green).

---

## Single-GPU Case Study: NVFP4 KV Cache on GB10

- **[NVFP4 KV cache on NVIDIA GB10 with vLLM and FlashInfer](case-studies/fp4-kv-gb10.md)** — Qwen4-35B-A3B with a 4 GiB KV cache: NVFP4 held 2.88× as many tokens as BF16, with the same decode latency. Includes [benchmark data and the GSM8K scoring script](case-studies/fp4-kv-gb10/README.md).

## Quickstart

```bash
# Unit tests (CPU-only, no GPU needed)
uv run --with pytest pytest -v

# Collect host / GPU / PCIe Gen4-vs-Gen5 NVMe / RoCE HCA specs
uv run python benchmarks/system_info.py --out results/system_info.json

# Run STREAM, dense GEMM, and CUDA Graph overhead benchmarks on GPU
uv run python benchmarks/gpu_bandwidth_gemm.py --warmup 20 --iters 50 --out results/gpu_bandwidth_gemm.json

# Verify 0-ULP repeat determinism and c1/c4/c16 batch invariance
uv run python benchmarks/determinism_check.py --self-test

# Profile NVMe read/write IOPS and wait time around any workload
uv run python benchmarks/nvme_stall_probe.py --device nvme0n1 --out results/nvme_probe.json -- <command>
```

---

## Companion Flagship Repo

- **[`erickmsoftware/vllm-spark-tp`](https://github.com/erickmsoftware/vllm-spark-tp)** (`v0.4.0`, Apache-2.0) — Zero-fork `vllm.general_plugins` package adding `N=2/3/4` zero-copy ConnectX-7 UMA RDMA collectives (`vec128`, shard-only `ReduceScatter`, selective CQ, `dlopen("libibverbs.so.1")` ABI shim) and `Flex-TP TP=3/5/6/7` virtual head/`lcm(pad, tp)` vocab padding (`211/211` live GB10 CUDA+UMA+ABI+vLLM tests green, `0-ULP` FP32-ref verified). **Live 200G RoCEv2:** `TP=3` switchless triangle `4 KiB` **`11.07` vs `80.03 µs` (`7.23×`)** vs. tuned NCCL (crossover `>2 MiB`), `1 MiB/rank` shard-only `RS` **`2.95×` faster** than `v0.3.0` full-buffer (`220.32` vs `310.59 µs` NCCL); `TP=2` `4 KiB` **`9.81` vs `52.50 µs` (`5.35×`)** (crossover `>4 MiB`). **Live upstream `vLLM 0.35.0rc1` `Qwen/Qwen3-8B-FP8` `vllm serve` E2E (exact greedy match):** `TP=3` **`+6.8%` decode at `c=1`** (`63.07` vs `59.08` tok/s/user) / **`+3.1%` at `c=16`**; `TP=2` **`+3.2%` at `c=1`** / **`+2.2%` at `c=16`**. Receipts posted on [`vllm#72483`](https://github.com/vllm-project/vllm/issues/72483#issuecomment-8217559768).

---

## Upstream Contributions

| Status | Repository / PR | Summary |
|---|---|---|
| **Merged PR** | [`JordiPosthumus/ExamReflex#1`](https://github.com/JordiPosthumus/ExamReflex/pull/1) | Merged + `README.md` contributor credit: PyTorch Boundary-30 DPO KL cache/train parity (`160`/`106`/`138`/`426` pairs) & K2-vs-K3 fix, `TinyERC5` `mm1_` keying (`226` unique rows) & step-120 export, lossless chunked FP32 `log_softmax`. |
| Open PR | [`vllm-project/vllm#79120`](https://github.com/vllm-project/vllm/pull/79120) | Route Qwen4 NVFP4 KV attention to FlashInfer `cake_qsa_nvfp4` on SM12x (GB10/SM121; pairs with `flashinfer#11567`): **`2.88×`** KV capacity vs. BF16 / **`1.62×`** vs. FP8 at 4 GiB, `-6%` 38K TTFT, `93.2%` GSM8K (250, matches Triton), DCO green. |
| Open PR | [`flashinfer-ai/flashinfer#11567`](https://github.com/flashinfer-ai/flashinfer/pull/11567) | Enabled native GB10 `sm_121a` support for NVFP4 KV-cache attention (`cake_qsa_nvfp4`): fixed 22 `__CUDA_ARCH__ == 1200` guards; Qwen4-35B-A3B decode attention **`1.25×–2.61×`** faster than BF16 KV and **`1.41×–3.54×`** faster than FP8 KV (`rows=1..64`, cos `0.9955`, `71` passed on GB10). |
| Open PR | [`flashinfer-ai/flashinfer#11566`](https://github.com/flashinfer-ai/flashinfer/pull/11566) | Host-side 16B `output` alignment check in CUTLASS fused MoE + SM12x NVFP4 CUDA-graph regression test (`#2776`; `92/92` tactics, `51` graph sizes bit-exact, `compute-sanitizer` clean, CodeRabbit Minimal risk). |
| Open PR | [`vllm-project/vllm#78913`](https://github.com/vllm-project/vllm/pull/78913) | Startup (non-profiling, main + speculator groups) and `FlashInferImpl.forward` warning guard for NVFP4 KV pools exceeding XQA's 32-bit scale-factor page offset limit (`vllm#77946` / `flashinfer#11310`). |
| Open PR | [`flashinfer-ai/flashinfer#11556`](https://github.com/flashinfer-ai/flashinfer/pull/11556) | SM12x FP8 BMM/MM heuristic preferring `cuBLAS` for large unaligned-`N` weights at `M=3..32` (`#9557`; **`3.28×–4.23×`** on GB10 LM-head shapes, aligned-`N` stays `cutlass_sm12x`, `61` tests pass, CodeRabbit Minimal risk). |
| Open PR | [`sgl-project/sglang#62534`](https://github.com/sgl-project/sglang/pull/62534) | Guard empty and all-masked blocks from `NaN` in SM120 sparse GQA prefill (`12,288 → 0` NaNs, `30/30` byte-exact vs. Triton, `0` spills; independently verified on real SM120 RTX PRO 4000). |
| Open PR | [`flashinfer-ai/flashinfer#11441`](https://github.com/flashinfer-ai/flashinfer/pull/11441) | Non-finite score & ragged bounds fix in `sm120_dsa_indexer` (`34304eb5`, `#11429`): independently verified on RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.2 & 13.4) with **`405/405` passed** (`397 passed, 8 deselected` on GB10, `REG:168`/`64` `STACK:0`, CodeRabbit Low risk). |
| Open PR | [`tile-ai/tilelang#5505`](https://github.com/tile-ai/tilelang/pull/5505) | Decline warp specialization when versioned shared buffers escape `T.Pipelined` (pre/post-loop) or conflict in `num_stages` (`#5386`; `sm_90`/`sm_100`/`sm_120`/`sm_121` compile clean, live GB10 `max_abs_diff = 0.015625`, `122/124` transform tests pass; 2 existing 128/144 KiB tests exceed GB10's 101 KiB smem cap). |
| Open PR | [`tile-ai/tilelang#5482`](https://github.com/tile-ai/tilelang/pull/5482) | Decline producer-less/consumer-less pipelines in `RoleBasedScheduler` (`#5460`; `46` auto_schedule + `79/79` materialize_ws pass; GB10 `max_abs_diff = 0.000010`). |
| Open PR | [`tile-ai/tilelang#5475`](https://github.com/tile-ai/tilelang/pull/5475) | Match thread index dtype in `LowerHopperIntrin`, `LowerSharedBarrier`, and `LowerSharedTmem` (`#5455`; `18` pass; GB10 `max_abs_diff = 0.0`). |
| Open PR | [`tile-ai/tilelang#5369`](https://github.com/tile-ai/tilelang/pull/5369) | Add `"memory"` clobbers to 16 CUDA barrier/fence inline `asm volatile` wrappers in `barrier.h` (SM90+ gated; `5/5` pass on GB10). |
| Open PR | [`christopherowen/spark-ds41f#1541`](https://github.com/christopherowen/spark-ds41f/pull/1541) | ARM64 `dsb sy` drain after `CTRL_ROWS_SEQ` `stlr`, slow-poll `nanosleep` + `fence.acq_rel.sys` + pre-trap `fence.sc.sys` re-check, and diagnostic tag (`#1531`; stdlib `unittest` + ARM64 `gcc -Wall -Wextra` clean, `20,000`-step GB10 stress run `failed=0`). |
| Open PR | [`christopherowen/spark-ds41f#1529`](https://github.com/christopherowen/spark-ds41f/pull/1529) | Exact per-tile top-2 in MXFP8 DSpark Markov draft head (`+1.8%–2.4%` prose `c1–c4`, `+0.58%` 10-pt agg tok/s, `+9.10` unweighted pct-sum, `0-ULP`). |
| Merged Credit | `christopherowen/spark-ds41f` (`36c413a2c`) | `doctor --download` resilience (`#1430`) and TP3 16K prefill enablement (`#1452`). |
| Issue / RCA | [`christopherowen/Sonar#2`](https://github.com/christopherowen/Sonar/issues/2) | Dual-reasoning SSE hash false positive in `sonar/matrix.py:526-544`. |

---

## Consulting, Hardware Loans & Sponsorships

For fixed-scope 1–2 week `SM120`/`SM121` kernel & multi-node RoCE sprints, Gen4 vs. Gen5 NVMe scaling studies, or team sponsorships, open a thread in [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions).

MIT Licensed — see [`LICENSE`](LICENSE).

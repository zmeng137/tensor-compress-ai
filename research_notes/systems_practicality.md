# Systems practicality of tensor-network / low-rank factorized LLMs (latency, throughput, memory traffic, energy, kernels)

Status: late December 2026. Labels used on every number:
- **[M]** measured on real hardware by the cited authors. **[M-here]** measured by me on this machine's CPU.
- **[S]** simulated or synthesised (not silicon). **[E]** estimated by the authors from a per-operation model.
- **[C]** computed by me with `tt_cost_model.py` (same folder; `python3 tt_cost_model.py verify|tables|roofline|recon|model|checks|bench`).
- **[V]** vendor claim. **[2nd]** read only in a search-result summary, not in the source itself.

"c" is parameter compression (dense params / factor params). "Keep ratio 0.8" means 80% of parameters kept, so c = 1.25.

## 1. Cost model: when does a TT-matrix / MPO layer cost less than dense or SVD?

### Takeaway
At equal parameter count, contracting an MPO costs far more FLOPs than SVD. For d = 2 the rule is exact: FLOPs / dense = g / c, where g is the block granularity (g = 64 for a balanced 4096 x 4096 split). At the 2-4x compression LLMs tolerate, a balanced MPO therefore needs 16-256x dense FLOPs in a sweep. It can win only where the layer is memory-bandwidth bound (decode with very few tokens per step). At prefill it loses, and the best strategy there is to rebuild the dense matrix, which can never beat dense.

### Cited Findings

**Formulas (W is M x N, cores r_{i-1} x m_i x n_i x r_i, batch of B vectors, 1 FLOP = one multiply or one add). All derived here, [C].**

| Quantity | Dense GEMM | Rank-k SVD | TT-matrix, left-to-right sweep |
|---|---|---|---|
| Parameters | MN | k(M+N) | sum_i r_{i-1} m_i n_i r_i |
| FLOPs | 2MNB | 2k(M+N)B | 2B sum_i (m_1..m_{i-1})(n_{i+1}..n_d) r_{i-1} m_i n_i r_i |
| Weight bytes read (w bytes/param) | wMN | wk(M+N) | w x parameters |
| Intermediate elements | 0 | kB | sum_{i<d} (m_1..m_i) r_i (n_{i+1}..n_d) B |
| GEMM calls | 1 | 2 | d (d-1 of them batched) |
| Permutations of activations | 0 | 0 | 0 with strided-batched GEMM; d-1 if each step must be one plain GEMM |

- Zero-permutation scheme: step i is a batched GEMM with batch count m_1..m_{i-1}, a shared left matrix (m_i r_i) x (r_{i-1} n_i), and right-hand width n_{i+1}..n_d B. Core layout is fixed offline. The price is many small GEMMs in the late steps. Verified in numpy — [C, `verify`](tt_cost_model.py)
- Reuse identity: FLOPs / dense = (mean number of times each stored parameter is used per vector) / c. SVD has reuse 1. An MPO has reuse equal to the product of the uncontracted modes, and that is the origin of the extra FLOPs — [C](tt_cost_model.py)
- d = 2 with m = (g, M/g), n = (N/g, g): parameters are r(M+N) for **every** g, exactly like SVD of rank r, and FLOPs / dense = g / c. SVD is g = 1. A sum of r Kronecker products is the same object as a d = 2 TT of rank r — [C, `verify`](tt_cost_model.py)
- Rebuild-then-multiply for d = 2: FLOPs / dense = 1 + r/B — [C, `recon`](tt_cost_model.py)
- Verification: the formulas matched FLOPs counted inside instrumented numpy contractions for d = 2, 3, 4 (relative output error < 1e-15). The optimal-tree search matched `numpy.einsum_path('optimal')` on all six test cases — [C, `verify`](tt_cost_model.py)

**Worked examples: FLOPs relative to dense. "Sweep" = cheaper of the two sweep directions (independent of B). "Opt" = best contraction tree. SVD column = SVD with the same parameter count. [C, `tables`]**

| W (M x N) | d | r | c | Sweep | Opt B=1 | Opt B=32 | Opt B=2048 | SVD, same params |
|---|---|---|---|---|---|---|---|---|
| 4096 x 4096 | 2 | 16 | 128 | 0.50 | 0.50 | 0.50 | 0.50 | 0.008 |
| | 2 | 64 | 32 | 2.0 | 2.0 | 2.0 | 1.03 | 0.031 |
| | 2 | 256 | 8 | 8.0 | 8.0 | 8.0 | 1.13 | 0.125 |
| | 2 | 512 | 4 | 16 | 16 | 16 | 1.25 | 0.25 |
| | 3 | 16 | 228 | 1.13 | 1.13 | 1.09 | 1.01 | 0.004 |
| | 3 | 64 | 15.5 | 16.5 | 16.5 | 3.5 | 1.04 | 0.064 |
| | 3 | 128 | 3.9 | 65 | 65 | 7.0 | 1.09 | 0.25 |
| | 4 | 16 | 482 | 1.06 | 0.63 | 0.50 | 0.50 | 0.002 |
| | 4 | 64 | 31.5 | 16.3 | 4.0 | 2.1 | 1.03 | 0.032 |
| | 4 | 512 | 4.0 | 128 | 32 | 16.5 | 1.26 | 0.25 |
| 11008 x 4096 | 2 | 512 | 6.4 | 12 | 12 | 12 | 1.25 | 0.16 |
| | 3 | 128 | 4.0 | 32.6 | 32.6 | 5.5 | 1.08 | 0.25 |
| | 4 | 512 | 6.4 | 72 | 19 | 12.2 | 1.25 | 0.16 |
| 14336 x 4096 | 2 | 512 | 7.5 | 12 | 12 | 12 | 1.25 | 0.13 |
| | 3 | 128 | 7.9 | 32.6 | 32.6 | 5.5 | 1.08 | 0.13 |
| | 4 | 512 | 6.2 | 82.6 | 28.6 | 10.9 | 1.26 | 0.16 |

Mode splits: 4096 = 64x64 / 16x16x16 / 8x8x8x8; 11008 = 128x86 / 32x43x8 / 8x16x43x2; 14336 = 128x112 / 32x28x16 / 16x14x8x8.

**Break-even rank (largest r with sweep FLOPs <= dense) and the compression at that rank [C, `tables`]**

| W | d = 2 | d = 3 | d = 4 |
|---|---|---|---|
| 4096 x 4096 | r = 32, c = 64x | r = 15, c = 257x | r = 15, c = 546x |
| 11008 x 4096 | r = 42, c = 78x | r = 21, c = 142x | r = 18, c = 318x |
| 14336 x 4096 | r = 42, c = 91x | r = 21, c = 275x | r = 24, c = 554x |

- So "fewer parameters but more FLOPs than dense" holds for every balanced MPO with c below roughly 64-550x — [C](tt_cost_model.py)

**Sweep FLOPs / dense at fixed compression [C, `tables`]**

| W | c | SVD | d = 2 | d = 3 | d = 4 (best tree, B = 1) |
|---|---|---|---|---|---|
| 4096 x 4096 | 2 | 0.5 | 32 | 128 | 256 (64) |
| | 4 | 0.25 | 16 | 64 | 128 (32) |
| | 10 | 0.1 | 6.4 | 25 | 51 (12.7) |
| 14336 x 4096 | 4 | 0.25 | 22 | 64 | 128 (44) |

- Intermediates are large. At 4096 x 4096, d = 2, r = 512 the single intermediate has 512x the elements of the input vector: 2.1M elements, or 4 MB per token in BF16 — [C, `tables`](tt_cost_model.py)

**Decode versus prefill: idealised roofline, H100 SXM, 4096 x 4096 BF16, no launch cost. Entries are dense time / layer time; above 1 is a speedup. This is a MODEL, not a measurement. [C, `roofline`]**

| Layer | c | B=1 | B=8 | B=32 | B=128 | B=512 | B=2048 |
|---|---|---|---|---|---|---|---|
| Dense, 4-bit weights | 4 | 3.99 | 3.95 | 3.82 | 2.45 | 1.00 | 1.00 |
| SVD k = 512 | 4 | 3.99 | 3.95 | 3.82 | 3.40 | 3.47 | 4.00 |
| TT d=2 g=64 r=512, intermediates may spill to HBM | 4 | 3.99 | 0.45 | 0.37 | 0.38 | 0.50 | 0.80 |
| Same, ideal fused kernel (no spill) | 4 | 3.99 | 2.32 | 0.59 | 0.49 | 0.50 | 0.80 |
| TT d=2 g=8 r=512, ideal fused kernel | 4 | 3.99 | 3.95 | 3.82 | 1.23 | 0.50 | 0.80 |
| TT d=3 r=127 | 4 | 3.99 | 2.11 | 0.45 | 0.46 | 0.58 | 0.85 |

- Inputs: H100 SXM 3.35 TB/s and 1,979 TFLOPS BF16 "with sparsity" (I used half, 989) — [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/); 50 MB L2 — [NVIDIA Hopper blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/); A100 80GB 2,039 GB/s and 312 TFLOPS — [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/). A100 L2 of 40 MB is from memory, not verified.
- An ideal fused d = 2 TT stops beating dense at about B = (machine balance) x c / g. On H100 (balance 295 FLOP/byte), c = 4 gives B ~ 18 for g = 64 and B ~ 148 for g = 8. On A100 (153) the values are 10 and 77 — [C, `roofline`](tt_cost_model.py)
- With an assumed 3 us fixed cost per GEMM, the B = 1 gain at c = 4 on H100 falls from 3.99x to 1.53x (both SVD and TT). A dense 4096 x 4096 BF16 layer takes only 10 us of HBM time to begin with — [C, `roofline`](tt_cost_model.py)

**CPU check [M-here]: Threadripper PRO 5955WX, numpy/OpenBLAS 0.3.29, float32, 4096 x 4096, best of 7. Speedup over dense:**

| Layer (c = 4) | FLOPs/dense | 1 thread B=1 | 1 thread B=512 | 16 threads B=1 | 16 threads B=512 |
|---|---|---|---|---|---|
| SVD k = 512 | 0.25 | 6.3x | 3.9x | 2.3x | 3.4x |
| TT d=2 g=64 r=512 | 16 | 0.16x | 0.04x | 0.09x | 0.03x |
| TT d=3 r=127 | 64 | 0.06x | 0.02x | 0.04x | 0.01x |
| TT d=2 g=4 r=512 | 1.0 | 1.7x | 0.99x | 1.2x | 0.86x |
| Rebuild dense, then GEMM (g=64) | 1 + r/B | 0.01x | 0.47x | 0.00x | 0.32x |

- Caveat: generic numpy, not a tuned TT kernel. Weights may sit in cache, and batched matmul may not thread across the batch — [C, `bench`](tt_cost_model.py)

### Inferences
- The mode split matters more than the choice of TN family. Small g keeps SVD-like FLOPs while still changing which matricization is truncated. Whether small g keeps any accuracy benefit over SVD is an accuracy question, and I think it decides the project.
- For d = 4 the best tree merges neighbouring cores first, so it collapses towards d = 2. Deep MPOs give no compute benefit at useful ranks.
- A TT factor in BF16 at c = 4 reads the same bytes as plain 4-bit dense weights but needs 16x or more FLOPs. The real baseline is quantized dense, not BF16 dense.

### Gaps
- No GPU timing was run (excluded by the brief). The fused-kernel rows are upper bounds.
- The 3 us launch cost is an assumption; section 3 has the measured evidence on launch overhead.

## 2. Measured results for TT / tensorized transformers

### Takeaway
Real GPU evidence for MPO/TT LLM inference is about 1.25x, from non-peer-reviewed or vendor-affiliated papers without kernel-level detail. Large factors (10x-1000x) come from simulated ASICs against general GPUs. Training results conflict: the same research group reports TT training as both 2-3x faster and about 3x slower than dense on an RTX 3090.

### Cited Findings

**GPU and CPU**
- CompactifAI (MPO, LLaMA-2 7B, 8x A10G): "more than 25%" faster inference and 2x faster training [M]. Authors attribute the training gain to fewer parameters moved between GPU and CPU. No batch size or sequence length stated in the passages I read — [arXiv 2401.14109, Figs. 3-4](https://arxiv.org/abs/2401.14109)
- Minima (Tucker/TT/TR mix, Qwen3-32B, 36% fewer params, custom Triton/CUDA kernels, A100 80GB, 8K context): 40 -> 50 tok/s at one request (1.25x) and 34 -> 44 at 50 parallel requests (1.29x). The larger 75 tok/s figure includes speculative decoding [M] — [arXiv 2602.01613, Tables 1-2](https://arxiv.org/abs/2602.01613)
  - The same paper says naive TN layers "can be slower than dense baselines, even if they use fewer FLOPs, due to kernel launch overheads and poor memory locality" (sec. 3.5).
  - **Red flag [C, `checks`]:** 40 tok/s with 32.8B BF16 parameters needs 2.62 TB/s of weight reads, above the A100's 2.04 TB/s peak (ceiling about 31 tok/s). KV cache for 50 requests at 8K would be 107 GB on an 80 GB card. The stated setup cannot be complete.
- KARIPAP (iPEPS/TRG, LLaMA-2 7B, 8x H100): about 25% faster inference, 2x faster training [M, claimed]. These headline numbers and the 88%/93% variants match CompactifAI's. No energy data despite energy claims — [arXiv 2510.21844](https://arxiv.org/abs/2510.21844)
- CompactifAI Llama 3.3 70B on one Xeon 6737P, vLLM CPU build with AMX, 1,024 in / 1,024 out: 2.00 -> 3.86 output tok/s; disk 130 -> 65 GiB. Precision of the two models not stated [V] — [Multiverse, July 2026](https://multiversecomputing.com/resources/multiverse-computing-unveils-breakthrough-all-compactifai-models-now-run-on-intel-xeon-6)
- CoMERA training, 6-encoder transformer on MNLI, RTX 3090: about 3x faster per epoch **with CUDA Graphs**. Without them it "can take much longer time in small batch-size setting due to the launching overhead of too many small kernels". CodeBERT-large (4.23x compression): 2.3x and 1.9x faster in the two phases. Still slower than standard training on many GPUs [M] — [arXiv 2405.14377, secs. 4.3, 5.1, 5.4](https://arxiv.org/abs/2405.14377)
- The opposite result, RTX 3090, batch size 1, ATIS: 2-layer model takes 47 s/epoch dense, 144 s TT, 129 s bidirectional TT. 4-layer: 77 / 243 / 222 s [M] — [arXiv 2501.06663, Table V](https://arxiv.org/abs/2501.06663). TT is 2.7-3.2x slower than dense [C, `checks`]
- TensorSLM (TT on token embeddings only), Raspberry Pi 5, 50-token text: no latency gain. GPT-2 0.50 s -> 0.50 s (mild compression) or 0.71 s (maximum). The authors say it "does not provide latency reduction benefits" [M] — [arXiv 2506.13514, Table 6](https://arxiv.org/abs/2506.13514)
- Tensor-train primitives on GPU tensor cores (IEEE Trans. Computers 2024): TT fully connected layer 1.53x over a PyTorch implementation on CUDA cores; DMRG up to 14x over TensorNetwork [2nd] — [abstract listing](https://aminer.cn//pub/66ba99c701d2a3fbfc9a5087/high-performance-tensor-train-primitives-using-gpu-tensor-cores)

**FPGA**
- Alveo V80 LLM accelerator, 125 MHz, TT rank 16 plus INT4, versus the same accelerator without TT: MLP 3.22x / 3.88x, whole block 2.19x / 1.78x, first token 1.45x / 1.57x (ChatGLM3-6B / LLaMA2-7B). 59% / 49% higher throughput than an A100, whose software setup I did not find described [M] — [arXiv 2501.19135](https://arxiv.org/abs/2501.19135)
  - Only the MLP and output projection are tensorized. At rank 16 per-layer compression is about 480-1,450x, which is on the cheap side of my break-even: 0.28x dense FLOPs for the 4096 x 4096 output projection and 0.09x for one 4096/11008 MLP matrix, in the better sweep direction [C, `checks`].
- VU9P, TT + INT8 with latency-guided contraction order, versus INT8 dense with equal PE budget (ViT, ResNet-18): inference 3.28-4.00x, training 3.42-3.85x, power down 15.9-20.9% (inference) [M]. 25-50% of layers prefer a path that is **not** the minimum-MAC path; one ViT layer gains 23.5% latency with slightly more MACs [S] — [arXiv 2511.17971](https://arxiv.org/abs/2511.17971)

**ASIC (none is measured silicon)**
- TIE (ISCA 2019): versus EIE, 7.22-10.66x area efficiency and 3.03-4.48x energy efficiency [S, 2nd] — [record](https://api.crossref.org/works/10.1145%2F3307650.3322258)
- ETTE (ISCA 2023, 28 nm synthesis, 16 PEs, 135.6 mW): versus RTX 3090 on **dense** models 36.2-253.1x throughput; versus the GPU on **TT** models 6.5-63.3x [S vs M] — [ETTE PDF](https://par.nsf.gov/servlets/purl/10565929). It also reports a VGG-FC6 layer where TIE's scheme gives only 28.2x fewer FLOPs, far below its storage saving.
- FETTA (training, synthesised plus cycle-level model): 20.5x latency versus RTX 3090 dense; 10.2x / 4.2x versus RTX 3090 tensorized training with fixed / searched contraction order — [arXiv 2504.06474](https://arxiv.org/abs/2504.06474). Its GPU energy ratio is printed as 567.5x in the abstract and 576.5x in the introduction.
- Photonic TT accelerators (Dec 2026): simulation only, up to 1.3M parameters, Fashion-MNIST [S] — [arXiv 2612.36956](https://arxiv.org/abs/2612.36956)

### Inferences
- CoMERA's layout explains its speedup. It places all input modes first and all output modes last, so W = A_d B_d has matrix rank at most r_d (30 in Table 4) and FLOPs are 0.049x dense for its 768 x 3072 layer [C, `checks`]. That is a low-rank matrix with compressed factors, not an interleaved MPO. Its speedup should not be used as evidence for MPO layers.
- The two UCSB results probably differ because of CUDA Graphs and batch size (batch 1 in the slower case). I did not find a statement by the authors reconciling them.

### Gaps
- No independent, open, kernel-level GPU benchmark of an interleaved MPO layer in an LLM was found.

## 3. Contraction order, libraries, and GPU kernels

### Takeaway
No public GPU kernel specific to "TT-matrix times dense batch" at LLM shapes was found. The nearest work (Monarch/BLAST, Kronecker) shows that library-composed kernels lose to dense at prefill because of intermediates and permutations, and that fused kernels recover most of the loss. This is the clearest opening for a kernel expert.

### Cited Findings
- **Closest analogue.** Monarch and BLAST block-low-rank layers in Llama-7B, 2x compression, A40, BF16, batch size 1 [M] — [arXiv 2512.20861, secs. 3 and 5](https://arxiv.org/abs/2512.20861)
  - Single token: all three factorizations perform alike; compressing weights 2x "can nearly double throughput".
  - Multi-token: plain low-rank takes 0.53-0.59x the dense time. Monarch takes 1.14-1.68x and BLAST 2.63-4.31x, i.e. slower than dense.
  - Cause: the intermediate grows from n x r to b x n x r (b up to 16), plus permutations. Monarch has the same FLOPs as low-rank but falls into the memory-bound region.
  - Fix: custom Triton kernels with partial fusion. BLAST improves 3.05x end to end over its own baseline on Llama-7B/A40, and up to 1.48x over dense across models.
  - Full fusion of low-rank at r = 256 was slower than dense for all tested sizes.
- FastKron (single Kronecker product, V100): 0.95-4.51x versus cuBLAS on the small rectangular multiplies, 1.55-6.45x versus cuTensor on real shapes; transposes take up to 80% of GPyTorch's time [M] — [arXiv 2401.10187, PPoPP 2024](https://arxiv.org/abs/2401.10187)
- Kronecker-sparse (butterfly/Monarch) fused kernel: up to 50% of time in existing kernels is memory-bound permutation; median 1.4x faster over 600 patterns (A100, FP32); median energy down 15% (V100); ViT-S/16 latency down 22% [M] — [arXiv 2405.15013](https://arxiv.org/abs/2405.15013)
- Launch overhead:
  - Batch-1 decode of 7-8B models, BF16: an L4 reaches about 81% of its analytic memory floor, an H100 only 27%. CUDA Graphs alone give 1.259x on H100 and 1.028x on L4 [M] — [arXiv 2605.30571](https://arxiv.org/abs/2605.30571)
  - Repeat launch of a CUDA graph (CUDA 12.6, RTX 3060): about 2.5 us plus ~1 ns per node; in CUDA 11.8 about 2 us plus 200 ns per node [M] — [NVIDIA blog](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements)
- Contraction-order tools:
  - `torch.einsum` uses opt_einsum when installed, for three or more operands, default strategy "auto"; otherwise it contracts left to right — [PyTorch docs](https://docs.pytorch.org/docs/2.16/generated/torch.einsum.html)
  - cuTensorNet can mark inputs as Constant and cache intermediates across repeated contractions, which fits fixed weights with changing activations — [cuTensorNet overview](https://docs.nvidia.com/cuda/cuquantum/latest/cutensornet/overview.html)
  - CoMERA's Proposition 4.1: for large batches the FLOP-optimal order first merges groups of neighbouring cores, then applies them to the input — [arXiv 2405.14377, sec. 4.2](https://arxiv.org/abs/2405.14377). My optimal-tree search shows the same behaviour [C].

### Inferences
- Path finding is not the bottleneck. With at most 5 tensors, exhaustive search is trivial and paths are fixed offline. The open problem is choosing by time rather than FLOPs, and fusing steps so intermediates stay on chip.
- The published 0.53-4.31x pattern matches my roofline: fine at one token, memory-bound and slow at many tokens.

### Gaps
- No cuTensorNet benchmark on neural-network layers was found. cotengra was not evaluated (its docs page gave no usable text).
- I did not check whether cuBLAS strided-batched GEMM accepts a zero stride for the shared core.

## 4. Low-rank LLMs in serving engines

### Takeaway
I found no native support for SVD- or TT-factorized weights in vLLM, SGLang, llama.cpp or TensorRT-LLM. In the one standardized vLLM benchmark, SVD models with 80% of parameters kept were usually slower than dense end to end. Papers reporting large speedups mostly use their own scripts and large batches.

### Cited Findings

**LowRankArena: vLLM 0.18.1, Llama-3.1-8B BF16, keep ratio 0.8, A100 80GB, 1 request/s, max concurrency 16 [M] — [arXiv 2608.26389, Table 8 and App. A.2](https://arxiv.org/abs/2608.26389)**

| Method | Prefill-heavy E2E (4096 -> 32) | Balanced E2E (2048 -> 128) | Decode-heavy E2E (512 -> 512) | Decode-heavy output tok/s |
|---|---|---|---|---|
| Dense | 3,508 ms | 1,730 ms | 6,101 ms | 771 |
| SVD-LLM v1 | 3,853 ms | 3,031 ms | 11,251 ms | 417 |
| DoBi-SVD | 3,944 ms | 2,713 ms | 10,041 ms | 468 |
| Basis Sharing | 4,295 ms | 3,279 ms | 12,253 ms | 384 |

- On L40S, SVD-LLM v1 is roughly level with dense: 0.92x, 1.08x, 1.06x for the three profiles (Table 9) [M; ratios C].
- On RTX A5000 at keep ratio 0.6: time to first token improves 3.37x / 3.80x / 0.91x, but end-to-end speed is 1.06x / 0.80x / 0.68x (Table 3) [M].
- **Internal inconsistency:** Figure 6 shows decode throughput down to 0.80x; Table 8 implies about 0.54x for SVD-LLM v1. The figure appears to use a different device and ratio. Pruning rows in Table 8 look like a different load (3 prompts, concurrency 1), so I left them out.
- The benchmark used no custom kernels, so it measures today's stock path, not the limit of the method.

**Other measurements**
- FlashSVD v1.5 (LLaMA-7B, batch 1): 30.8 -> 12.2 ms/token (2.55x) by fusing projections and replaying CUDA graphs per layer; launches per token fall from 1,174 to 54 [M]. **The baseline is the same SVD checkpoint in a naive runtime, not the dense model** — [arXiv 2605.08314, Table 1, Fig. 1](https://arxiv.org/abs/2605.08314)
- SVD-LLM V2 (A100, batch 4, 1,024 in / 256 out): 1.29x / 1.63x / 2.08x / 2.71x at 20 / 40 / 60 / 80% compression [M] — [arXiv 2503.12340, Fig. 5](https://arxiv.org/abs/2503.12340)
- Contradicting evidence: on a B200, SVD-LLM changes LLaMA-2-13B decode throughput by -0.1% to -9.5%, while A3, which shrinks dimensions instead of adding factors, gains 6-30% [M] — [arXiv 2505.12942, Table 13](https://arxiv.org/abs/2505.12942)
- MoDeGPT (outputs smaller dense layers; LLaMA-2 7B, A100, 30% compression): 1.48x at batch 256, but single-stream latency 0.035 -> 0.034 s/token [M] — [arXiv 2408.09632, Table 34](https://arxiv.org/abs/2408.09632)
- SliceGPT (also smaller dense layers; H100): 25% slicing 1.06-1.55x; LLaMA-2 13B at 50% 1.15x [M] — [arXiv 2401.15024, Table 11](https://arxiv.org/abs/2401.15024)
- Dobi-SVD (A100): up to 1.75x at ratio 0.4 and 1.4x at 0.6. The 12.4x figure is a 12 GB Titan Xp where the dense model does not fit and is offloaded to CPU [M] — [arXiv 2502.02723, Table 10](https://arxiv.org/abs/2502.02723)
- NeuronMLP (SVD on AWS Trainium, ratio 0.05): 1.35x kernel, 1.21x end to end over AWS's kernel [M] — [arXiv 2510.25977](https://arxiv.org/abs/2510.25977)

**Obstacles with evidence**
- Quantized factors: CALDERA on A10G, batch 1, 7B: 61.7 tok/s with 16-bit factors, 46.3 with 4-bit factors, versus 87.7 for plain 2-bit QuIP# [M] — [arXiv 2405.18886, Table 6](https://arxiv.org/abs/2405.18886)
- Error amplification: a llama.cpp PR argued DeepSeek-V2's low-rank attention factors should stay unquantized because errors multiply through the product. Closed without merging — [llama.cpp #8194](https://github.com/ggml-org/llama.cpp/pull/8194)
- Compressed bytes are not automatically realised: on an L4, bitsandbytes 4-bit gives 59.4 ms/step versus 62.3 ms BF16, while a tuned int4 kernel gives 17.4 ms [M] — [arXiv 2605.30571](https://arxiv.org/abs/2605.30571)
- What engines do support: a low-rank *correction* added to a quantized matrix (SVDQuant, diffusion models), with a fused kernel — [TensorRT-LLM #15693](https://github.com/NVIDIA/TensorRT-LLM/pull/15693)

### Inferences
- KV cache is unchanged by weight factorization, so the benefit shrinks as concurrency grows (section 5).
- An MPO layer needs at least the runtime work SVD needed (fusion, graph replay, packed factors), plus handling of larger intermediates.

### Gaps
- Engine support was checked with one round of unauthenticated GitHub issue/PR searches. Absence of hits is not proof of absence.
- I found nothing on sharding TT cores for tensor parallelism.
- SVD-LLM v1 and Complete-SVD show throughput only as plots; I did not read values off them.

## 5. Where the bytes are, and where TN could help beyond weights

### Takeaway
Weights dominate traffic only at low concurrency. For Llama-3.1-70B in 4-bit with 8K contexts, KV reads equal weight reads at about 13 concurrent sequences. For large MoE models weights dominate *capacity* by a wide margin. The best-supported TN roles are therefore MoE weight capacity with on-the-fly decompression, and KV-cache factorization designed into the architecture.

### Cited Findings

**Weights versus KV cache (KV in BF16) [C, `model`]. B\* = number of concurrent sequences at which KV bytes equal weight bytes.**

| Model | KV per token | Weights FP16 / 4-bit | B\* FP16 @8K / 32K | B\* 4-bit @8K / 32K |
|---|---|---|---|---|
| Llama-3.1-8B | 128 KB | 16 / 4 GB | 15 / 3.7 | 3.7 / 0.9 |
| Qwen3-32B | 256 KB | 66 / 16 GB | 31 / 7.6 | 7.6 / 1.9 |
| Llama-3.1-70B | 320 KB | 141 / 35 GB | 53 / 13 | 13 / 3.3 |
| DeepSeek-V3 (MLA) | 69 KB | 1,342 / 336 GB | 2,331 / 583 | 583 / 146 |

- Layer, head and latent sizes read from the model configs: [Llama-3.1-8B mirror](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct), [Llama-3.1-70B mirror](https://huggingface.co/unsloth/Meta-Llama-3.1-70B-Instruct), [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3). DeepSeek-V3 has 671B parameters, 37B active per token — [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- For the dense models B\* also marks equal *read traffic* per decode step. For DeepSeek-V3 it is capacity only, since each token touches a fraction of the experts.
- Upper bound on decode speedup from 4x smaller weights, Llama-3.1-70B at 8K context [C, `model`]:

| Baseline weights | B = 1 | B = 32 | B = 128 |
|---|---|---|---|
| FP16 | 3.79x | 1.87x | 1.28x |
| 4-bit | 3.30x | 1.28x | 1.08x |

- KV cache is shrinking through architecture: DeepSeek-V4 needs 9.62 GiB per 1M-token sequence in BF16, against an estimated 83.9 GiB for a V3.2-style stack — [vLLM blog](https://vllm.ai/blog/2026-04-24-deepseek-v4?lang=en-US)

**KV-cache factorization**
- MLA (DeepSeek-V2, low-rank latent KV): KV cache down 93.3% and maximum generation throughput 5.76x versus DeepSeek 67B; the throughput gain reflects the whole architecture, not MLA alone [M] — [arXiv 2405.04434](https://arxiv.org/abs/2405.04434)
- Tensor Product Attention: caches (R_K + R_V)(h + d_h) numbers per token instead of 2 h d_h. The authors report FlashTPA decoding competitive with or faster than MHA/GQA/MLA, more so at long sequences [M, plots only] — [arXiv 2501.06425](https://arxiv.org/abs/2501.06425)
- Kronecker Product Attention (Oct 2026): 6.4-10x KV compression, trained from scratch at 353M-1.5B; I found no latency measurement — [arXiv 2610.12657](https://arxiv.org/abs/2610.12657)
- Post-hoc low-rank KV is fragile: caching SVD latents at 50% rank made LLaVA-Next 7B decode *slower* than uncompressed flash decoding on an RTX 4090. Per-head SVD with a fused kernel gives 1.3-1.8x (RTX 4090) and 1.1-2.3x (RTX 5090) [M] — [arXiv 2604.02570, sec. 3, Table 5](https://arxiv.org/abs/2604.02570)

**MoE and on-the-fly decompression**
- SLBF (shared low-rank bases across experts, rebuilt at run time; Mixtral-8x7B, vLLM, 2x H100): weights 87.5 -> 61.5 GiB, maximum concurrency 75 -> 115 requests, throughput 9,469 -> 8,319 tok/s (0.88x) at 96 prompts [M] — [arXiv 2610.09342, App. B.5](https://arxiv.org/abs/2610.09342)
- MoEWeaver (shared base on GPU, low-rank deltas on CPU; RTX 4090, PCIe 3): 2.1-2.3x over llama.cpp and vLLM offloading, about 5-7 tok/s, with accuracy below the offloaded full model (it keeps 78.9-88.4% of it) [M] — [arXiv 2612.13719](https://arxiv.org/abs/2612.13719)
- DFloat11 (lossless weight decompression per transformer block, A100): overhead is constant and independent of batch size, so large token batches amortise it [M] — [arXiv 2504.11651](https://arxiv.org/abs/2504.11651). TT rebuild has the same structure: 1 + r/B [C].
- vLLM has an open RFC for expert offloading with a GPU cache — [vLLM #38256](https://github.com/vllm-project/vllm/issues/38256)

**Activations**
- Decomposing activations at run time added 38% end-to-end latency (Llama2-7B, 4K tokens, A100); the proposed fix is a co-accelerator [M / S] — [arXiv 2510.13147](https://arxiv.org/abs/2510.13147)

### Inferences
- Most attractive niche: MoE experts as a higher-order tensor (expert x in x out) with shared cores. Capacity is the constraint, and decompression cost can be spread over many tokens. Published work uses shared matrix bases; I did not find a measured TT/Tucker version.
- For dense models served at high concurrency in 4-bit, further weight compression gives under 1.3x even with free arithmetic.

### Gaps
- No production-wide measurement of the weights/KV/activation split was found. The table is arithmetic from configs.
- I found no measured use of TT for communication compression in LLM serving, and did not search it in depth.

## 6. Energy claims

### Takeaway
The only third-party energy measurement of a TN-compressed LLM that I found (SopraSteria on CompactifAI) shows real savings per token, about 26% in total and 40% on the GPU, but **no speedup per token**. On GPU, TT training used 2.5-2.9x *more* energy than dense in the one paper that tabulates it.

### Cited Findings
- SopraSteria (July 2025): Llama 3.1 8B versus a CompactifAI version, one V100S 32GB, 104 questions, CodeCarbon 2.5.0 in machine mode [M; CPU part partly modelled] — [arXiv 2507.08836, sec. 4.1](https://arxiv.org/abs/2507.08836)

| 1,000-token setting | Original | Compressed | Change |
|---|---|---|---|
| Time | 28.79 min | 23.56 min | -18.17% |
| GPU energy | 0.0801 kWh | 0.0397 kWh | -50.5% |
| Total energy | | | -39.09% |
| Tokens generated | | | -18.11% |
| Total energy per token | | | -25.60% |

  - The time saving equals the token saving: time per token ratio 0.999. Mean GPU power falls from 167 W to 101 W [C, `checks`].
  - The paper does not state the compression ratio or precision of the compressed model in the parts I searched, so quantization cannot be excluded as a cause.
  - **Correction:** the "-20%" sometimes attached to this study refers to the team's earlier *quantization* experiments (sec. 1), not to CompactifAI.
- Multiverse claims 84% better energy efficiency and 40% faster inference for its Llama 3.1-8B [V, 2nd] — [insideHPC, April 2025](https://insidehpc.com/2025/04/multiverse-says-it-compresses-llama-models-by-80/). The independent study above does not support the speed part.
- TT training on GPU costs more energy. RTX 3090, system-level power, 2-layer: dense 7.1 kJ/epoch, TT 20.2, bidirectional TT 17.8; the FPGA design 5.1. 4-layer: 11.6 / 33.5 / 30.6 / 9.0 kJ. GPU values measured; FPGA power from synthesis and implementation reports — [arXiv 2501.06663, Table V](https://arxiv.org/abs/2501.06663). The advertised "up to 4.0x less energy" is against *TT training on the GPU*; against dense GPU training it is about 1.3-1.4x.
- Tucker on LLMs, 4x A100, nvidia-smi: power stays at the 300 W cap, so energy follows time. Each 1% of parameters removed saves about 0.5% time and 0.5% energy; 9% smaller gave 4% latency and 5% energy, with a 4-11 point accuracy loss [M] — [arXiv 2405.06626](https://arxiv.org/abs/2405.06626)
- TensorSLM's "halves inference energy" on a Raspberry Pi is **estimated** from per-operation energies, not metered, although its conclusion says "systematic measurements" [E] — [arXiv 2506.13514, Table 1, sec. 5.3](https://arxiv.org/abs/2506.13514)
- TT-Edge: 1.7x faster and 40.2% less energy concern *performing* the TT decomposition, not running a TT model [M on FPGA for time, S for power] — [arXiv 2511.13738](https://arxiv.org/abs/2511.13738)

### Inferences
- A credible energy study should report joules per token at equal output length, against a 4-bit dense baseline, at several concurrencies. None of the sources above does this.

### Gaps
- No metered energy comparison of an MPO model against a quantized dense model was found.

## 7. What this means for the go / no-go decision

### Takeaway
As an inference *speed* project, balanced MPO weights look unpromising: at equal parameters SVD needs 64x (d = 2) to 512x (d = 4 sweep) fewer FLOPs at 4096 x 4096, and 4-bit dense matches the byte savings with one mature kernel. The systems openings are narrower: fused small-g kernels, batch-amortised decompression for MoE, and factorized KV caches.

### Cited Findings
- All supporting numbers are in sections 1-6; nothing new is introduced here. Cost model — [C](tt_cost_model.py)

### Inferences
Cheap tests to run before committing, in this order:
1. **Accuracy versus g at fixed parameters** (d = 2, g = 1, 2, 4, 8, 16, 64) on one real model. If g <= 8 does not beat SVD clearly, there is no systems case for direct contraction.
2. **One GPU microbenchmark:** fused d = 2 TT layer versus dense BF16, dense 4-bit and SVD at 4096 x 14336, B = 1 to 2048. The model predicts a crossover near B = balance x c / g.
3. **Rebuild path:** tile-wise decompression into L2 followed by GEMM, compared with SLBF's 0.88x throughput at 30% smaller weights.

### Gaps
- Test 1 depends on accuracy evidence covered by other researchers.

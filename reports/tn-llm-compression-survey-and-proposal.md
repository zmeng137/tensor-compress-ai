# Tensor networks for LLM compression: feasibility survey and research proposal

28 December 2026

## 1. Verdict

**Replacing LLM weight matrices with matrix product operators (MPOs) is not a practical way to compress them today, because quantization is far ahead.** In my own test on the attention matrices of Qwen3-8B, a well-fitted MPO at 75% of the storage raises perplexity from 9.72 to 10.43. Plain 4-bit rounding reaches 9.97 at 27% of the storage. At the compression ratios LLMs tolerate, a balanced MPO also needs more arithmetic than the dense matrix.

**Against SVD, the fair comparison is more open than the literature suggests.** Most published tests favour SVD. In my pilot, an MPO fitted with the full activation metric gave a *better model* than the matching SVD at 75% storage, on two model sizes and two text domains, even though its local error was higher. At 50% storage the results were mixed. The closest published result is AMPO, which found the MPO ahead on the smaller model only. This needs replication.

**Multiverse's products are real, but the ones I could inspect are not stored as tensor networks.** All four openly readable LLM families are standard architectures with fewer experts, neurons, layers or hidden dimensions, and the company describes its latest LLM the same way.

**There is a research project here, but the target is quantization, not SVD.** The two best leads are tensor legs that mean something physically (attention heads, Q/K/V, the expert index of a mixture-of-experts model), and the way MPO truncation spreads its error. Tensor networks and quantization have been combined before (section 4.1), but I found no test on LLM weights against a good quantizer at equal bytes. That is the question I propose to answer.

| Question | Answer | Confidence |
|---|---|---|
| Is single-matrix MPO/TT compression practical for LLMs today? | No, quantization is far ahead | High |
| Is an MPO worse than an SVD at equal storage? | Usually in papers; not in my activation-weighted pilot at 75% storage | Low, needs replication |
| Do Multiverse's open models demonstrate tensor-network compression? | No, the files show pruning, followed by retraining | High for the four families I read; unknown for the API-only and gated ones |
| Can tensor methods help on natural tensor modes, such as experts and heads? | Yes against matrix methods; for weights, untested against quantization at equal bytes | Medium |
| Is it worth starting a project? | Yes, as a staged study with stop rules (section 8), not as a compression product | Medium-high |

**Terms used throughout.**
- *Bits per original parameter*: 16 × (bytes kept ÷ bytes of the BF16 model). Removing 20% of the parameters gives 12.8 bits; 4-bit quantization gives about 4.
- *PPL*: perplexity on WikiText-2, lower is better. It is comparable only within one paper's setup, so I compare changes, not absolute values.
- *ρ*: fraction of storage kept in the compressed part.
- *Healing*: retraining after compression.

## 2. What Multiverse showed, and what it ships

### 2.1 The 2024 paper

The [CompactifAI paper](https://arxiv.org/abs/2401.14109) converts attention and MLP matrices of LLaMA-2 7B into MPOs by sequential SVD, then heals for less than one epoch on chat data. Its own tables contain the key comparison:

| Model | Size | Parameters | MMLU | HellaSwag | BoolQ | TriviaQA | GSM8K |
|---|---|---|---|---|---|---|---|
| Original, float32 | 27.1 GB | 7B | 46.41 | 80.55 | 79.76 | 19.03 | 23.05 |
| Plain 4-bit, no retraining | **3.4 GB** | 7B | 45.53 | 79.25 | 78.19 | 19.00 | 22.44 |
| "88%" MPO, healed | 4.1 GB | 2.1B | 45.32 | 77.87 | 77.90 | 18.33 | 22.58 |
| "93%" MPO + mixed precision, healed | 2.1 GB | 2.1B | 44.16 | 76.54 | 76.77 | 18.10 | 17.74 |

- **Plain 4-bit is smaller than the "88%" model and better on four of the five tasks**, with no retraining.
- **About half of the "93%" is precision, not tensor networks.** The 12.9× reduction is measured from float32. Parameter count contributes about 3.3× and lower precision about 3.9×.
- **"2-3% accuracy drop" does not describe every task.** GSM8K falls by 5.3 points, which is 23% of its value.
- **Missing:** an SVD, pruning or distillation baseline at equal size, the bond dimensions, accuracy before healing, and absolute latency. No weights or code were released, and I found no replication.

A [2026 paper from the same group](https://arxiv.org/abs/2605.19842) uses real MPOs on GPT-2 XL. At 30% compression PPL rises from 20.4 to 40-46. Their [position paper](https://arxiv.org/abs/2505.20132) concedes that post-hoc tensorization "may fail" because trained weights lack low-rank structure by design.

### 2.2 The released models

I compared the configuration files and tensor names of the openly readable models with those of their base models. None of these checkpoints contains a factor tensor. Every tensor name pattern in the three MoE families also exists in the base model.

| Release | Base model | What changed |
|---|---|---|
| [HyperNova-60B](https://huggingface.co/MultiverseComputingCAI/HyperNova-60B/raw/main/config.json) (3 versions) | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json) | layers 36→32, experts 128→80, MLP width 2880→2560 |
| [Pulsar-16B](https://huggingface.co/MultiverseComputingCAI/Pulsar-16B-BF16/raw/main/config.json) | Nemotron-3-Nano-30B | layers 52→50, experts 128→88, expert width 1856→1408 |
| [Comet-60B](https://huggingface.co/MultiverseComputingCAI/Comet_60B_A12B_BF16/raw/main/config.json) | Nemotron-3.5-Super-VL-120B | experts 512→256, expert width 2688→2432 |
| [LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb/raw/main/config.json) | Qwen3-0.6B | hidden size 1024→544, MLP width 3072→2560 |

These changes account for the roughly 50% size reductions (61% for LittleLamb) on their own. In sampled layers of the MoE models, the surviving neurons match distinct neurons of the base model with a median cosine of about 0.99, which is what pruning produces.

Multiverse's [Comet article](https://multiversecomputing.com/publications/comet-60b-the-new-open-source-model-from-multiverse-computing) describes four stages: "tensor-network profiling, compression, healing and reinforcement learning". It adds that "the profiler is only an analysis tool" and the delivered model "is a standard transformer". So tensor networks may guide *what to prune*. I found no published ablation showing that this beats ordinary importance scores.

**Two groups remain unknown:**
- The API-only models, such as Llama Slim, DeepSeek R1 Slim and Quasar.
- [Ash-DROID](https://huggingface.co/MultiverseComputingCAI/Ash-DROID) and [Ash-LIBERO](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO), robotics models released on 4 December 2026. They need a Hugging Face login. Unlike the LLMs, they ship their own model code (`ash_model.py`) and contain integer tensors, so a non-standard weight format is possible. **This is the first thing to check with your own account**, because it is the most likely place to find a real factorized Multiverse checkpoint.

### 2.3 Independent measurements

- **[NVIDIA's Puzzle report](https://arxiv.org/abs/2602.11937)** scored the first HyperNova-60B at 51.86 on its benchmark suite, against 59.20 for gpt-oss-120b. NVIDIA is a competitor, and the model has been updated since.
- **[Sopra Steria](https://arxiv.org/abs/2507.08836)** measured 39% less energy for a compressed Llama 3.1 8B with answers capped at 1,000 tokens, or 25.6% less per generated token. Time per token did not improve, and there was no quantized baseline.
- **Commercially** the company has done well: a [€189M Series B](https://techcrunch.com/2025/06/12/multiverse-computing-raises-215m-for-tech-that-could-radically-slim-ai-costs) in June 2025 and a [Series C targeting up to €500M](https://multiversecomputing.com/resources/multiverse-computing-announces-series-c-fundraising-targeting-up-to-usd570m-eur500m-to-power) announced in July 2026. That is evidence of demand for smaller models, not of the tensor-network mechanism.

## 3. What the literature says

### 3.1 The most informative papers

| Paper | Method | Control at the same budget | Result |
|---|---|---|---|
| [AWT](https://arxiv.org/abs/2610.10085), Oct 2026 | TT and tree networks with diagonal activation scaling; Llama-3.1-8B, one matrix at a time | SVD | **SVD wins.** PPL at 2/4/6×: 8.76/8.85/8.93 against 8.71/8.81/8.87 |
| [AMPO](https://arxiv.org/abs/2612.30995), Dec 2026 | Activation-scaled MPO; Qwen3-8B, 20% of parameters removed | Activation-aware SVD, but with a different choice of layers | **SVD wins.** PPL 8.11 → 37.10 against 15.16. On Qwen3-1.7B the MPO wins, 47.6 against 65.9 |
| [Zagitov et al.](https://arxiv.org/abs/2606.03465), EMNLP 2026 | Tucker and TT; GPT-J, LLaMA-2, two MoEs | SVD, and 4-bit rounding | **Matrix methods win, and rounding beats everything.** TT was tested only at very high local compression |
| [Tensor-methods survey](https://arxiv.org/abs/2608.30505), Aug 2026 | GPT-2 small trained from scratch in factorized form, 3 seeds | Low rank | **TT is worst.** Loss: dense 3.345, Kronecker 3.559, low rank 3.621, MPO 3.769, TT 3.874 |
| [FTC](https://arxiv.org/abs/2610.00717), Sep 2026 | Sparse Tucker over Q/K/V and heads with an activation metric; attention only | SVD with the same metric and calibration | **Tensor wins.** Llama-3-8B at ρ=0.2: 10.44 against 19.46 (dense 6.14) |
| [SLBF](https://arxiv.org/abs/2610.09342), Oct 2026 | Block-term sharing across experts, data-free | MoBE (shared matrix bases) and REAP (expert pruning) | **Tensor wins.** Qwen3-30B-A3B with 24% removed, nine-task average: 84.3 against 82.8 and 72.5 (dense 84.9) |

[TD-MoE](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf) (ICLR 2026) also reports gains from Tucker over the expert stack, but it did much worse in later re-runs by other groups, and its published code has calibration problems (section 9).

### 3.2 The pattern

**In published tests, artificial legs usually fail and natural legs sometimes work.** Reshaping 4096 into 8×8×8×8 invents legs with no meaning, because neuron order is arbitrary. The two clear published wins use legs the architecture already has. My pilot complicates this picture (section 7).

**A natural leg is not automatically compressible.** Zagitov et al. found that truncating the *expert* leg always hurts. Pretraining pushes experts to specialise, so they behave like nearly orthogonal vectors. What can be shared is the feature space around them.

**The wins have limits:**
- FTC touches only attention, which is 16.7% of Llama-3-8B. Even at ρ=0.2 the whole model shrinks by 13.4%.
- FTC's reasoning scores fall early. GSM8K on Qwen3-8B drops from 0.855 to 0.10 at ρ=0.4, where PPL still looks acceptable.
- SLBF does not test its method together with quantization.

## 4. The bar to beat: quantization at equal bytes

![Published Qwen3-8B results on one storage axis](figures/frontier_qwen3_8b.png)

*Each point is relative to its own paper's uncompressed baseline, so read the gaps, not small differences. Unlabelled points continue the nearest labelled series: ROCKET at 20-50% removed, FTC at ρ = 0.8-0.2. Sources: [TileWeaver](https://arxiv.org/abs/2612.10995) (GPTQ, AQLM, SVD-LLM), [LC-QAT](https://arxiv.org/abs/2606.10531) (QTIP), [ROCKET](https://arxiv.org/abs/2602.11008), [AMPO](https://arxiv.org/abs/2612.30995) (ASVD, AMPO), [FTC](https://arxiv.org/abs/2610.00717).*

Low-rank and tensor papers report results at 8-15 bits per original parameter. Off-the-shelf 4-bit quantization already does better there with a quarter of the bytes. **Tensor results become interesting only below 4 bits.**

| Model | Uncompressed PPL | 4 bits | 3 bits | 2 bits | Source |
|---|---|---|---|---|---|
| Llama-2-7B | 5.12 | 5.17 | 5.28 | 5.86 | [QTIP](https://arxiv.org/abs/2406.11235) |
| Llama-3-8B | 5.54 | 5.67 | 6.01 | 7.33 | [QTIP](https://arxiv.org/abs/2406.11235) |
| Qwen3-8B | 9.72 | 10.09 (GPTQ) | 11.47 (GPTQ) | 10.39 (QTIP) | [TileWeaver](https://arxiv.org/abs/2612.10995), [LC-QAT](https://arxiv.org/abs/2606.10531) |

Four more facts raise the bar:

- **Stacking does not rescue low rank.** For a fixed byte budget, cutting bits beats cutting rank. On LLaMA-7B at 6.4 bits, rank truncation alone gives PPL 45.17, while a 20% rank cut plus 8-bit factors gives 6.73 ([ZS-SVD](https://arxiv.org/abs/2602.02848)).
- **Newer models are harder to compress.** Going from Llama-2-7B to Llama-3-8B, the damage from 2-bit QTIP grows from +14% to +32%. Results on GPT-2, OPT or LLaMA-2 will flatter any method.
- **Models now ship at about 4 bits.** [gpt-oss](https://arxiv.org/abs/2508.10925) stores its expert weights at 4.25 bits. NVIDIA published a [2-bit expert recipe for DeepSeek-V4-Flash](https://nvidia.github.io/Model-Optimizer/announcements/20261215-deepseek-v4-flash-iq2-qad.html) on 15 December (166.88 → 91.13 GB, 91.47% mean accuracy recovery).
- **A larger model at 4 bits beats a smaller one at 16.** Qwen3-14B at 4 bits (9.98 GB, PPL 8.85) beats Qwen3-8B in BF16 (PPL 9.72, about 16 GB) ([TileWeaver](https://arxiv.org/abs/2612.10995)).

### 4.1 Combining tensor networks with quantization

This has been tried several times. What I did not find is a fair test on LLM weights: tensor factors at 4 bits or below, against a good quantizer using the same total bytes.

| Work | Combination | Result | What is missing |
|---|---|---|---|
| [CompactifAI](https://arxiv.org/abs/2401.14109), 2024 | MPO layers in float16, all other layers in int4; LLaMA-2 7B, healed | 2.1 GB, average loss of 2-3 points | The MPO factors are not quantized; no quantizer at 2.1 GB |
| [TT on FPGA](https://arxiv.org/abs/2501.19135), 2025 | Rank-16 TT cores with INT4 weights in 19 blocks of LLaMA-2 7B, INT4 elsewhere | C4 PPL rises by 2.62 at 1.60× on top of INT4 | No 2-3 bit baseline |
| [TD-MoE](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf), ICLR 2026 | Tucker across experts, then 8-bit NF4 | Almost no extra loss (average PPL 9.81 → 9.70) | Stops at 8 bits; no equal-bytes baseline |
| [Tensor-compressed BERT](https://arxiv.org/abs/2306.01076), 2023 | TT cores trained at INT4 | MNLI 79.7 at 12.1 MB, against 84.2 for BinaryBERT at 16.5 MB | BERT-base, not an LLM |
| [JoLT](https://arxiv.org/abs/2607.12550), 2026 | Partial Tucker plus a quantized residual, with a joint byte budget, for the **KV cache** | Near-lossless at 2-3×; at about 4× dedicated quantizers win (+0.28% PPL against +5.65%) | Not weights |

- **The TT-on-FPGA result looks unfavourable.** By my estimate it uses about 2.5 bits per original parameter. QTIP at 2 bits raises C4 PPL by 1.10 on the same model ([QTIP](https://arxiv.org/abs/2406.11235)), but the two test setups differ.
- **JoLT is the best template.** It chooses ranks and bit widths together under one byte budget, and stores the truncation error as a low-bit residual instead of discarding it. I found nobody doing this for weights with a tensor format.
- **The matrix version exists.** [CALDERA](https://arxiv.org/abs/2405.18886) adds a low-rank correction to 2-bit weights. On Llama-2-7B without fine-tuning it cuts PPL from 8.23 to 6.19 at 2.4 bits, but QTIP alone reaches 5.86 at 2 bits.

## 5. Why MPOs struggle on LLM weights

### 5.1 By local error, the SVD cut is usually the better one

Take an M×N matrix and write it as a two-core MPO with modes m = (g, M/g) and n = (N/g, g). With bond dimension r it stores r(M+N) numbers **for every g**, the same as a rank-r SVD. Setting g = 1 *is* the SVD. Larger g gives a sum of r Kronecker products, and g ≈ 64 is the balanced MPO.

So at fixed parameters "MPO or SVD" has nothing to do with parameter efficiency. It asks which bipartition of the same four-leg tensor has less entanglement. For a random matrix, all cuts are equivalent.

I measured this on Qwen3-1.7B (12 matrices from layers 5, 14 and 23). I scored each cut in the full activation metric ‖(W−Ŵ)C^½‖², where C is the input covariance. The MPO was optimised with the full non-diagonal C, which the AWT authors say existing TT methods do not do. Scores are on held-out text.

![Granularity sweep](figures/gsweep.png)

| Matrix type | Held-out error of the g=64 MPO ÷ SVD, ρ=0.5 | Same, ρ=0.25 |
|---|---|---|
| Attention q_proj | 1.64 | 1.49 |
| MLP up_proj | 1.26 | 1.22 |
| Attention o_proj | 1.16 | 1.10 |
| **MLP down_proj** | **0.86** | **0.88** |

- **SVD has the lower local error on 9 of 12 matrices at ρ=0.5**, and the penalty grows with g before levelling off.
- **The MPO wins on all three `down_proj` matrices.** These hold about a quarter of the model's layer weights. The same split appears on Qwen3-8B in the two layers I tested: SVD wins on q, o and up_proj, and the MPO wins on `down_proj` (0.87 and 0.84).
- **In plain Frobenius norm the balanced MPO cut is almost random.** For the MLP matrices the residual at ρ=0.5 is 0.385, against 0.386 for a Gaussian matrix of the same shape. An independent [test on two 7-8B matrices](https://arxiv.org/abs/2609.34292) also found the MPO spectrum flatter than the SVD spectrum.

The optimiser matters. These runs used 100 iterations, and going to 500 lowered MPO errors by up to 9% more. In the two matrices I re-ran (layer 5 q_proj and down_proj) that narrowed or widened the gap slightly but did not change the winner.

### 5.2 Weights have no locality, but they do have gauge freedom

An area law needs a notion of distance, and neuron indices have none. Three transformations leave the network's function unchanged:
- permuting MLP neurons;
- rotating the whole residual stream by one shared orthogonal matrix ([SliceGPT](https://arxiv.org/abs/2401.15024) uses this);
- changing basis inside each attention head, partly restricted by rotary embeddings.

A [small study on a 135M model](https://github.com/FanXuTheRealOne/llm-entanglement-compression) found that simple choices of these gauges change MPO error by only about 0.01. I found no attempt to *optimise* the gauge, which would play the role of a disentangler. That is an open and natural question for a tensor-network group.

### 5.3 The right metric is an environment, and MPOs cannot absorb it freely

Bare-weight truncation is the analogue of a simple update. The better truncation weights the error by the activation covariance C. An SVD absorbs C^(-½) into its right factor at no storage cost. An MPO cannot, because the input leg is split across the cut, unless C is approximated by a Kronecker product. This puts MPOs at a structural disadvantage under exactly the metric that matters.

### 5.4 Local error does not predict which format gives the better model

This is the main lesson of the pilot, and it limits what section 5.1 can prove:

- **MPO against SVD.** On Qwen3-1.7B at 75% storage the MPO has the higher mean weighted error (0.036 against 0.032) and still gives the better model (PPL 36.0 against 42.4).
- **Choosing by local error backfires.** Taking whichever format has the lower error for each matrix gives the lowest mean error of all (0.030) and the worst model of the three (43.7).
- **Quantization.** My simple GPTQ has 2.7 times lower weighted error than plain rounding at 4 bits and a worse PPL (20.3 against 18.1).

A possible reason, which I have not tested: SVD deletes whole input and output directions, so its errors are coherent and add up through the layers. MPO truncation spreads its error over almost all directions, more like quantization noise. If that holds, the right truncation objective is a downstream one, and this is a question about error structure rather than entanglement alone.

## 6. Speed: fewer parameters, more arithmetic

For the two-core family above, applying the cores directly costs **g/c times the dense arithmetic**, where c is the compression factor. For a 4096×4096 matrix at 4× compression:

| | SVD | MPO, 2 cores | MPO, 3 cores | MPO, 4 cores |
|---|---|---|---|---|
| Arithmetic relative to dense | 0.25× | 16× | 64× | 128× (32× with the best order) |

A balanced two-core MPO matches dense arithmetic only at about 64× compression. The formulas were checked against counted operations ([script](../research_notes/tt_cost_model.py)).

- **Single-stream decoding** is limited by memory bandwidth, so an MPO can help there in principle. But 4-bit dense weights save the same bytes with one mature kernel.
- **Prompt processing and large batches** are limited by arithmetic. The best MPO strategy is to rebuild the dense matrix first, which can never beat dense.
- **Measured GPU gains are about 1.25×**, reported by method authors without kernel detail. For the closest relatives, Monarch and BLAST layers, stock kernels were [1.14-4.31× slower than dense](https://arxiv.org/abs/2512.20861) on multi-token input until custom fused kernels fixed it.
- **Even SVD models often decode slower.** With 40% of parameters removed, an SVD-LLM model in vLLM ran at [0.68× the dense end-to-end speed](https://arxiv.org/abs/2608.26389) on decode-heavy work.
- **No engine supports this natively.** I found no SVD or TT weight format in vLLM, SGLang, llama.cpp or TensorRT-LLM.

The exception is **capacity-bound MoE serving**, where most experts sit idle and memory is the constraint. SLBF rebuilds experts on the fly in vLLM: weights shrink 30%, maximum concurrency rises 53%, and throughput falls to 0.88×. Closing that 12% loss is a well-defined GPU-kernel problem.

## 7. Pilot results from this machine

I ran these to test claims the literature left open. Code and raw results are in [`pilot/`](../pilot/).

**Setup check.** My BF16 perplexity for Qwen3-1.7B is 16.72, equal to the value [published in LC-QAT](https://arxiv.org/abs/2606.10531).

**Whole-model perplexity without healing.** All decoder matrices are compressed except the layer-2 MLP, which collapses the model by itself when truncated (AMPO reports the same).

| Qwen3-1.7B | Storage | WikiText-2 PPL | C4 PPL |
|---|---|---|---|
| Uncompressed | 100% | 16.7 | 22.3 |
| **Plain 4-bit rounding** | **27%** | **18.1** | not run |
| Plain 3-bit rounding | 20% | 39.5 | not run |
| Weighted SVD | 90% | 29.8 | not run |
| Weighted SVD | 75% | 42.4 | 170 |
| Weighted MPO | 75% | 36.0 | 133 |
| Weighted MPO in attention, weighted SVD in MLP | 75% | 34.4 | 115 |
| Weighted SVD | 50% | 232 | 1,004 |
| Weighted MPO | 50% | 1,933 | 31,189 |
| SVD or MPO without activation weighting | 75% | above 2 million | not run |

**Attention only, MLPs left dense.** This is the cleaner test, because the models stay usable. Storage refers to the attention matrices.

| Attention format | Storage | 8B WikiText-2 | 8B C4 | 1.7B WikiText-2 | 1.7B C4 |
|---|---|---|---|---|---|
| Uncompressed | 100% | 9.72 | 15.15 | 16.70 | 22.30 |
| **Plain 4-bit rounding** | **27%** | **9.97** | **15.53** | **16.13** | **22.35** |
| Plain 3-bit rounding | 20% | 11.07 | 16.89 | 21.70 | 30.48 |
| Weighted SVD | 75% | 11.03 | 17.90 | 27.17 | 58.41 |
| Weighted MPO | 75% | 10.43 | 17.57 | 20.39 | 37.19 |
| Weighted SVD | 50% | 16.27 | 37.17 | 94.52 | 243.7 |
| Weighted MPO | 50% | 16.79 | 31.16 | 41.46 | 122.2 |

- **4-bit rounding wins by a wide margin.** It beats every low-rank and MPO model here, with about a third of the bytes of the 75% models.
- **At 75% the MPO beats the SVD in all four attention-only columns.** On Qwen3-8B the PPL ratio is 0.946 on WikiText-2 (lower on 140 of 145 text segments) and 0.981 on C4 (108 of 135).
- **At 50% it depends.** In attention the MPO wins clearly at 1.7B and is mixed at 8B. In the whole model it loses badly, mostly through the MLP and v_proj.
- **This partly agrees with AMPO**, which also found MPO ahead at 1.7B but SVD ahead at 8B, with different layer choices.

**Do experts or layers share a subspace?** Not in a way that saves storage. I compared separate SVDs with one shared input basis at equal total size, in Frobenius norm:

| Fraction of parameters kept | 0.1 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|
| OLMoE, 64 experts: separate SVDs, energy captured | 0.244 | 0.450 | 0.682 | 0.830 |
| OLMoE, 64 experts: one shared basis | 0.197 | 0.383 | 0.632 | 0.834 |
| Qwen3-8B, 12 layers: separate SVDs | 0.258 | 0.474 | 0.709 | 0.855 |
| Qwen3-8B, 12 layers: one shared basis | 0.202 | 0.401 | 0.649 | 0.834 |

The expert leg itself is flat. Its leading component holds 1.8% of the energy, against 1.6% if all 64 experts were exactly orthogonal. This agrees with the published finding that the expert leg should not be truncated. It also means a successful MoE method needs a better metric or a richer format than one shared subspace.

**Limits.** One model family, no healing, and the same compression ratio for every matrix, whereas good SVD methods choose ranks per layer. All calibration text is from WikiText-2, so the C4 columns are the fairer test. My GPTQ is a minimal version that underperforms published ones, so take the quantization bar from section 4.

## 8. Research proposal

### 8.1 Question

> Where does tensor structure exist in a trained LLM, and does exploiting it beat quantization at equal bytes?

Both answers are publishable. The field currently has many positive claims with weak baselines and a few narrow negative ones.

### 8.2 Hypotheses

- **H1.** At equal bytes, a well-fitted MPO gives a better model than an SVD in attention, because its error is spread rather than concentrated. Stored at 4 bits, it can then reach the quantization frontier near 3 bits.
- **H2.** For MoE models, a block-term format across experts, fitted in the activation metric and stored at 4 bits, beats direct 2-3 bit quantization at equal bytes.
- **H3.** Rebuilding experts from shared factors on the GPU can cost less than 5% of throughput with a purpose-built kernel.

H2 is the main bet. H1 is cheap, and the pilot gives a reason to test it properly. H3 matters only if H2 holds.

### 8.3 Stages and stop rules

**Stage 0: a harness that cannot flatter us**
- One accounting rule: every stored byte counts, including indices, scales and permutations.
- Baselines: GPTQ and AWQ at 4 and 3 bits, QTIP or AQLM at 2 bits, MoDeGPT and AA-SVD for low rank, REAP and SLBF for MoE, and the next smaller model at 4 bits.
- Metrics: PPL on WikiText-2 *and* C4, MMLU, GSM8K, one code benchmark. Calibrate on neither PPL test set.
- *Done when* published numbers for one quantizer and one SVD method are reproduced within 5%. My GPTQ discrepancy has to be fixed here first.

**Stage 1: when and why does an MPO beat an SVD? (tests H1)**
- *First, a decisive test:* quantize the MPO and SVD factors to 4 bits at 75% storage, about 3.1 bits per original parameter, and compare with 3-bit quantizers.
- Then try the JoLT recipe on weights: an MPO plus a low-bit residual, with ranks and bits chosen together. Use CALDERA as the matrix control.
- Replicate the attention result on Llama-3.1-8B and one MoE, with per-layer rank allocation for both formats and calibration on neither test domain.
- Test the explanation: compare SVD, MPO and random errors of equal weighted norm, and measure how each propagates to the output.
- Optimise the free gauges: neuron permutations, and one shared residual rotation trained as a disentangler.
- Measure the natural legs in the same framework: heads × Q/K/V, experts, layers. Include the control missing from FTC, a joint matrix SVD of the stacked Q, K and V.
- *Stop single-matrix MPO work* if the advantage over SVD disappears on a second model family, or if 4-bit MPO factors do not match the best 3-bit quantizer. The "why" is still a short paper.

**Stage 2: activation-weighted block-term compression of experts (tests H2)**
- First, a cheap decisive test that needs no new method: re-implement SLBF, quantize its factors to 4 bits, and compare with a direct quantizer at the same total size. Removing 36% of the parameters of a 4.25-bit model gives about 2.7 bits.
- Then add what a tensor-network group brings: alternating least squares with the full environment, truncation error controlled across all experts in a layer, and rank allocation by discarded weight.
- Models: OLMoE-1B-7B for development, then gpt-oss-20b and Qwen3-30B-A3B.
- *Stop* if at 3 bits or below the method does not beat the best quantizer on at least two of C4 PPL, MMLU, GSM8K and code.

**Stage 3: reconstruction kernels (tests H3)**
- Fused tile-by-tile rebuild into L2 cache followed by the matrix product, with batches grouped by expert.
- *Target:* at least 0.95× the throughput of 4-bit dense in vLLM, against SLBF's 0.88× relative to its own dense baseline.

**Separate, higher-risk track: tensor networks along the token axis.** State-space models are finite-bond operators in time, and one study finds that attention matrices follow [an area law with logarithmic corrections](https://arxiv.org/abs/2601.06788). That suggests tree or MERA-like sequence layers. The locality argument that fails for neuron indices holds here. This is an architecture project rather than a compression project, so I would start it only as a second line.

### 8.4 Why this could work for you

- **Known gap.** The AWT authors state that the full-metric objective would need a solver for a non-isotropic least-squares metric, and chose a diagonal one instead. That solver is a standard environment-weighted update in your field.
- **Known opening in systems.** I found no public GPU kernel for applying an MPO to a dense batch at LLM shapes.
- **Hardware is adequate for Stages 0-2.** Two 24 GB RTX 4090s and 503 GB of RAM can factorize layer by layer. Qwen3-30B-A3B does not fit on the GPUs in BF16, so it needs 4-bit evaluation or offloading.
- **Disk needs attention.** The volume is 98% full with about 92 GB free, and one 30B BF16 checkpoint takes about 61 GB.

### 8.5 Risks

| Risk | Response |
|---|---|
| H2 fails because quantization already captures the redundancy | The equal-bytes test comes first in Stage 2; report it as a controlled negative result |
| Being overtaken: AMPO, SLBF, AWT and FTC all appeared in the last four months | Do Stage 1 quickly, and lead with the equal-bytes comparison that none of them makes |
| Local metric improves but the model does not (already seen in the pilot) | End-to-end metrics decide every stop rule |
| The pilot's MPO advantage is an artefact of uniform ranks or one model family | Per-layer allocation and a second family come first in Stage 1 |
| Results only on old or small models | Qwen3, Llama-3.1 and a 2025 or later MoE are required from Stage 1 |

### 8.6 What I would not do

- **TT-SVD or MPO without activation weighting.** It destroyed the model at 75% storage in my pilot, and the published evidence is negative too.
- **Tensorized token embeddings of pretrained models.** A [pre-registered test](https://arxiv.org/abs/2609.34292) found that they inflate storage at 1% PPL loss.
- **Tensor adapters for fine-tuning.** They train fewer parameters than LoRA but save almost no memory, and well-tuned LoRA matches or beats them.
- **Quantum-circuit layers.** Current ones are two or three qubits and lose to classical adapters.

## 9. Code: what to reuse and what to write

There is no official CompactifAI compression code. No public repository combines a correct MPO layer, activation-aware truncation, an equal-budget SVD baseline and a modern MoE.

| Need | Use |
|---|---|
| SVD-family baselines at matched budgets | [LowRankArena](https://github.com/Zishan-Shao/lowrankarena) (MIT, with checkpoints) |
| Quantization | [llm-compressor](https://github.com/vllm-project/llm-compressor), [GPTQModel](https://github.com/ModelCloud/GPTQModel) |
| Expert pruning | [REAP](https://github.com/CerebrasResearch/reap) |
| Evaluation | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |
| TT algorithms, as a cross-check | [torchTT](https://github.com/ion-g-ion/torchTT), [quimb](https://github.com/jcmgray/quimb) |
| Serving | vLLM with a Hugging Face custom model first; a custom quantization class later |
| **Write yourself** | Tensor layers, weighted fitting, byte accounting, expert adapters: about 3,000-4,500 lines, plus 1,000-2,500 for a kernel (estimates) |

**Problems found by reading other code (not confirmed by running it):**
- TT-LLM and TensorLLM reshape Q/K/V along the hidden dimension instead of the heads. It fails silently because the two sizes are equal.
- The official TD-MoE code calibrates only the selected layers, so the first one sees raw embeddings, and its "gradient" covariance uses random noise.
- Tools that replace only `nn.Linear` skip all experts in current Transformers versions, where experts are stored as fused 3-D tensors.

## 10. What would change this verdict

- An MPO or Tucker model at 3 bits or below that beats QTIP-class quantization on a 2025 or later model. The first test in Stage 1 could show this quickly.
- A factorized format inside the gated Ash checkpoints, with competitive accuracy.
- Evidence that Multiverse's tensor-network profiler picks better experts to prune than REAP at equal size.

## 11. How far to trust this survey

- **Checked by me against the source:** the CompactifAI tables, the configurations and file sizes of the four open LLM families, and the quoted results from FTC, SLBF, AWT, AMPO, QTIP, TileWeaver, ROCKET, LC-QAT, ZS-SVD, LowRankArena, JoLT, the TT-on-FPGA paper, the tensor-methods survey, the NVIDIA reports and Sopra Steria's per-token energy.
- **From the research notes, not re-checked:** the remaining numbers, including the neuron-matching cosines, the funding figures and the repository findings. The [notes](../research_notes/) give sources and mark anything read only as an abstract.
- **Not covered:** peer reviews on OpenReview, Reddit, and some December 2026 papers. arXiv limited automated searches, so recent work may be missing.
- **My pilot is preliminary.** The dense perplexities match published values (16.72 and 9.72), but nobody has reviewed the code, and the MPO-over-SVD result comes from one model family.
- **Mostly preprints.** Many 2026 results are self-reported and have not been replicated.

## 12. Reading order

1. [CompactifAI](https://arxiv.org/abs/2401.14109): the original claim. Read Tables I and II side by side.
2. [Zagitov et al.](https://arxiv.org/abs/2606.03465): the main negative result.
3. [AWT](https://arxiv.org/abs/2610.10085): the closest to tensor-network practice, with an honest SVD comparison.
4. [FTC](https://arxiv.org/abs/2610.00717): the best-controlled tensor win.
5. [SLBF](https://arxiv.org/abs/2610.09342): the MoE method to build on.
6. [LowRankArena](https://arxiv.org/abs/2608.26389): why low-rank baselines and speed claims need care.
7. [QTIP](https://arxiv.org/abs/2406.11235): the quantization bar.
8. [Tensor methods for language models](https://arxiv.org/abs/2608.30505): the broad survey, including training from scratch.

Detailed notes by topic: [Multiverse](../research_notes/multiverse_compactifai.md), [tensor compression papers](../research_notes/tn_weight_compression_literature.md), [baselines](../research_notes/baselines_frontier.md), [systems](../research_notes/systems_practicality.md), [theory and other uses](../research_notes/theory_and_niches.md), [code](../research_notes/code_landscape.md).

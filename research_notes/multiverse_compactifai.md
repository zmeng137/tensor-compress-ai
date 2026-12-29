# Multiverse Computing CompactifAI: claims versus evidence (as of 2026-12-27)

## Q1. What exactly does the CompactifAI paper (arXiv 2401.14109) do, and how much of the compression is tensor network versus quantization?

### Takeaway
The paper replaces LLaMA-2 7B attention and MLP matrices with truncated MPOs, retrains briefly, and reports 7B to 2.1B parameters. The headline "93%" is measured against float32 and is about half (in log terms) precision reduction. There is no SVD, pruning or distillation baseline, and plain 4-bit beats the "88%" model on size and on 4 of 5 tasks.

### Cited Findings

**Publication status**
- arXiv v1 is 25 Jan 2024; v2 is 13 May 2024 with new LLaMA-2 7B benchmarks. [arXiv abstract](https://arxiv.org/abs/2401.14109)
- A peer-reviewed version appeared at ESANN 2025 (Bruges, 23-25 Apr 2025) with the same two results tables. [ESANN PDF](https://www.esann.org/sites/default/files/proceedings/2025/ES2025-8.pdf)

**Method** (all from [arXiv v2](https://arxiv.org/abs/2401.14109) unless stated)
- Weight matrices in self-attention and MLP layers are reshaped and decomposed by sequential SVDs into MPOs, keeping the largest χ singular values. The illustration is a 216×216 matrix as a 3-site MPO with 2×36χ + 36χ² parameters.
- A layer-sensitivity profile picks the layers. In SI Fig. 5 (MMLU versus maximum bond dimension; blocks 0, 5, 15, 31), later blocks compress "down to 10% of the original size" without significant loss. The authors advise not going below 50% in early layers, and advise excluding the last MLP matrix of every block.
- "Healing" is retraining after truncation. The authors compare the local, layer-by-layer truncation to the "simple update" and call retraining essential.
- Healing data: "generic chat datasets such as Ultrachat, Alpaca and OpenHermess", "less than a single epoch", on one AWS instance with 8 A10g GPUs.
- v1 used χ ≈ 100, reached 2B parameters and 3.7 GB (30% of the fp16 size), and evaluated only ROUGE on XSum and Gigaword. [arXiv v1](https://arxiv.org/abs/2401.14109v1)

**Table I, LLaMA-2 7B** ([arXiv v2](https://arxiv.org/abs/2401.14109))

| Model | Size | Parameters | Precision |
|---|---|---|---|
| Original | 27.1 GB | 7B | float32 |
| 8-bit (bitsandbytes) | 6.8 GB | 7B | int8 |
| 4-bit (bitsandbytes) | 3.4 GB | 7B | int4 |
| "88%" | 4.1 GB | 2.1B | float16 |
| "93%" | 2.1 GB | 2.1B | float16 on tensorized layers, int4 on the rest |

**Table II, accuracy (%)** after healing for the two tensorized models ([arXiv v2](https://arxiv.org/abs/2401.14109))

| Task | Original | 8-bit | 4-bit | "88%" | "93%" |
|---|---|---|---|---|---|
| MMLU | 46.41 | 46.03 | 45.53 | 45.32 | 44.16 |
| HellaSwag | 80.55 | 79.77 | 79.25 | 77.87 | 76.54 |
| BoolQ | 79.76 | 78.81 | 78.19 | 77.90 | 76.77 |
| TriviaQA | 19.03 | 19.01 | 19.00 | 18.33 | 18.10 |
| GSM8K | 23.05 | 22.71 | 22.44 | 22.58 | 17.74 |

**Speed** ([arXiv v2](https://arxiv.org/abs/2401.14109))
- Training is reported 2× faster than both the original and the quantized models on 8 A10g GPUs. The authors attribute this to moving fewer parameters between GPUs and CPUs.
- Inference is "more than 25%" faster, given only as normalized times. The bitsandbytes 4-bit model is 13% slower than the original.

**Claims in the text** ([arXiv v2](https://arxiv.org/abs/2401.14109))
- Accuracy "only deviates by 2%-3%", which the paper says goes "much beyond of what is achievable today by other compression techniques".
- Data are available "upon reasonable request".

### Inferences

**Splitting the "93%"** (my arithmetic from Table I)
- 4.1/27.1 is an 84.9% reduction, not 88%. 2.1/27.1 is 92.3%. Plain 4-bit is already 87.5%.
- The total factor is 27.1/2.1 = 12.9×. Parameter count contributes about 3.3× (7/2.1). Precision contributes about 3.9×: 2× from fp32 to fp16, and about 1.95× from int4 on the non-tensorized layers. In log terms that is roughly 47% tensor network and 53% precision.
- Against a native fp16 checkpoint (about 13.55 GB), the "88%" model is a 70% reduction and the "93%" model is 84.5%.
- Against plain 4-bit, the "93%" model is 1.62× smaller (2.1 versus 3.4 GB), and costs a further 1.37 MMLU, 2.71 HellaSwag, 1.42 BoolQ, 0.90 TriviaQA and 4.70 GSM8K points.

**Reading Table II**
- Plain 4-bit (3.4 GB, no retraining) is smaller than the "88%" model (4.1 GB, retrained) and better on every task except GSM8K.
- The "93%" model loses 4.01 points on HellaSwag and 5.31 on GSM8K (23% relative), so "2-3%" does not describe those two tasks.

**Implied compression of the tensorized layers**
- Solving 2x + 0.5(2.1 − x) = 2.1 GB gives about 0.7B parameters in tensorized layers and 1.4B untouched. That implies roughly 5.6B → 0.7B, or about 8×. It rests on rounded table values and exactly 2 and 0.5 bytes per parameter.

**Possible evaluation leakage (ambiguous)**
- The Fig. 3 caption refers to "the same amount of MMLU data used for healing the tensorized models", while the text says healing used generic chat data. MMLU is also the profiling metric and a reported benchmark. The caption may be a slip. The paper does not resolve it.

### Gaps
Not reported in either version, as far as I could find:
- Bond dimensions for the v2 models, number of MPO sites, index factorization, which layers were tensorized, and per-layer ranks.
- Healing tokens, hyperparameters and wall-clock time; accuracy before healing; seeds or error bars.
- Absolute inference latency, batch size, and how the MPO is contracted at inference.
- Any baseline at equal parameter count: truncated SVD, pruning, distillation, or a 4-bit model given the same fine-tuning.
- Code or weights. I found no independent replication.

## Q2. What else have Multiverse authors published on LLM compression?

### Takeaway
Most later LLM work is not tensor-network compression: it covers block removal, plain SVD with better rank selection, quantization-aware distillation and serving. The one follow-up I found with real MPOs on a language model compresses GPT-2 XL by only 30% and degrades it substantially.

### Cited Findings

**Fast Tensorization via Slice-wise Feature Distillation** (Hamreras, Singh, Orús; 19 May 2026) [arXiv 2605.19842](https://arxiv.org/abs/2605.19842)
- GPT-2 XL, two-site MPOs, MLP layers only, 30% overall compression; 25k OpenWebText sequences, 1 epoch, one H100.
- Table 6, dense versus the two tensorized variants (local / global): PIQA 70.51 vs 61.32 / 61.70; LAMBADA accuracy 51.21 vs 42.38 / 35.51; WikiText perplexity 20.38 vs 45.51 / 40.34; C4 perplexity 50.03 vs 121.12 / 100.70.
- The authors say the goal "is not to establish a state-of-the-art LLM compression benchmark".

**Position paper: tensorization is powerful but underexplored** (v2 14 Sep 2026) [arXiv 2505.20132](https://arxiv.org/abs/2505.20132)
- Concedes that "tensorization does not always yield acceleration in practice" and that tensor operations are "not yet efficiently supported on GPUs".
- Says tensorized networks "must approximate weights that lack a low-rank structure by design", so "post-hoc tensorization may fail".
- Cites power-law correlations in language as a reason tensor trains may not suit language data.

**FermiGrad-SVD** (Rausch, Jansen, Singh, Orús; v2 29 Oct 2026) [arXiv 2512.03062](https://arxiv.org/abs/2512.03062)
- Truncated SVD with global rank selection and a lossless gauge-fixing step. It uses matrix factorization, not MPOs.
- Table 1, Llama-3.1-8B-Instruct, no retraining: MMLU 67.8 → 60.9 at 0.9 density, 42.3 at 0.7, 28.4 at 0.5. GSM8K falls from 75.9 to at best 46.3 at 0.9 density.
- Table 3, Llama-3.3-70B at 50% density with recovery training on 4 H200s. The order is remove 24 of 80 blocks, QLoRA, SVD on MLPs only, then SFT. MMLU 81.99 → 73.51, HellaSwag 65.75 → 55.41, MedMCQA 72.22 → 59.02, GSM8K 77.94 → 80.59, IFEval 71.10 → 81.53.

**Block removal by constrained binary optimization** (Jansen et al.; v3 11 Sep 2026) [arXiv 2602.00161](https://arxiv.org/abs/2602.00161)
- Deletes whole transformer blocks chosen by an Ising-type problem. No tensor network in the compressed model.
- Table 2, Llama-3.3-70B, no retraining: at 40 of 80 blocks removed, MMLU is 76.9 versus 54.0 for the block-influence baseline, but GSM8K is 0.0 for both. At 16 and 24 blocks removed the baseline is better on MMLU (81.5 vs 80.7; 80.9 vs 79.5).
- Table 3, Llama-3.1-8B after retraining, 8 of 32 blocks removed: block influence 65.4 MMLU, this method 64.1.

**Quantization-Aware Healing** (21 Aug 2026), covering the gpt-oss 120B → 60B and 20B → 9B students [arXiv 2608.20953](https://arxiv.org/abs/2608.20953)
- Defines compression as "removing attention heads, feed-forward neurons, or transformer layers, or reducing embedding dimensionality".
- The setup section nonetheless calls it "a tensor-network compression operator", citing CompactifAI, NVIDIA's Puzzle and the block-removal paper together.
- States that "the operator producing the 60B and 9B students is proprietary".
- MXFP4 student versus 120B teacher: MMLU-Pro 73.8 / 78.0, AIME25 76.3 / 80.0, GPQA-D 67.4 / 69.0, AA-LCR 42.7 / 50.0, LiveCodeBench 66.5 / 66.0. Single runs.

**Energy scaling on laptops and Raspberry Pi** (v4 29 Dec 2025) [arXiv 2512.16531](https://arxiv.org/abs/2512.16531)
- Llama-3.1-8B-Q4KM versus the compressed "Gilda v3" (3.2B): CPU use down 31.3% on a MacBook M2 and 60.5% on a Raspberry Pi 5. Accuracy is SimCSE similarity to Gemini 2.5 Flash answers, not a standard benchmark.

**Patent**
- US20250111212A1, "System and Method for Compressing Large Language Model Using Tensor Networks" (Tomut, Jahromi, Orús; priority 2 Oct 2023; published 3 Apr 2025). It claims decomposing selected layers into a tensor network, a random search over edge permutations, and optionally reconstructing the weight matrices. Google Patents lists the US application as pending and EP4535234B1 in the family. [Google Patents](https://patents.google.com/patent/US20250111212A1/en)

**The "95%" figure**
- The company's own article on this number describes a computer-vision model, not an LLM: 258.58 MB → 8.22 MB by tensorization plus quantization, PSNR 42.93 → 40.84 dB. [Company article, 15 May 2026](https://multiversecomputing.com/publications/from-258mb-to-8mb-answering-the-95-compression-question)

### Inferences
- The patent's optional step of reconstructing dense weight matrices would leave no TN factors in a shipped file. For the open models this does not explain the size cut, because their matrices have fewer rows, columns and experts (see Q3).
- The company's published work moved from MPOs in 2024 to structured pruning plus distillation in 2026.

### Gaps
- Seen by title or abstract only: [2603.17917](https://arxiv.org/abs/2603.17917) (weight clustering), [2612.15818](https://arxiv.org/abs/2612.15818) (KV-cache compression), [2403.14379](https://arxiv.org/abs/2403.14379) (TN compressibility of convolutional models). [2608.03796](https://arxiv.org/abs/2608.03796) (efficient distillation) was searched for a TN step and none was found.
- I found no thesis on CompactifAI. My search for one was not exhaustive.
- The energy paper was not read in full. I saw no off-the-shelf ~3B baseline in the parts I read.

## Q3. What compressed models were released, and do the files contain tensor-network factors?

### Takeaway
No. Every open checkpoint I could inspect (HyperNova, Pulsar, Comet, LittleLamb) is a standard architecture with fewer layers, experts, neurons or hidden dimensions, and no added factor tensors. The Slim, DeepSeek, Quasar, Carina, BlackStar and Ash models could not be inspected.

### Cited Findings

**Config differences from the base model** (raw `config.json`, read 27 Dec 2026)

| Release | Base | Fields that changed | Total parameters |
|---|---|---|---|
| [HyperNova-60B](https://huggingface.co/MultiverseComputingCAI/HyperNova-60B/raw/main/config.json) (2 Jan 2026), [2602](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2602), [2605](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2605) | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json) | `num_hidden_layers` 36→32; `num_local_experts` 128→80; `intermediate_size` 2880→2560 | 116.83B → 58.66B |
| [Pulsar-16B](https://huggingface.co/MultiverseComputingCAI/Pulsar-16B-BF16/raw/main/config.json) (Apr 2026) | [Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) | `num_hidden_layers` 52→50; `n_routed_experts` 128→88; `moe_intermediate_size` 1856→1408; `hybrid_override_pattern` | 31.58B → 16.15B |
| [Comet_60B_A12B](https://huggingface.co/MultiverseComputingCAI/Comet_60B_A12B_BF16/raw/main/config.json) (Oct 2026) | [Nemotron-3.5-Super-VL-120B-A12B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) | `n_routed_experts` 512→256; `moe_intermediate_size` 2688→2432 | 124.5B → 61.1B |
| [LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb/raw/main/config.json) and ToolCalling (28 Apr 2026) | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) | `hidden_size` 1024→544; `intermediate_size` 3072→2560 | about 596M unique → 293.3M |
| [Qwen3-Next-80B Uncensored](https://huggingface.co/MultiverseComputingCAI/Qwen3-Next-80B-A3B-Thinking-Uncensored) (Dec 2025) | Qwen3-Next-80B | none; a behaviour edit, not compression | unchanged |
| [Ash-DROID](https://huggingface.co/MultiverseComputingCAI/Ash-DROID), [Ash-LIBERO](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO) (4 Dec 2026) | π0.5 (robotics) | gated, not readable | 3.62B → 1.51B / 1.46B (card) |

**Tensor names**
- For HyperNova (all three versions), Pulsar-BF16, Comet-BF16 and Qwen3-Next, the safetensors index has the same tensor-name patterns as the base and none added. LittleLamb's header lists ordinary Qwen3 tensors. Source: `model.safetensors.index.json` or file header in each repo linked above.

**Weight comparison I ran** (range reads of individual tensors from the repos above; a sample of 3 layers per model and 1-2 experts per layer, not exhaustive)
- **HyperNova (Jan 2026):** base layers 27-30 were dropped. Router rows match 80 distinct base experts. In the sampled experts, all 5,120 gate/up rows match distinct base rows (median cosine 0.993-0.999; wrong-expert control 0.08-0.16). Sampled attention q/v/o rows are bit-identical to the base.
- **Pulsar:** base layers 8 and 45 were dropped; 88 distinct base experts kept; 1,408 distinct base neurons per sampled expert (median cosine 0.991-0.993).
- **Comet:** 256 distinct base experts in original order; the 2,432 neurons are an ordered subset (median cosine 0.997-0.998).
- **LittleLamb:** the 544 hidden dimensions are an ordered subset of Qwen3's 1,024 (median cosine 0.875, next-best match 0.11), consistent with slicing plus heavier retraining.

**What the company says about these models**
- Comet: "The profiler is only an analysis tool: it does not change the model's architecture, so the delivered model is a standard transformer." The steps listed are expert pruning and intermediate-size reduction, then distillation and reinforcement learning. [Comet article, 15 Oct 2026](https://multiversecomputing.com/publications/comet-60b-the-new-open-source-model-from-multiverse-computing)
- Quasar 438B: a "compressed model built from GLM-5.2" using "quantum-inspired expert pruning", from 265 to 148 experts per layer. [Quasar article, 3 Sep 2026](https://multiversecomputing.com/publications/inside-quasar-438b-by-multiverse-computing)
  - Conflict: GLM-5.2's config lists `n_routed_experts` = 256, not 265. [GLM-5.2 config](https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json)
- HyperNova, by contrast, is described as compressed by identifying redundancy in the routing structure "using quantum-inspired tensor decomposition". [HyperNova article, 27 Feb 2026](https://multiversecomputing.com/papers/hypernova-60b-2602-same-intelligence-half-the-size-improved-tool-calling-capability)
- Trade press repeated a stronger version: "Instead of simply removing parameters, CompactifAI restructures the internal weight matrices". [TechRadar, 4 Mar 2026](https://www.techradar.com/pro/rewriting-the-blueprint-not-removing-bricks-multiverse-computing-says-it-can-shrink-large-ai-models-and-cut-memory-use-in-half)

**Company-run benchmarks**
- HyperNova 2605 versus gpt-oss-120b, high effort: MMLU-Pro 76.8 / 79.6, GPQA 71.9 / 74.6, AIME25 90.0 / 93.7, HLE 15.0 / 18.5, AA-LCR 40.3 / 49.0, Terminal-Bench 15.9 / 24.2, Aider 34.2 / 43.6, IFBench 66.6 / 67.0, LiveCodeBench 68.7 / 62.8. [2605 card](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2605)
- HyperNova 2602 versus the smaller gpt-oss-20b: MMLU-Pro 74 / 74, SciCode 32 / 34, LiveCodeBench 64 / 64, AA-LCR 36 / 37, GPQA 69 / 63, Terminal-Bench 16 / 9. [2602 card](https://huggingface.co/MultiverseComputingCAI/Hypernova-60B-2602)
- The January HyperNova scored 25 on BFCL v4 and 12 on τ²-Bench; distillation in 2602 raised these to 62 and 61. [HyperNova article](https://multiversecomputing.com/papers/hypernova-60b-2602-same-intelligence-half-the-size-improved-tool-calling-capability)
- HyperNova throughput on one H200, concurrency 128, 1k in / 1k out: 5,210 tok/s for 2605 versus 3,821 for gpt-oss-120b. [HyperNova article](https://multiversecomputing.com/papers/hypernova-60b-2602-same-intelligence-half-the-size-improved-tool-calling-capability)
- Pulsar versus its base: MMLU-Pro 74.78 / 78.90, GPQA 71.41 / 74.04, LiveCodeBench 68.04 / 71.11, RULER-256K 87.74 / 92.02. [Pulsar card](https://huggingface.co/MultiverseComputingCAI/Pulsar-16B-BF16)
- LittleLamb versus Qwen3-0.6B (thinking): MMLU-Pro 31.21 / 38.27, GPQA 28.18 / 29.59. [LittleLamb card](https://huggingface.co/MultiverseComputingCAI/LittleLamb)
- Comet versus its base: GPQA 88.64 / 89.90, HLE 25.35 / 28.59, SWE-bench Verified 70.00 / 72.07. [Comet card](https://huggingface.co/MultiverseComputingCAI/Comet_60B_A12B_BF16)
- BlackStar 10B (10.69B) versus gpt-oss-20b (20.91B): 86% of the original's score on average; LiveCodeBench 39.89 / 59.15, MMLU-Pro 67.65 / 73.75. [BlackStar page](https://multiversecomputing.com/models/blackstar-10b)

**API-only "Slim" models**
- Llama 3.1 8B Slim and 3.3 70B Slim (8 Apr 2025): "80% compressed" with "60% fewer parameters", 40% faster, 50% cheaper. The same release claims 93% size reduction with a 2-3% accuracy drop, against an "industry-standard 20-30% accuracy loss with 50-60% compression techniques", with no source given for that comparison. [Company release](https://multiversecomputing.com/resources/multiverse-computing-compresses-llama-3-1-8b-and-llama-3-3-70b-by-80-with-almost-no-precision)
- Llama 3.3 70B on Xeon 6 (23 Jul 2026): disk size about 130 → 65 GiB; MMLU 0.7765 → 0.7573, HellaSwag 0.5905 → 0.5791, GSM8K 0.9348 → 0.9242, WinoGrande 0.6788 → 0.7253; output throughput 2.00 → 3.86 tok/s. [Company release](https://multiversecomputing.com/resources/multiverse-computing-unveils-breakthrough-all-compactifai-models-now-run-on-intel-xeon-6)
- DeepSeek R1 Slim (19 Nov 2025): "55% compressed", more than 300B parameters removed. The method is described as using tensor networks to "identify and remove the least important parameters". No scores are given in the text. [Company release](https://multiversecomputing.com/resources/deepseek-r1-uncensored-full-power-fraction-of-the-size)
- Two Slim models in the API changelog, Llama 3.3 70B and Mistral Small 3.1, were added on 11 Jun 2025 and removed on 15 Jul and 25 Aug 2026. [API changelog](https://docs.compactif.ai/changelog/)

### Inferences
- The config changes alone account for the size cuts. Expert parameters scale by 0.494 for HyperNova (80/128 × 32/36 × 2560/2880), 0.476 for Pulsar and 0.452 for Comet, against total ratios of 0.502, 0.511 and 0.491.
- The row matches are what expert and neuron pruning produce. A matrix rebuilt from a heavily truncated MPO would not be expected to keep a subset of the original rows at cosine near 1, and would only save space if stored as factors, which these files do not contain.
- This does not rule out tensor-network analysis being used upstream to choose what to prune, which is what the Comet article says. No published ablation shows that this choice beats standard saliency scores.
- "80% compressed" with 60% fewer parameters fits 0.4 × 0.5 = 0.2, meaning a further 2× from lower precision. The release does not say so. The later 50% disk figure for Llama 3.3 70B does not match either number.

### Gaps
- Architecture of the Slim models, DeepSeek R1 Slim, Quasar, Carina, BlackStar and Ash. BlackStar is labelled open source on its page, but it was not in the Hugging Face listing I pulled and three guessed repo names returned 401.
- The weight comparison is a sample. A full tensor-by-tensor check was not done.

## Q4. What independent evaluations and critiques exist?

### Takeaway
Few outside parties have measured CompactifAI models. NVIDIA (a competitor here) found HyperNova-60B about 7 points below its parent, while Sopra Steria found 30-39% energy savings at near-equal quality on a small custom test. I found no published head-to-head against REAP, SVD-LLM or an equal-size pruned model.

### Cited Findings

**NVIDIA Puzzle report** (v2 26 Mar 2026; HyperNova checkpoint of 11 Feb 2026, before the 2602 and 2605 updates; all rows KV BF16) [arXiv 2602.11937](https://arxiv.org/abs/2602.11937)
- Suite average at high / medium / low effort (Tables 10 and 12): gpt-oss-120B 59.20 / 53.66 / 45.41; NVIDIA's puzzle-88B 59.44 / 56.64 / 50.61; HyperNova-60B 51.86 / 46.23 / 38.77.
- High effort, HyperNova versus parent (Table 12): MMLU-Pro 72.97 / 80.41, RULER-128K 37.27 / 50.89, AA-LCR 30.00 / 48.75, IFBench 57.03 / 64.46, GPQA 73.93 / 77.78, AIME25 88.75 / 91.46.
- HyperNova used 17.09K tokens per answer versus 12.70K. Its maximum throughput was 6.9K versus 4.0K tok/s (64K/64K, 8 H100s), but its request rate at high effort was only 1.288× the parent's, versus 1.490× for puzzle-88B (Table 10).
- On a single H100 at high effort HyperNova's request rate was 2.934×, above puzzle-88B's 2.454× (Table 11).

**Sopra Steria** (7 Jul 2025, preprint; Llama 3.1 8B versus its CompactifAI version; 104 custom questions; V100S) [arXiv 2507.08836](https://arxiv.org/abs/2507.08836)
- Energy down 30% with a 200-token cap and 39% with a 1,000-token cap; time down 5.7% and 18.2%.
- Factual correctness 0.5732 vs 0.6072 and 0.5845 vs 0.5873, scored against GPT-4o answers.
- The authors say they did not compare with quantization or other compression methods.

**Artificial Analysis**
- Labels Quasar 438B as "Based on GLM-5.2". [AA model page](https://artificialanalysis.ai/models/quasar-438b)
- Index 43 for Quasar versus 53 for GLM-5.2, with output speed 183 versus 68 tok/s, as reported by Xataka. [Xataka, 5 Sep 2026](https://xataka.com/robotica-e-ia/espanola-multiverse-ha-lanzado-modelo-ia-avanzado-europa-todo-apunta-a-que-casi-clon-modelo-chino-glm-5-2)
- Index 29.3 (v4.0) for HyperNova 2605, as quoted by the company, which also says gpt-oss-120b "clearly outscores it". [HyperNova article](https://multiversecomputing.com/papers/hypernova-60b-2602-same-intelligence-half-the-size-improved-tool-calling-capability)

**Provenance dispute over Quasar**
- The launch post called Quasar "Europe's Leading AI Model". [Launch post, 2 Sep 2026](https://multiversecomputing.com/resources/introducing-quasar-438b-europe-s-leading-ai-model)
- Xataka reported that the announcement did not mention GLM-5.2, that earlier API documentation had called the capabilities identical to GLM-5.2, and that the company then confirmed the origin in a blog post. [Xataka](https://xataka.com/robotica-e-ia/espanola-multiverse-ha-lanzado-modelo-ia-avanzado-europa-todo-apunta-a-que-casi-clon-modelo-chino-glm-5-2)
- Hacker News commenters raised the same point. This is opinion, not measurement. [HN thread](https://news.ycombinator.com/item?id=49534132)

**Missing baselines raised by others**
- A Hugging Face user asked "How does this compare to REAP from Cerebras?" on 14 Jan 2026. The thread was open with no company reply when I read it. [HF discussion](https://huggingface.co/MultiverseComputingCAI/HyperNova-60B/discussions/3)
- Zenglin Xu (Fudan) called tensor networks promising but warned that for longer inference chains performance "could be suboptimal compared with other techniques". [IEEE Spectrum, 3 Sep 2025](https://spectrum.ieee.org/edge-ai-multiverse-computing)
- On DeepSeek R1 Slim, outside researchers quoted by MIT Technology Review said compressing large models without losing performance is very difficult (Maxwell Venetos) and that the decensoring claims may be overstated (Thomas Cao). Read through a German summary, not the original. [t3n, 25 Nov 2025](https://t3n.de/news/quantenforscher-haben-das-ki-modell-deepseek-r1-geschrumpft-das-hatte-einen-besonderen-effekt-1717635/)
- The Minima paper cites CompactifAI's reported numbers but did not re-run it. [arXiv 2602.01613](https://arxiv.org/abs/2602.01613)

### Inferences
- NVIDIA's result and the company's 2602 card both place the early-2026 HyperNova versions well below the parent on long-context work. The 2605 card reports smaller gaps, but I found no outside suite-level test of 2605 beyond the AA index.
- For a pruned MoE the relevant baseline is expert pruning such as REAP at the same size. That comparison is missing from the cards and papers I read.

### Gaps
- Reddit was not accessible to my tools, so r/LocalLLaMA discussion is not covered.
- Artificial Analysis pages showed no index values when fetched, so the figures above are second-hand.
- No independent test of the Slim models beyond Sopra Steria's single model, and no compression ratio for that model in the text I read.

## Q5. News timeline: funding, partnerships, customers, products

### Takeaway
Multiverse went from a €100M valuation in March 2024 to seeking up to €500M at €1.5B pre-money in July 2026. I could not confirm that the Series C closed. Product focus moved from Slim Llama models to pruned MoE models and the GLM-derived Quasar line.

### Cited Findings
- **4 Mar 2024:** €25M ($27M) round led by Columbus Venture Partners at a €100M valuation; the company claimed more than 80% LLM compression. [TechCrunch](https://techcrunch.com/2024/03/04/multiverse-computing/)
- **Mar 2025:** Spanish government announced about €67M through SETT. [The Quantum Insider](https://thequantuminsider.com/2025/03/04/multiverse-computing-announces-a-70-million-investment-from-the-spanish-government/) A June 2025 government release puts the authorized amount at €59.2M. [Spanish government](https://digital.gob.es/en/comunicacion/notas-prensa/secretaria-digitalizacion-e-inteligencia-artificial/2025/06/2025-06-03) (Both read as search results, not in full.)
- **8 Apr 2025:** Llama 3.1 8B and 3.3 70B Slim. [GlobeNewswire](https://www.globenewswire.com/news-release/2025/04/08/3057643/0/en/Multiverse-Computing-Compresses-Llama-3-1-8B-and-Llama-3-3-70B-By-80-With-Almost-No-Precision-Loss.html)
- **12 Jun 2025:** Series B of €189M (about $215M), led by Bullhound with HP Tech Ventures, SETT, Forgepoint, CDP, Santander Climate VC, Toshiba and Grupo SPR. Claims: up to 95% smaller, 4-12× faster, 50-80% cheaper inference, about 100 customers, 160 patents. [TechCrunch](https://techcrunch.com/2025/06/12/multiverse-computing-raises-215m-for-tech-that-could-radically-slim-ai-costs)
- **19 Nov 2025:** DeepSeek R1 Slim. [Company](https://multiversecomputing.com/resources/deepseek-r1-uncensored-full-power-fraction-of-the-size)
- **2 Jan 2026:** HyperNova-60B repo created; 2602 followed in February and 2605 in the spring. [Hugging Face](https://huggingface.co/MultiverseComputingCAI)
- **28 Apr 2026:** LittleLamb. [Hugging Face](https://huggingface.co/MultiverseComputingCAI/LittleLamb)
- **23 Jul 2026:** CompactifAI models on Intel Xeon 6. [Company](https://multiversecomputing.com/resources/multiverse-computing-unveils-breakthrough-all-compactifai-models-now-run-on-intel-xeon-6)
- **27 Jul 2026:** Series C "targeting up to" $570M (€500M) at $1.7B (€1.5B) pre-money, co-led by Forgepoint, BNP Paribas's SIVF and Bullhound. Named customers include Allianz, Bank of Canada, Bosch, Iberdrola, Indra, PwC and Telefónica. [Company](https://multiversecomputing.com/resources/multiverse-computing-announces-series-c-fundraising-targeting-up-to-usd570m-eur500m-to-power) No committed amount was disclosed, and the growth figures are self-reported and unaudited. [The Next Web](https://thenextweb.com/news/multiverse-computing-570m-series-c-1-7bn-valuation)
- **Revenue:** Sacra gives FY2025 recognized revenue of €11.1M against a €30M forecast, a net loss of about €24M, and about €100M annualized in January 2026. It flags free pruning and quantization tools as a commoditization risk. [Sacra](https://sacra.com/c/multiverse-computing/)
- **2 Sep 2026:** Quasar 438B. [Company](https://multiversecomputing.com/resources/introducing-quasar-438b-europe-s-leading-ai-model)
- **15 Oct 2026:** Comet 60B. [Company](https://multiversecomputing.com/publications/comet-60b-the-new-open-source-model-from-multiverse-computing)
- **30 Nov 2026:** Quasar 1.2 358B, compressed from GLM-5.3. [News index](https://multiversecomputing.com/resources), [model page](https://multiversecomputing.com/models/quasar-1-2-358b)
- **2 Dec 2026:** Founding partner of the Z.ai Sovereign Program with early access to GLM models. The company describes Quasar as "derived from GLM". [Company](https://multiversecomputing.com/news/multiverse-computing-and-z-ai-partner-to-bring-efficient-and-accountable-open-weight-ai-to)
- **Dec 2026:** Ash robotics models. [Hugging Face](https://huggingface.co/MultiverseComputingCAI/Ash-DROID)

### Inferences
- The gap between €11.1M recognized in FY2025 and about €100M annualized a month later is large. The public sources do not explain what is counted in the second figure.

### Gaps
- Whether the Series C closed, the amount raised, and the post-money valuation. Sacra gives $2.3B; a Sifted search snippet gives €2bn (the article returned 403). A search result also says Orange Ventures took part in the round; I did not open that page.
- Annualized revenue is second-hand; I found no audited source.
- Several December 2026 items (SmartPM, Xoople, Opper, Capgemini) were seen only as headlines on the [news index](https://multiversecomputing.com/resources).

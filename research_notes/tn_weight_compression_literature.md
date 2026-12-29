# Compressing transformer/LLM weights with tensor networks: literature fact file (to 27 Dec 2026)

**How to read this file**
- Numbers were read in the paper PDF (table named) unless tagged **[abstract]** (abstract only) or **[secondary]** (read on a third-party page).
- Compression conventions differ. "ρ kept" = fraction retained. "x% removed" = fraction of parameters removed. "MHA-only CR" and "local CR" are NOT whole-model ratios.
- PPL = perplexity, WT2 = WikiText-2, FT = fine-tuning. "Same-budget SVD?" = does the paper compare with matrix low-rank at the same parameter count.
- The master comparison table covering all questions is at the start of Q2's Cited Findings.
- Excluded by scope: CompactifAI's own results, adapters/PEFT, KV-cache tensorization, TN-native architectures.

## Q1. History: what worked and what did not

### Takeaway
TT/TR gave very large compression on over-parameterised fully connected, RNN-input and embedding layers **trained in the format**, and there it beat matrix low-rank at equal budget. The gains shrank once the easy layer stopped being the bottleneck.

### Cited Findings
- Novikov et al. 2015: on VGG-16's 25088x4096 layer, TT-rank 2 gave a 194,622x layer reduction, but only 3.9x for the network (7.4x with two TT layers). Top-5 error went 11.2 -> 11.5 (Table 2 and text). — [arXiv 1509.06569](https://arxiv.org/abs/1509.06569)
- Same table: the matrix-rank baseline at the same 3.9x network compression collapsed (rank 1: 97.6% top-5 error; rank 5: 53.9%). — [arXiv 1509.06569](https://arxiv.org/abs/1509.06569)
- TT-RNN/GRU: up to 40x fewer RNN parameters with preserved performance **[abstract]**. — [arXiv 1705.08052](https://arxiv.org/abs/1705.08052)
- Tensor Ring Nets: LeNet-5 11x without loss; Wide ResNet 243x with 2.3% CIFAR-10 degradation **[abstract]**. — [arXiv 1802.09052](https://arxiv.org/abs/1802.09052)
- TT embeddings, NMT (Table 2): BLEU 29.58 dense; at ~15x TT 29.17 vs low-rank 28.98; at ~60x TT 28.26 (58.5x) vs low-rank 24.80 (62x). — [arXiv 1901.10787](https://arxiv.org/abs/1901.10787)
- TT embeddings, Transformer-XL on WikiText-103 (Table 3): test PPL 24.37 dense; 25.67 for TT at 3.8x vs 26.92 for low-rank at 4x. — [arXiv 1901.10787](https://arxiv.org/abs/1901.10787)
- Tensorized Transformer (Ma et al. 2019, block-term attention, trained from scratch): WikiText-103 test PPL 18.9 with 85.3M params vs 18.3 for Transformer-XL-Large with 257M (Table 2). The operation changes attention itself, so this is not weight compression. — [arXiv 1906.09777](https://arxiv.org/abs/1906.09777)
- Kronecker products compressed IoT RNNs 15-38x but lost ~26% accuracy on large NLP tasks; an added sparse overlay gave 25x with 1.4% perplexity loss **[abstract]**. — [arXiv 2001.08896](https://arxiv.org/abs/2001.08896)
- BERT with 1/7 of the Transformer-layer parameters performed on par on GLUE; 1/48 kept 96.7% of performance **[abstract]**. — [arXiv 2205.10036](https://arxiv.org/abs/2205.10036)
- KroneckerBERT: compression factor 19 with intermediate-layer distillation, reported above other compression methods on GLUE **[abstract]**. — [arXiv 2109.06243](https://arxiv.org/abs/2109.06243)
- GPT-2 small at ~81M params, WT103 PPL: GPT-2 29.16, TQCompressor 40.28, KnGPT-2 40.97, DistilGPT-2 44.53 (Table 2). — [arXiv 2401.16367](https://arxiv.org/abs/2401.16367)
- Krony-PT at 81M: 42.74; its 80M variant 41.06 (Table V). — [arXiv 2412.12351](https://arxiv.org/abs/2412.12351)

### Inferences
- The early wins share two features absent from post-training LLM compression: training in the format, and one hugely redundant layer.
- The GPT-2 Kronecker line lost ~40% in perplexity for a 1.5x reduction and used distillation as its reference point, never SVD.

### Gaps
- RNN/CNN, BERT extreme-compression and KroneckerBERT numbers above are abstract-level.

## Q2. Post-training tensorization of >=1B-parameter LLMs

### Takeaway
Against a comparably activation-aware SVD, plain TT/MPO loses in most direct comparisons found (exception: Qwen3-1.7B at 20% in AMPO, with different layer allocations). TN formats can beat *weaker* SVD baselines, mainly at aggressive compression. The one strong, well-controlled TN win is FTC (Sep 2026): activation-weighted Tucker over the native Q/K/V x head structure, attention only.

### Cited Findings

#### Master comparison table (all key questions)

| Paper | Year / venue | Decomposition | Model | Compression (definition) | Metric before -> after | FT? | Same-budget SVD baseline? Who wins | Code |
|---|---|---|---|---|---|---|---|---|
| [Zagitov et al., Rethinking TD](https://arxiv.org/abs/2606.03465) | 2026, [ICML 2026 workshop poster](https://icml.cc/virtual/2026/68106) | Tucker (MHA), TT rank<=64 with 12 cores (all) | GPT-J 6B, LLaMA-2 7B | 24.1% / 24.4% of non-embedding params removed (7-8 blocks) | C4 PPL 11.71 -> 48.09 (21.51 + LoRA); 6.63 -> 23.53 (17.15 + LoRA) | none / rank-16 LoRA | Yes. **SVD wins** (at ~17%: Tucker+SVD ~19 vs TT-based >28, GPT-J) | [TT-LLM](https://github.com/brain-lab-research/TT-LLM) |
| same | same | Tucker over expert stack (TD-MoE) | Qwen3-30B-A3B, GPT-OSS-20B | up to 24 / 12 MoE layers | figure only | none | vs MoBE (shared-basis matrix): **MoBE wins** | same |
| [Beatini et al., AWT](https://arxiv.org/abs/2610.10085) | Oct 2026, arXiv | TT, tree TN + diagonal activation scaling | Llama-3.1-8B, Ministral-8B, Qwen2.5-7B | 2/4/6x on ONE matrix at a time | WT2 8.64 -> 8.76/8.85/8.93 | none | Yes. **SVD wins**: 8.71/8.81/8.87 | none found |
| [Martinez Martin et al., AMPO](https://arxiv.org/abs/2612.30995) | Dec 2026, arXiv | MPO (TT-SVD) + activation/Fisher scaling | Qwen3-1.7B, Qwen3-8B | 10% / 20% of total params removed | 8B WT2 8.11 -> 9.49 / 37.10 | none | Similar totals, different layer allocation. 8B: **ASVD wins** (8.76 / 15.16). 1.7B at 20%: MPO wins (47.6 vs 65.9) | promised |
| [Chen et al., FTC](https://arxiv.org/abs/2610.00717) | Sep 2026, preprint | Tucker over Q/K/V+heads, sparse core, activation metric, sequential | 7 models, 6B-32B | attention only, ρ kept 0.8-0.2 (8.6-25.8% whole-model at ρ=0.2) | Qwen3-32B 7.61 -> 9.22 at ρ=0.2 | none | Yes, best control in the field. **TN wins**: 9.22 vs 22.97 (Seq-SVD) | none found |
| [LeSTD](https://openreview.net/forum?id=0oHaazjMUX) | ICLR 2026 poster | Tucker + sparse core, MHA only | GPT-J, Llama-2-13B, OPT-30B | 0.2-0.8 | OPT-30B at 0.2: 42.70 | none | vs SVD-LLM 50.25: TN wins **[secondary]** | "TBD" [secondary] |
| [TensorLLM](https://arxiv.org/abs/2501.15674) | 2025, IJCNN | Tucker, shared factors over heads | RoBERTa, GPT-J, LLaMA-2 7B | up to 247x of MHA params **of one layer** | task accuracy rises | none | vs LASER as hybrid, not matched budget | [repo](https://github.com/guyuxuan9/TensorLLM) |
| [Saten](https://arxiv.org/abs/2505.14871) | EMNLP 2025 | TT + sparse residual | BERT, Llama-3.2-1B / 3B | 1.24B -> 0.78B / 0.38B; 3B "CR 0.6" | 3B WT2 7.60 -> 780.66 -> 13.37 after LoRA | yes | Yes. Plain **TT loses to SVD**; TT+sparse wins | [repo](https://github.com/rmsolgi/saten) |
| [LatentLLM](https://arxiv.org/abs/2505.18413) | 2025, arXiv | joint decomposition of QK, VO, up/down | OPT 125M-13B | 10-40% "size reduction" | OPT-6.7B WT2 10.9 -> 11.5 (20%) / 18.0 (40%) | none | vs local ASVD variants: joint wins (13.5 / 27.2) | none found |
| [Minima](https://arxiv.org/abs/2602.01613) | Feb 2026, company preprint | Tucker/TT/TR mixture | "Qwen3-32B" | 32.0B -> 20.8B params | PPL 8.3 -> 8.5 | yes ("healing") | **No** | none found |
| [KARIPAP](https://arxiv.org/abs/2510.21844) | 2025, arXiv | claimed iPEPS + TRG | LLaMA-2 7B | 7B -> 2.1B; 27.1 -> 2.1 GB incl. quantization | MMLU 51.32 -> 48.21 | brief | **No** | none found. LOW CREDIBILITY |
| [TD-MoE](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf) | ICLR 2026 poster | Tucker over (expert,out,in) + whitening | Qwen2-57B-A14B, Mixtral-8x7B, Phi-3.5-MoE | 20/40/60% | Mixtral WT2 3.84 -> 4.49/5.79/17.78 (output-whitened; input-whitened 4.67/7.17/13.64) | none | vs MoE-SVD: wins accuracy, mixed PPL; weaker in 3 later re-runs on some models | [repo](https://github.com/ust-xu/TD-MoE) |
| [SLBF](https://arxiv.org/abs/2610.09342) | Oct 2026, arXiv | (k,k,1) block-term across experts + SiLU | 5 MoEs, 16B-122B | 15-37% of TOTAL params removed | Qwen3-30B avg 84.9 -> 84.3 (24%) / 82.4 (36%) | none, data-free | vs MoBE (Tucker-1): **BTD wins** | none found |
| [MoBE](https://arxiv.org/abs/2508.05257) | 2025-26 | shared basis (= Tucker-1) + nonlinearity | Qwen3-235B, DeepSeek-V3, Kimi-K2 | 24-30% removed | 1-2% accuracy drop [abstract] | none | matrix-style baseline | n/a |
| [GS-MoE](https://arxiv.org/abs/2610.32009) | Oct 2026, preprint | groupwise shared subspaces + neuron pruning | DeepSeekMoE-16B, Qwen2-57B, Mixtral | 20/40/60% | Qwen2-57B WT2 5.12 -> 7.87 (60%) | none | beats TD-MoE on Qwen2-57B (12.49) | [repo](https://github.com/cbacary/GS-MoE) |
| [Survey with experiments](https://arxiv.org/abs/2608.30505) | Aug 2026, arXiv | low-rank / Kronecker / TT / TTM | GPT-2 small, from scratch | 85.0M -> 33-35M non-embedding params | val loss 3.345 -> 3.559 Kron / 3.621 low-rank / 3.769 TTM / 3.874 TT | trained from scratch | Yes. **TT and TTM lose; Kronecker wins** | n/a |
| [GPT-TTM](https://arxiv.org/abs/2306.02697) | 2023, arXiv | TTM | GPT-2 medium, from scratch | 61% of params kept | WT103 PPL 20.56 -> 30.85 | from scratch | Yes: SVD-50 = 55.46. TTM wins | n/a |
| [QuatTucker-ZigZagGPT](https://arxiv.org/abs/2611.33983) | Nov 2026, arXiv, one author | cross-layer Tucker basis over FFN stack + quaternion layers | GPT-2-scale, from scratch | 70.9M vs 85.0M backbone params | FineWeb-Edu loss 3.3582 vs 3.3439 (OpenAI GPT-2) | from scratch | none seen in the parts read | [repo](https://github.com/shu195/QuatTucker-ZigZagGPT) |
| [CoMERA](https://arxiv.org/abs/2405.14377) | NeurIPS 2024 | rank-adaptive TT/TTM | BERT-large, CodeBERT-large | 2.69x / 4.23x overall | pretrain loss 1.26 -> 1.45 / 0.28 -> 0.40 | from scratch | No | [repo](https://github.com/ziyangjoy/CoMERA) |
| [Tensorized embeddings](https://arxiv.org/abs/1901.10787) | 2019-20 | TTM embedding, trained | Transformer-big (NMT), Transformer-XL | 15.3x of the embedding | BLEU 29.58 -> 29.17 | from scratch | Yes. **TT wins** (low-rank 28.98 at 15.5x) | n/a |
| [KnGPT2](https://arxiv.org/abs/2110.08152) / [TQCompressor](https://arxiv.org/abs/2401.16367) / [Krony-PT](https://arxiv.org/abs/2412.12351) | 2021 / 2024 / 2024 | Kronecker (+permutation, +sum) | GPT-2 small | 124M -> ~81M | WT103 29.16 -> 40.97 / 40.28 / 42.74 | distillation / training | vs DistilGPT2 (44.53), not SVD | see papers |

**Zagitov et al. (negative)** — [arXiv 2606.03465](https://arxiv.org/abs/2606.03465)
- Table 4, LLaMA-2 7B, direct / +LoRA, C4 PPL (dense 6.63): Tucker MHA, 8 blocks, 8.1% removed: 10.14 / 9.36. TT FFN, 16.3% removed: 15.77 / 13.40. Tucker+TT, 24.4% removed: 23.53 / 17.15.
- Table 4, GPT-J 6B (dense 11.71): Tucker+TT, 24.1% removed: 48.09 / 21.51.
- Section 5: at ~17% bits saved on GPT-J, Tucker(MHA)+LASER-SVD(FFN, rank 1024) has PPL ~19 while TT-based combinations exceed ~28.
- Section 5: round-to-nearest 4-bit and 8-bit quantization show no perceptible PPL degradation up to ~18% bits saved and dominate every decomposition.
- Table 3 (local ratios of the compared layers): TT on one FFN block 398.63x, Tucker on MHA 240.49x, LASER rank-1024 on FFN 2.92x.
- Theory: a Frobenius-optimal tensorization can leave an operator-norm residual up to sqrt(min(m,n)) times the matrix-optimal value. Measured spectral exponents on Qwen3-30B-A3B expert unfoldings are all below 1/2 (Table 1: 0.025-0.402).
- Stated limits: two dense and two MoE models; the bounds are worst-case, not tight.

**AWT (TT and tree TN)** — [arXiv 2610.10085](https://arxiv.org/abs/2610.10085)
- Table A.11, Llama-3.1-8B, one operator replaced at a time, WT2 PPL (dense 8.64) at 2/4/6x: vanilla TT/TTN 8.79/8.90/8.97; AWT 8.76/8.85/8.93; SVD 8.71/8.81/8.87.
- Table A.4, by topology with AWT: TT 8.78/8.98/9.07; tree (depth 4) 8.72/8.79/8.84.
- Errors compound: all seven matrices in only the last 2 blocks at 2x gives 21.53 vanilla and 13.79 AWT (Table A.20).
- The tree beats the TT chain most clearly on attention Wq and Wk. MLP matrices are generally harder to tensorize at matched compression (discussion section).

**AMPO** — [arXiv 2612.30995](https://arxiv.org/abs/2612.30995)
- Table 6, Qwen3-8B WT2 (dense 8.11). 10% removed: SVD 11.09, ASVD 8.76, MPO 9.55, AMPO 9.49. 20% removed: SVD 105.75, ASVD 15.16, MPO 54.65, AMPO 37.10.
- Table 6, Qwen3-1.7B WT2 (dense 14.64) at 20%: SVD 285.47, ASVD 65.94, MPO 52.50, AMPO 47.57.
- The authors warn that matrix and tensor runs use different layer allocations (Table 3: 25 layers for SVD vs 16 for MPO on 8B at 20%), so the gap cannot be assigned to the format.
- Compressing the layer-2 MLP of Qwen3-1.7B alone collapses the model, and weight-space metrics do not reveal it [abstract].

**FTC (positive)** — [arXiv 2610.00717](https://arxiv.org/abs/2610.00717)
- Seq-SVD is the paper's per-matrix control: same activation metric and same sequential calibration. WT2 PPL, FTC vs Seq-SVD vs SVD-LLM (Table 6):

| Model (dense) | ρ=0.6 | ρ=0.4 | ρ=0.2 |
|---|---|---|---|
| Mistral-7B (5.32) | 5.44 / 5.69 / 5.92 | 5.70 / 6.54 / 7.34 | 7.33 / 12.10 / 25.40 |
| Llama-3-8B (6.14) | 6.64 / 7.03 / 8.02 | 7.31 / 8.75 / 12.61 | 10.44 / 19.46 / 48.09 |
| Qwen3-8B (7.00) | 7.36 / 7.65 / 9.24 | 8.48 / 8.82 / 15.59 | 10.70 / 23.66 / 75.77 |
| Qwen3-32B (7.61) | 7.77 / 7.98 / 9.23 | 8.08 / 8.86 / 15.13 | 9.22 / 22.97 / 66.29 |

- A data-free dense Tucker baseline ("TLLM-gen", TensorLLM-style) beats SVD-LLM at ρ=0.2 on all seven models (e.g. Mistral 18.41 vs 25.40, Qwen3-32B 29.71 vs 66.29). At ρ=0.6 it loses on Mistral, Llama-3 and Qwen2.5 (34.10 vs 8.56) and wins narrowly on the other four. Against Seq-SVD it loses on all seven at both ratios (Table 6).
- Whole-model saving is small: at ρ=0.2 it is 14.8% (Mistral-7B), 13.4% (Llama-3-8B), 8.6% (Qwen2.5-7B), 24.9% (GPT-J) (Table 4).
- GSM8K collapses earlier than PPL. Qwen3-8B: 0.855 dense, 0.73 at ρ=0.6, 0.10 at ρ=0.4. Qwen3-32B: 0.885, 0.77, 0.75, then 0.28 at ρ=0.2 (Table 2).
- Ablation (Table 3), PPL with a dense Tucker core vs Seq-SVD at ρ=0.6: Mistral 6.37 vs 5.69; Llama-3 8.45 vs 7.03; Qwen2.5 12.71 vs 7.98; Qwen3-8B 9.28 vs 7.65. At ρ=0.2 the dense core wins: 7.65 vs 12.10, 11.19 vs 19.46, 26.89 vs 150.93, 11.63 vs 23.66.
- Calibration matters. Mistral at ρ=0.2 gives WT2 7.33 with WT2 calibration and 12.41 with C4 calibration. Qwen2.5-7B with C4 at ρ=0.2 is numerically unstable (Table 18).
- FTC used 256 calibration sequences; data-dependent baselines used their published 128 (Section 4).

**Other post-training papers**
- Saten, Llama-3.2-3B, "CR 0.6", WT2 (Table 6; dense 7.60). Zero-shot: TT 312,755; SVD 120,485; TT+sparse 780.66. After LoRA: TT 1813.55; SVD 776.16; TT+sparse 13.37 (dense+LoRA 7.18). — [arXiv 2505.14871](https://arxiv.org/abs/2505.14871)
- Saten, Llama-3.2-1B after FT at 0.53B params: SVD 65.50/67.86/61.54/50.00 vs TT 62.08/51.79/42.31/51.00 on BoolQ/CB/WSC/COPA (Table 2). All metrics are from a single run. — [arXiv 2505.14871](https://arxiv.org/abs/2505.14871)
- LatentLLM, OPT-6.7B WT2 (dense 10.9) at 10/20/30/40%: joint 10.7/11.5/13.5/18.0 vs best local ASVD 11.8/13.5/17.0/27.2 (Table 2). — [arXiv 2505.18413](https://arxiv.org/abs/2505.18413)
- Tucker characterisation on Llama-2 and BERT: 9% model-size reduction costs 4 to 10 accuracy points without retraining **[abstract]**. — [arXiv 2405.06626](https://arxiv.org/abs/2405.06626)
- Minima: PPL 8.3 -> 8.5, MMLU 64.1 -> 63.3, GSM8K 23.0 -> 22.6, 40 -> 50 tokens/s without speculative decoding (Tables 1-3). No SVD baseline appears in its tables. — [arXiv 2602.01613](https://arxiv.org/abs/2602.01613)
- KARIPAP (Tables 1-2): MMLU 51.32 -> 48.21 at "93%", where the model is 2.1B params in mixed Float-16/Int-4. — [arXiv 2510.21844](https://arxiv.org/abs/2510.21844)
- KARIPAP's abstract repeats CompactifAI's headline figures exactly (93% memory, 70% parameters, 50% training, 25% inference, 2-3% accuracy). — [KARIPAP](https://arxiv.org/abs/2510.21844), [CompactifAI](https://arxiv.org/abs/2401.14109)
- TLASER (c-product tensor SVD), GPT-J, one layer, N=500: 56.40% vs 56.00% for LASER at equal rank ratio; the authors call this not statistically significant (Section 6). — [arXiv 2601.17112](https://arxiv.org/abs/2601.17112)

### Inferences
- **The Zagitov comparison is not matched per layer.** TT is run at ~400x local compression in a few blocks and matched only on total bits saved. It shows "extreme TT in few blocks" is bad, not that moderate-rank TT is. AWT closes part of this gap at 2-6x local, and SVD still wins on pooled results.
- **AWT's tree backend is a near-tie.** Tree+AWT (8.72/8.79/8.84) vs unweighted SVD (8.71/8.81/8.87) differs by <=0.03 PPL. That SVD is not activation-weighted, so this does not show a tree advantage. The rows are also medians from different tables.
- **FTC's gain is regime-dependent.** At mild compression a plain dense Tucker core loses to per-matrix SVD, so the win there comes from the sparse core. The tensor structure itself pays at ρ=0.2.
- **FTC lacks one control.** I saw no joint matrix SVD of the stacked [Q;K;V] with a shared input basis. That would separate "sharing the input factor" from "genuinely multilinear structure".
- Minima's scores look low for Qwen3-32B (GSM8K 23.0). FTC reports 0.885 5-shot GSM8K for a Qwen3-32B. Protocols differ, but treat Minima as weak evidence.
- KARIPAP should not be used as evidence for PEPS.

### Gaps
- No whole-model (attention + FFN) TN result at >=2x parameter reduction was found that is independent, has a matched activation-aware SVD baseline, and stays near dense quality.
- LeSTD's PDF was not readable (HTTP 403). Its numbers come from [papernotes.org](https://en.papernotes.org/ICLR2026/model_compression/lestd_llm_compression_via_learning-based_sparse_tensor_decomposition/). FTC re-ran a port of it ("enh-LeSTD").

## Q3. MoE: joint tensor compression across experts

### Takeaway
This is the most active and most favourable area, but the winning structure is not full Tucker. Compressing the expert mode hurts. Shared low-rank bases with expert-specific factors (block-term-like) lead in 2026.

### Cited Findings
- TD-MoE (ICLR 2026, Table 1), average accuracy of its better whitening variant vs MoE-SVD. Mixtral: 0.62 vs 0.58 (20%), 0.57 vs 0.50 (40%), 0.45 vs 0.37 (60%); dense 0.63. Qwen2-57B: 0.58 vs 0.56, 0.56 vs 0.48, 0.52 vs 0.47; dense 0.59. — [TD-MoE PDF](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
- TD-MoE does not always win on PPL. Phi-3.5-MoE WT2, TD-MoE vs MoE-SVD: 4.7 vs 4.6, 6.4 vs 5.5, 13.7 vs 7.5 at 20/40/60% (Table 7). Qwen2-57B at 20%: 6.65 vs 5.41 (Table 1). — [TD-MoE PDF](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
- The paper gives two different dense WT2 baselines for Qwen2-57B: 5.12 (Table 1) and 5.87 (Table 6). — [TD-MoE PDF](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
- For Mixtral it uses an "expert-preserving" scheme, i.e. the expert dimension is not compressed (Section 4.1). — [TD-MoE PDF](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
- Independent test 1: TD-MoE is substantially worse than MoBE on Qwen3-30B-A3B. At equal storage, reducing the expert-mode rank is consistently worse than keeping it full (GPT-OSS-20B, Section 3.4). — [arXiv 2606.03465](https://arxiv.org/abs/2606.03465)
- Independent test 2 (SLBF Table 3, Mixtral, 24% of total params removed, C4 calibration): TD-MoE WT2 PPL 16.68 vs SLBF 6.92; dense 5.64. — [arXiv 2610.09342](https://arxiv.org/abs/2610.09342)
- Independent test 3 (AdaWhiten Table 1, average PPL at 40%). Qwen3-30B: TD-MoE 37.28, MoE-SVD 21.60, D2-MoE 21.06. Mixtral: TD-MoE 11.86, MoE-SVD 13.81, D2-MoE 10.35. — [arXiv 2612.28368](https://arxiv.org/abs/2612.28368)
- AdaWhiten also finds that whitening hurts TD-MoE on Qwen3-30B at every ratio (average PPL at 40%: unwhitened 32.51, whitened 37.28) but helps on Mixtral (at 60%: 25.93 vs 22.35) (Table 8). — [arXiv 2612.28368](https://arxiv.org/abs/2612.28368)
- SLBF (Table 2), average over nine benchmarks, SLBF vs MoBE vs dense. Qwen3-30B at 24%: 84.3 / 82.8 / 84.9. Gemma4-26B at 37%: 81.8 / 67.5 / 85.1. Qwen3.5-122B at 34%: 88.0 / 82.8 / 86.3. — [arXiv 2610.09342](https://arxiv.org/abs/2610.09342)
- SLBF states its pre-activation mixture is a rank-(k,k,1) block-term decomposition and that MoBE's is the Tucker-1 case (Section 4.1). — [arXiv 2610.09342](https://arxiv.org/abs/2610.09342)
- SLBF limits: weight-space only, no quantization interaction, and efficient forward computation in factored form is out of scope. — [arXiv 2610.09342](https://arxiv.org/abs/2610.09342)
- MoBE: 24-30% fewer parameters on Qwen3-235B, DeepSeek-V3 and Kimi-K2 with 1-2% accuracy drop **[abstract]**. — [arXiv 2508.05257](https://arxiv.org/abs/2508.05257)
- GS-MoE (Table 1), Qwen2-57B WT2: 6.59 at 40% and 7.87 at 60%, vs TD-MoE 8.07 and 12.49. On Mixtral at 60%, D2-MoE is best (6.46 vs 15.94). — [arXiv 2610.32009](https://arxiv.org/abs/2610.32009)
- AMD's BTExperts (tree of shared dominants + low-rank corrections): the tree ties the flat form, +0.112 vs +0.105 PPL at ~7.5x on one Mixtral layer (Table 6). It reports expert weights as near-orthogonal. — [arXiv 2608.07814](https://arxiv.org/abs/2608.07814)
- MPO experts trained from scratch (MPOE, T5/GPT-2): 27.2x fewer total parameters than Switch Transformers **[abstract]**. — [arXiv 2203.01104](https://arxiv.org/abs/2203.01104)

### Inferences
- Several groups agree on the mechanism: experts are close to independent directions, so an expert-mode Tucker rank below the expert count is the wrong prior. Sharing in the feature modes is what pays.
- Credibility order: SLBF (five models, code/math benchmarks) > GS-MoE ~ AdaWhiten > TD-MoE's own margins.
- GS-MoE's TD-MoE perplexities are identical to TD-MoE's published output-whitened rows (a few accuracy cells differ), so they appear quoted, not re-run.

### Gaps
- No SLBF replication by another group was found. No comparison of block-term, TT-over-experts and tree at equal budget with activation weighting was found.

## Q4. Cross-layer cores, joint attention heads, tensorized LLM embeddings

### Takeaway
Joint treatment of heads/projections inside a layer helps. Cross-layer sharing has mixed evidence and one explicit negative. Per-token TT embedding compression of pretrained models fails beyond about 2x.

### Cited Findings
- TensorLLM Table II: MHA compression up to 247.30x (GPT-J, HotpotQA) with accuracy 19.6 -> 20.15, but loss worsens 3.40 -> 4.49. LLaMA-2 ratios are 3.54-5.81x. Ratios are for MHA parameters in one transformer layer. — [arXiv 2501.15674](https://arxiv.org/abs/2501.15674)
- A rank-64 Tucker on one LLaMA-2 attention block is 240x locally and saves 1.01% of non-embedding parameters (Table 3). — [arXiv 2606.03465](https://arxiv.org/abs/2606.03465)
- TRAWL stacks weight matrices and applies CP/Tucker as denoising; up to 16% better benchmark performance **[abstract]**. — [arXiv 2406.17261](https://arxiv.org/abs/2406.17261)
- Basis Sharing (cross-layer matrix SVD), LLaMA-7B WT2 at 20/50%: 7.74/19.99 vs SVD-LLM 7.94/23.97; dense 5.68 (Table 1). — [arXiv 2410.03765](https://arxiv.org/abs/2410.03765)
- Negative: a unified cross-layer formulation cut reconstruction error by up to 46% on Pythia, yet perplexity and accuracy were severely worse than per-layer SVD-LLM **[abstract]**. — [arXiv 2605.30836](https://arxiv.org/abs/2605.30836)
- QuatTucker-ZigZagGPT treats the stack of FFN layers as a 3D tensor with a shared basis and depth-specific Tucker cores (plus quaternion layers), trained from scratch at GPT-2 scale. The headline win over a dense model (39.0M vs 85.0M backbone, loss 5.3706 vs 5.4410) is after only 1,000 steps / 16.4M tokens. After 6B tokens it has 70.9M backbone params and loss 3.3582, vs 3.3439 for OpenAI's GPT-2 (85.0M) (Tables 3-4). — [arXiv 2611.33983](https://arxiv.org/abs/2611.33983)
- TensorGPT (per-token MPS embeddings): the abstract claims 39-66x embedding compression, but the results text says significant loss tends to appear above 2.0x. It counts PPL up to 100 as a "negligible" drop. — [arXiv 2307.00526](https://arxiv.org/abs/2307.00526)
- TensorSLM (follow-up, workshop): comparable performance at ~2.0x embedding compression **[abstract]**. — [arXiv 2506.13514](https://arxiv.org/abs/2506.13514)
- Pre-registered negative on the same per-token construction (Table 4): at <=1% PPL loss the best "compression" is 0.644x on GPT-2 (1.55x inflation) and 0.790x on OPT-1.3B. 94% and 100% of rows need the full bond dimension. — [arXiv 2609.34292](https://arxiv.org/abs/2609.34292)

### Inferences
- The embedding negative covers row-wise MPS only. The whole-table TTM of Hrinchuk et al., trained in format, is a different construction, as the negative paper itself notes.
- The only cross-layer Tucker core found is QuatTucker (GPT-2 scale, trained from scratch, one author). No post-training cross-layer TN core for a pretrained LLM was found; Minima lists it only as future work.

### Gaps
- The cross-layer negative is abstract-level here; its tables were not read.

## Q5. Training from scratch in tensorized form

### Takeaway
It trains stably and beats plain low-rank in some settings, but no from-scratch TN model at >=1B parameters was found. The best controlled test shows TT and TTM losing to low-rank, with Kronecker winning.

### Cited Findings
- Controlled GPT-2 small test: 2.5B FineWeb-Edu tokens, three seeds, common recipe, 33-35M non-embedding params. Validation loss: Kronecker 3.559, low-rank 3.621, TTM 3.769, TT 3.874; dense (85.0M) 3.345. Fixed shapes and uniform ranks (Section 10.1). — [arXiv 2608.30505](https://arxiv.org/abs/2608.30505)
- Same section: at batch 1, compiled factorized models take 1.3-1.8x the dense time; at batch 32 they are near or below dense (TT 67.1 ms vs 86.0 ms). — [arXiv 2608.30505](https://arxiv.org/abs/2608.30505)
- GPT-TTM, GPT-2 medium, WT103 PPL: dense 20.56, TTM-72 30.85 (61% of params), SVD-50 55.46 (62%) (Table 5). Dense was trained on WebText, the others on OpenWebText. — [arXiv 2306.02697](https://arxiv.org/abs/2306.02697)
- CoMERA, CodeBERT-large: 357M -> 84M (4.23x), final MLM loss 0.40 vs 0.28, 1.9-2.3x faster on one RTX 3090. The authors say it is still slower than standard pre-training on massive GPUs (Section 5.4). — [arXiv 2405.14377](https://arxiv.org/abs/2405.14377)
- CoMERA, BERT-large on Wikipedia: 336M -> 125M (2.69x), loss 1.45 vs 1.26; SST-2 92.10 vs 91.74, SQuAD F1 88.76 vs 90.68 (Appendix A.10). — [arXiv 2405.14377](https://arxiv.org/abs/2405.14377)
- CoMERA, six-encoder transformer on MNLI: 80x total compression, 61.5% vs 62.2% accuracy (Table 1). — [arXiv 2405.14377](https://arxiv.org/abs/2405.14377)
- FPGA training (Zheng Zhang group): 36.7-93.5 MB transformers on ATIS on an Alveo U50; 30-51x memory reduction vs uncompressed training on an RTX 3090 [abstract]. — [arXiv 2501.06663](https://arxiv.org/abs/2501.06663)
- Block Tensor-Train (ICML 2024): BTT GPT-2 beats dense per unit of compute, but the two are similar once language-model-head compute is excluded (Section 5.3). — [arXiv 2406.06248](https://arxiv.org/abs/2406.06248)
- Structured-matrix search (NeurIPS 2024): low parameter sharing and full rank predict better scaling laws. BTT-MoE reaches a 5.3x compute multiplier vs 4.1x for standard MoE (GPT-2, E=16). — [arXiv 2410.02117](https://arxiv.org/abs/2410.02117)
- MPO PicoGPT (~1M params, Tiny Shakespeare): 5.3x with accuracy 51.6% vs 52.8% (Table 4). — [arXiv 2603.28534](https://arxiv.org/abs/2603.28534)

### Inferences
- The two TTM-vs-low-rank results conflict (GPT-TTM: TTM wins; the 2026 test: low-rank wins). The 2026 test has three seeds and one dataset, so it deserves more weight.
- The BTT line optimises loss per FLOP, not per parameter. It argues against heavy parameter sharing, which is what TT compression relies on.

### Gaps
- No scaling law of loss vs parameters for TN-trained LMs above GPT-2 scale was found.

## Q6. Hybrids: sparse, quantized, residual, activation-weighted

### Takeaway
Hybrids are where TN helps. A sparse part and an activation metric each matter more than the choice of TN. TN + quantization is thinly tested.

### Cited Findings
- TT + sparse: Saten (Q2), 13.37 vs 1813.55 for TT alone after LoRA. — [arXiv 2505.14871](https://arxiv.org/abs/2505.14871)
- TT + tiny exact sparse set (fraction 5e-7 to 1e-6): clearly helps GPT-J, almost no effect on LLaMA-2 7B (Appendix B.6). — [arXiv 2606.03465](https://arxiv.org/abs/2606.03465)
- Sparse Tucker core: replacing it with a dense core at ρ=0.6 raises PPL 17-77% (FTC Table 3). A 2:4 pattern costs only 0.3-2.0% at ρ=0.6-0.4, and 11-366% at ρ=0.2 (Table 17). — [arXiv 2610.00717](https://arxiv.org/abs/2610.00717)
- Removing activation whitening from FTC at ρ=0.2 raises PPL 80% (Mistral), 97% (Llama-3), 202% (Qwen3-8B) (Table 3). — [arXiv 2610.00717](https://arxiv.org/abs/2610.00717)
- Diagonal activation scaling closes 12-35% of the dense-to-vanilla-TN PPL gap under single-operator replacement (AWT abstract). — [arXiv 2610.10085](https://arxiv.org/abs/2610.10085)
- TD-MoE + 8-bit NF4 on Mixtral at 20%: average PPL 9.81 -> 9.70 (Table 4). — [TD-MoE PDF](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
- Tensor-compressed + INT4 BERT-base (rank 30): 88x smaller, MNLI 83.4 -> 77.4. BinaryBERT at 26x gets 84.2 in the same table (Table 4). — [arXiv 2306.01076](https://arxiv.org/abs/2306.01076)
- EinSort: sorting indices before tensorizing lowers effective rank, but the permutation costs ~1.4 bits per weight in its setting. Its perplexity results are for KV cache, not weights (Section 3). — [arXiv 2606.08565](https://arxiv.org/abs/2606.08565)

### Inferences
- The unexplored combination is TN cores at 4-bit or lower vs direct low-bit quantization at equal BITS. Zagitov's result makes this the decisive test for any new project.

### Gaps
- No paper quantizing TN cores of a >=7B LLM to <=4 bits **with a matched-bits baseline** was found.
- Added 2026-12-28 after a targeted search: INT4 TT cores on a 7B LLM do exist. LLaMA2-7B, rank 16, 19 of 32 blocks, 1.60x for the whole network on top of INT4, C4 PPL +2.62; ChatGLM3-6B, 15 blocks, 1.94x, C-Eval -4.21 (Table I, Section V-B). No 2-3 bit quantizer is compared. — [arXiv 2501.19135](https://arxiv.org/abs/2501.19135)
- KV cache only: JoLT (partial Tucker + rotated low-bit residual, joint byte budget), Mistral-7B PPL 6.76 -> 6.76 at 3x, 7.14 at 4x; TurboQuant 6.78 at 3.82x, KIVI 6.88 at 4.20x (Table 2). — [arXiv 2607.12550](https://arxiv.org/abs/2607.12550)
- ITERA-LLM's "iterative tensor decomposition" is matrix SVD plus quantization, so it is not TN evidence. — [arXiv 2505.08981](https://arxiv.org/abs/2505.08981)

## Q7. Negative results and critical studies

### Takeaway
Negative evidence is now substantial and mostly from 2026. No study was found showing plain TT/MPO beating activation-aware SVD at matched budget on a >=7B model. (Dense Tucker does beat SVD-LLM at ρ=0.2 in FTC, but not Seq-SVD unless activation-weighted.)

### Cited Findings
- Zagitov et al.: tensor formats fail to beat matrix counterparts at matched compression, and simple RTN quantization dominates both. — [arXiv 2606.03465](https://arxiv.org/abs/2606.03465)
- Lu (pre-registered): balanced two-site MPO regrouping makes spectra FLATTER. Rank for 98% energy is 3804 vs 3713 (Mistral-7B, layer 16 up_proj) and 3764 vs 3668 (Qwen3-8B, layer 18). The author concludes plain SVD dominates the MPO at every budget. — [arXiv 2609.34292](https://arxiv.org/abs/2609.34292)
- AWT's authors concede SVD is stronger than their TT/TTN pipeline. — [arXiv 2610.10085](https://arxiv.org/abs/2610.10085)
- Saten: many pretrained LLM layers may lack low-rank structure, and direct TT can cause a huge accuracy drop. — [arXiv 2505.14871](https://arxiv.org/abs/2505.14871)
- LowRankArena audits five SVD methods and finds rankings shift with backbone and ratio, multiple-choice accuracy hides PPL damage, and speedups are often limited **[abstract]**. — [arXiv 2608.26389](https://arxiv.org/abs/2608.26389)

### Inferences
- Lu's test covers one matrix per model and one balanced split. The work was run by an autonomous research agent under one author, so it is supporting evidence, not decisive.
- The common root is reshape arbitrariness: weight indices have no natural 1D order. Positive results use modes that exist physically (head, Q/K/V, expert).
- Any new paper needs activation-aware SVD at equal parameters, plus quantization at equal bits, plus generation tasks such as GSM8K.

### Gaps
- OpenReview reviews could not be read: the API demanded an interactive challenge, which was not bypassed. Only the venue label "ICLR 2026 Poster" was confirmed for LeSTD. No list of rejected TN submissions was obtained.

## Q8. What is new in 2026

### Takeaway
2026 moved the field from "TN compresses LLMs" claims to controlled tests. The surviving ideas are structure-aligned modes, activation metrics, sparse cores and block-term sharing across experts.

### Cited Findings
- Feb: [Minima](https://arxiv.org/abs/2602.01613). Mar: [MPO PicoGPT](https://arxiv.org/abs/2603.28534). ICLR: [TD-MoE](https://www.iclr.cc/virtual/2026/poster/10010804), [LeSTD](https://iclr.cc/virtual/2026/poster/10011895).
- May-Jun: [cross-layer limits](https://arxiv.org/abs/2605.30836), [Rethinking TD](https://arxiv.org/abs/2606.03465), [EinSort](https://arxiv.org/abs/2606.08565).
- Aug-Sep: [survey with from-scratch benchmark](https://arxiv.org/abs/2608.30505), [BTExperts](https://arxiv.org/abs/2608.07814), [pre-registered negatives](https://arxiv.org/abs/2609.34292), [FTC](https://arxiv.org/abs/2610.00717).
- Oct-Dec: [SLBF](https://arxiv.org/abs/2610.09342), [AWT](https://arxiv.org/abs/2610.10085), [GS-MoE](https://arxiv.org/abs/2610.32009), [QuatTucker](https://arxiv.org/abs/2611.33983), [AdaWhiten](https://arxiv.org/abs/2612.28368), [AMPO](https://arxiv.org/abs/2612.30995).

### Inferences
- Open and defensible directions: (1) FTC-style tensorization extended to FFN, where most parameters are; (2) block-term or tree structure across experts with activation weighting; (3) TN + low-bit at equal bits; (4) Kronecker-sum or BTT forms, which keep full matrix rank, tested post-training on >=7B models.
- Crowded or weak: plain TT-SVD/MPO of single matrices, row-wise MPS embeddings, expert-mode Tucker truncation.

### Gaps
- arXiv API sweeps were cut short by rate limiting (HTTP 429). Cross-layer, embedding, MERA/PEPS, "quantum-inspired" and CompactifAI-citation sweeps never ran and were replaced by web searches. One late combined sweep did run, but its 80 newest hits (28 Sep - 24 Dec 2026) were mostly off-topic and were screened by title only. It surfaced QuatTucker, which every earlier search had missed, so other papers may be missing too.
- SVD baselines keep improving: Complete-SVD (Nov 2026) reports the lowest C4 and PTB perplexity among output-aware SVD methods at matched settings **[abstract]**. No TN paper found compares against it. — [arXiv 2611.26059](https://arxiv.org/abs/2611.26059)
- No Kronecker weight compression of a >=1B LLM was found (one web search).
- No hierarchical-Tucker or MERA result on LLM weights was found beyond AWT's tree TN.

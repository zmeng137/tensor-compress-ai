# The bar to beat: quality-vs-size frontier of mainstream LLM compression (as of 27 Dec 2026)

Reading conventions used in every section:

- **b_eff = effective bits per original parameter = 16 × (bytes kept) / (bytes of the FP16/BF16 original).** Low-rank or pruning at keep ratio r with FP16 factors: b_eff = 16·r. Quantization: the nominal bit-width. Low rank + quantization: 16 × reported GB / 13.5 GB for LLaMA-7B, otherwise q·r.
- Nominal bit-widths leave out group scales and unquantized embeddings. With group size 128, a "4-bit" model is really 4.16 bits per linear-layer weight and "3-bit" is 3.15 ([TileWeaver Table 16](https://arxiv.org/abs/2612.10995)). This does not change any conclusion below.
- **"Keep ratio" and "compression ratio" are used in opposite senses across papers.** Here "20% removed" always means b_eff 12.8.
- **Perplexity (PPL) is WikiText-2 unless stated, and is comparable only within one evaluation context length.** FP16 baselines: LLaMA-1-7B 5.68 (ctx 2048); Llama-2-7B 5.47 (ctx 2048) or 5.12 (ctx 4096); Llama-3-8B about 6.1-6.2 (ctx 2048) or 5.54 (ctx 8192). Compare the before→after change, never the absolute number, across blocks.
- "Self-reported" = measured by the authors of the winning method. "Audit" = measured by a third party.
- Numbers were read in the cited paper or page. Anything known only second-hand or from an abstract is marked.

## 1. How good are matrix low-rank methods (FWSVD, ASVD, SVD-LLM and successors)?

### Takeaway
The best training-free low-rank methods of 2026 are far better than SVD-LLM, but removing only 20% of the bytes still costs a modern 8B model roughly 25-55% in perplexity or about 6 MMLU points. Around 40-50% removal, most of them break down on Llama-3 and Qwen3.

### Cited Findings

**First generation (LLaMA-1-7B, ctx 2048, FP16 PPL 5.68)**
- SVD-LLM Table 1, 20% / 40% / 60% / 80% removed: 7.94 / 13.73 / 66.62 / 1349 without fine-tuning, and 7.73 / 9.27 / 15.00 / 31.79 with a sequential LoRA update on Alpaca-50K. At 20%, plain SVD gives 20061, FWSVD 1727 and ASVD 11.14 (FWSVD known only through this table). Calibration used 256 WikiText-2 samples; C4 is much worse (40% removed, no fine-tuning: 75.42). [SVD-LLM](https://arxiv.org/abs/2403.07378)
- SVD-LLM V2 Table 2, 20% removed: LLaMA-7B 5.68→7.12; Llama-3-8B 6.14→8.01 (SVD-LLM 11.82, ASVD 17.55), GSM8K 0.45→0.40. [SVD-LLM V2](https://arxiv.org/abs/2503.12340)
- ASVD Table 1, Llama-2-7B, PPL / 0-shot MMLU: full 5.47 / 34.86; 10% removed 5.93 / 32.58; 15% 6.74 / 31.57; 20% 8.91 / 28.15; 25% 18.97 / 25.97. [ASVD](https://arxiv.org/abs/2312.05821)
- Basis Sharing (cross-layer shared bases) Table 1, LLaMA-7B, 20/30/40/50% removed: 7.74 / 9.25 / 12.39 / 19.99. [Basis Sharing](https://arxiv.org/abs/2410.03765)
- MoDeGPT Table 3, Llama-2-7B, baseline 5.12, 20/30/40/50% removed: 6.16 / 7.51 / 8.41 / 11.88. Same table, SliceGPT: 7.68 / 10.47 / 15.19 / 24.82. [MoDeGPT](https://arxiv.org/abs/2408.09632)
- SliceGPT's own Table 1 (ctx 2048), 20/25/30% removed: Llama-2-7B 5.47→6.64 / 7.24 / 8.12; 70B 3.32→4.25 / 4.60 / 5.05. [SliceGPT](https://arxiv.org/abs/2401.15024)
- SoLA (AAAI'25; the correct ID is 2604.03258), Tables 2-3, baseline PPL 5.11 / 3.12, at 20% / 30% removed: Llama-2-7B PPL 6.52 / 7.81, 5-shot MMLU 45.7→34.1 / 27.7; Llama-2-70B PPL 4.06 / 4.44, MMLU 68.8→62.4 / 57.0. SVD-LLM in the same tables: 7B MMLU 26.8 / 25.5; 70B 52.1 / 44.5. [SoLA](https://arxiv.org/abs/2604.03258)

**Dobi-SVD: the headline ratio includes hidden 8-bit quantization**
- LLaMA-7B at stated ratio 0.8 / 0.6 / 0.4: 6.08 / 8.12 / 9.95 with "remapping", but 8.54 / 13.54 / 46.18 without it. Remapping stores part of the factors at 8 bits, so the ratio is a byte ratio, not a rank ratio. MMLU for Llama-3.1-8B: 63.3→60.1 / 50.1 / 28.2. [Dobi-SVD Tables 2, 6](https://arxiv.org/abs/2502.02723)

**2026 methods (self-reported)**
- AA-SVD Tables 1-2, keep 0.8 / 0.6 / 0.4, no remapping: LLaMA-7B 6.89 / 8.35 / 13.67; Llama-3-8B 6.24→9.58 / 13.66 / 32.23; Qwen-2.5-7B 6.84→8.53 / 11.00 / 15.67. SVD-LLM on Llama-3-8B: 14.16 / 76.31 / 649. [AA-SVD](https://arxiv.org/abs/2604.02119)
- ROCKET Table 1, Qwen3-8B (PPL 12, MMLU 73.0), 20/30/40/50% removed: PPL 15 / 18 / 24 / 35, MMLU 67.2 / 62.3 / 52.3 / 37.9. SVD-LLM MMLU: 54.7 / 44.8 / 29.1 / 24.0. [ROCKET](https://arxiv.org/abs/2602.11008)
- AIR, 40% removed: LLaMA-7B 11.27, Llama-2-7B 14.47, Llama-3-8B 67.95. [AIR](https://arxiv.org/abs/2606.19993)

**Independent audit: LowRankArena (Aug 2026), one harness, uniform precision, no recovery training**

| Model (dense PPL / MCQ avg) | Method | 20% removed: PPL / MCQ | 40% removed: PPL / MCQ |
|---|---|---|---|
| Llama-3.1-8B (6.24 / .716) | SVD-LLM v1 | 14.83 / .516 | 199.8 / .360 |
| | Basis Sharing | 15.61 / .561 | 82.96 / .396 |
| | MoDeGPT | 9.01 / .590 | 24.50 / .504 |
| | Dobi-SVD | 556.6 / .355 | 987.5 / .349 |
| | ASVD | 2011 / .353 | 22685 / .351 |
| Qwen3-8B-Base (7.00 / .704) | SVD-LLM v1 | 11.08 / .595 | 20.44 / .425 |
| | Basis Sharing | 11.05 / .588 | 18.59 / .469 |
| | MoDeGPT | 10.34 / .597 | 18.40 / .457 |
| | Dobi-SVD | 51.21 / .400 | 107.6 / .386 |
| | ASVD | 11.88 / .641 | 1359 / .375 |

- On Qwen3-8B-Base at 20% removed, MMLU-Math falls from .729 to between .264 and .460, depending on the method. The authors report that rankings change with backbone, and that SVD methods do not clearly beat structured pruning. All five codebases failed to scale to 70B on one H200. Their literature audit found weak baselines in 17 of 76 reviews and budget mismatches in 13 of 76. The study explicitly excludes quantization. [LowRankArena Table 1](https://arxiv.org/abs/2608.26389)

**Low rank with heavy retraining is a different regime**
- ESPACE (NVIDIA) projects activations and then retrains on 200B tokens. WikiText-103 PPL, Llama2-7B: 5.06→5.07 at 21% removed and 5.67 at 50%; average accuracy 65.6→65.0 / 60.4. [ESPACE](https://arxiv.org/abs/2410.05437)

### Inferences
- The realistic low-rank baseline for a new paper is AA-SVD, ROCKET or MoDeGPT, not SVD-LLM v1. Beating SVD-LLM alone is no longer evidence of anything.
- Dobi-SVD's strong own-paper results and its collapse on Llama-3.1-8B in the audit suggest a reproducibility or tuning problem, so its numbers should be used with care.

### Gaps
- Found but tables not read: IO-SVD (2605.15626), GRACE-SVD (EMNLP Findings 2026), SVD-Surgeon (2606.23568), SigmaScale (2606.07098), DictLLM (2611.08082), FermiGrad-SVD (2512.03062), ACIP (2502.01717), FLAT-LLM (2505.23966), A3 (2505.12942). One of them could be better than AA-SVD or ROCKET.
- FWSVD was not checked in its own paper.

## 2. What does quantization cost at 4, 3 and 2 bits, and how does low rank compare at equal bytes?

### Takeaway
At equal bytes there is no contest. Plain 4-bit quantization removes about 75% of the bytes with less damage than the best low-rank methods cause by removing 20%, and good 2-bit quantization (87% removed) still usually beats low rank at 20% removed.

### Cited Findings

#### The cleanest same-model comparisons
1. **Qwen3-8B, one paper, one harness** (PPL 9.72, 5-task accuracy 71.64). GPTQ 4-bit (4.16 b): **10.09 / 70.05**. SVD-LLM at 12.8 b: **27.78 / 60.12**. COMPOT, a sparse-dictionary factorization, at 12.8 b: 13.14 / 67.82. GPTQ 3-bit (3.15 b): 11.47 / 66.06. [TileWeaver Tables 1, 13, 16](https://arxiv.org/abs/2612.10995)
2. **5-shot MMLU, one paper.** Llama-3.1-8B, 65.6 at FP16: AWQ 4-bit 63.0, GPTQ 4-bit 61.5; at 13.6 b (15% removed, FP16) SVD-LLM 28.4 (41.5 with fine-tuning), MoDeGPT 59.5. Qwen-2.5-7B, 74.2: AWQ 4-bit 72.5; SVD-LLM 49.9 (61.1 with fine-tuning), MoDeGPT 23.1. [UniQL Table 12](https://arxiv.org/abs/2512.03383)
3. **5-shot MMLU, two papers with near-identical baselines.** 2-bit AQLM / QuIP# with light end-to-end tuning: Llama-2-7B 45.9→38.5 / 36.8, 13B 55.2→48.8 / 50.0, 70B 68.8→65.3 / 65.3 ([AQLM Table 15](https://arxiv.org/abs/2401.06118)). SoLA at **12.8 b**: 45.7→34.1, 55.4→46.1, 68.8→62.4 ([SoLA Table 2](https://arxiv.org/abs/2604.03258)). Two bits beat 12.8 bits at all three sizes.

#### Quantization frontier by bit-width
- **QTIP** (trellis codes, light fine-tuning), 4 / 3 / 2 bits: Llama-2-7B (ctx 4096) 5.12→5.17 / 5.28 / 5.86; Llama-2-70B 3.12→3.16 / 3.26 / 3.70; Llama-3-8B (ctx 8192) 5.54→5.67 / 6.01 / 7.33; Llama-3.1-405B-Inst 1.70→1.79 / 2.05 / 3.29. [QTIP Tables 5, 7, 8](https://arxiv.org/abs/2406.11235)
- **PV-Tuning**: Llama-2-7B 2.02 b 5.84 (accuracy 64.80→61.35), 1.02 b 8.28; Llama-3-8B 2.01 b 6.99, 1.01 b 11.17. The authors state that "a 2-bit 13B model outperforms any 7B quantization". [PV-Tuning Table 2](https://arxiv.org/abs/2405.14852)
- **AWQ** (g128, ctx 2048), INT4 / INT3: Llama-2-7B 5.47→5.60 / 6.24; 13B 4.88→4.97 / 5.32; 70B 3.32→3.41 / 3.74; LLaMA-7B 5.68→5.78 / 6.35. [AWQ Table 4](https://arxiv.org/abs/2306.00978)
- **SpinQuant** W4A8 (weights and activations): Llama-2-7B 5.5→5.7; Llama-3-8B 6.1→6.5; W4A4: 5.9 and 7.1. [SpinQuant Table 1](https://arxiv.org/abs/2405.16406)
- **Qwen3 study**, g128, WikiText-2 PPL / MMLU: Qwen3-8B 9.71 / 74.7→GPTQ-4 9.96 / 73.4, AWQ-4 11.3 / 69.3, AWQ-3 27.5 / 33.2, GPTQ-2 52.1 / 25.0. Qwen3-32B 7.61 / 81.2→GPTQ-4 7.86 / 80.6. [Qwen3 quantization Table 4](https://arxiv.org/abs/2505.02214)
- **Scalar 2-bit without training destroys knowledge.** D²Quant (2026), MMLU: Llama-3.1-8B 63.32→28.85; Qwen3-8B 72.96→49.94; Llama-3.1-70B 75.31→40.46. [D²Quant](https://arxiv.org/abs/2602.02546)
- **Vector codes and QAT fix most of it on commonsense tasks.** LC-QAT Table 1, Qwen3-8B at 2 bits (PPL 9.72, 6-task avg 74.12): QTIP **10.39 / 72.04**, PV-Tuning 10.65 / 70.99, LC-QAT 10.23 / 72.18, GPTQ 4.68e4. Table 2, Llama-3-8B at 2 bits (6.2 / 76.12): ParetoQ, 30B training tokens, 8.00 / 72.07; LC-QAT, 4B tokens, 9.38 / 73.42. But MMLU still drops 55.26→45.92 (Table 12; the table does not name the model). [LC-QAT](https://arxiv.org/abs/2606.10531)
- **Large neutral evaluation** (>500k evaluations, vLLM): 8-bit FP is "effectively lossless"; INT4 weights recover 98.7-99.98% on Open LLM Leaderboard V1 and 96.1-98.9% on V2 for Llama-3.1 8B-405B. MMLU 68.3→66.9 (8B) and 83.8→83.6 (70B). [Kurtic et al.](https://arxiv.org/abs/2411.02355)

#### At or below 1 bit
- LittleBit (QAT on binary SVD factors), Llama-2-7B, 5.47→1.0 b 9.08, 0.55 b 10.47, 0.3 b 12.00, 0.1 b 15.92; Llama-3-8B 6.10→16.30 at 1.0 b and 26.11 at 0.1 b. At 1.0 b it loses to BinaryMoS (7.74) and OneBit (8.36). [LittleBit](https://arxiv.org/abs/2506.13771)
- NanoQuant (post-training, low-rank binary), Llama-2-7B: 1 b 10.34, 0.55 b 16.66; at 2.0 b 6.52 versus QTIP 6.29. Qwen3-8B at 1 b: 7.00→12.47, accuracy 71.22→48.94. [NanoQuant](https://arxiv.org/abs/2602.06694)

#### MASTER TABLE (normalised to effective bits per original parameter)

b_eff is computed as stated at the top. "FT" = any weight training beyond closed-form or calibration fitting. Rows within a block share the model and the FP16 baseline shown; blocks do not compare with each other. Sources are linked per row.

**Block A. LLaMA-1-7B, WikiText-2, ctx 2048, FP16 = 5.68 (16 b, 13.5 GB)**

| b_eff | Method | FT | PPL after | Source |
|---|---|---|---|---|
| 12.8 | AA-SVD | no | 6.89 | [T1](https://arxiv.org/abs/2604.02119) |
| 12.8 | SVD-LLM V2 | no | 7.12 | [T2](https://arxiv.org/abs/2503.12340) |
| 12.8 | SVD-LLM | no / LoRA | 7.94 / 7.73 | [T1](https://arxiv.org/abs/2403.07378) |
| 9.6 | AA-SVD | no | 8.35 | [T1](https://arxiv.org/abs/2604.02119) |
| 9.6 | SVD-LLM | LoRA | 9.27 | [T1](https://arxiv.org/abs/2403.07378) |
| 6.4 | AA-SVD | no | 13.67 | [T1](https://arxiv.org/abs/2604.02119) |
| 6.4 | ZS-SVD, rank truncation only | no | 45.17 | [T8](https://arxiv.org/abs/2602.02848) |
| 6.4 | ZS-SVD, 20% rank removed + 8-bit factors | no | **6.73** | [T8](https://arxiv.org/abs/2602.02848) |
| 4 | QTIP | light | **5.72** | [T5](https://arxiv.org/abs/2406.11235) |
| 4 | AWQ g128 | no | 5.78 | [T4](https://arxiv.org/abs/2306.00978) |
| 3.3 | Dobi 0.8 + GPTQ-4 (2.8 GB) † | yes | 7.01 | [T22](https://arxiv.org/abs/2502.02723) |
| 3.3 | SVD-LLM V2 30% + GPTQ-4 (2.8 GB) | no | 9.97 | [T7](https://arxiv.org/abs/2503.12340) |
| 3.3 | AIR 60% kept + GPTQ-4 (20.6% of memory) | no | 11.99 | [T6](https://arxiv.org/abs/2606.19993) |
| 3 | QTIP | light | **5.85** | [T5](https://arxiv.org/abs/2406.11235) |
| 3 | AWQ g128 / GPTQ g128 | no | 6.35 / 6.61 | [AWQ T4](https://arxiv.org/abs/2306.00978), [GPTQ README](https://github.com/IST-DASLab/gptq) |
| 2.8 | Dobi 0.6 + GPTQ-4 (2.4 GB) † | yes | 9.97 | [T22](https://arxiv.org/abs/2502.02723) |
| 2 | QTIP / QuIP# | light | **6.52** / 6.86 | [T5](https://arxiv.org/abs/2406.11235) |
| 1.8 | SVD-LLM V2 + 2-bit (1.5 GB) | no | 14.73 | [T8](https://arxiv.org/abs/2503.12340) |
| 1.5 | SVD-LLM 40% + QuIP# 2-bit (1.3 GB; nominal 1.2) | LoRA | 9.83 | [T8](https://arxiv.org/abs/2403.07378) |

† The text of Dobi Table 22 says Llama-2-7B, but its 3-bit GPTQ value (8.07) equals the LLaMA-1-7B value in the GPTQ README. Model identity is ambiguous. Table 9 of the same paper lists the 7.01 result at 3.1 GB (3.7 b) instead of 2.8 GB.

**Block B. Llama-2-7B**

| b_eff | Method | FT | PPL before→after | Context | Source |
|---|---|---|---|---|---|
| 12.8 | SliceGPT | no | 5.47→6.64 | 2048 | [T1](https://arxiv.org/abs/2401.15024) |
| 12.8 | AA-SVD | no | 5.47→6.84 | 2048 | [T2](https://arxiv.org/abs/2604.02119) |
| 12.8 | MoDeGPT | no | 5.12→6.16 | ~4096 | [T3](https://arxiv.org/abs/2408.09632) |
| 12.8 | SoLA | no | 5.11→6.52 | ~4096 | [T3](https://arxiv.org/abs/2604.03258) |
| 9 | Wanda 50% unstructured + 1-bit mask | no | 5.12→6.42 | ~4096 | [T3](https://arxiv.org/abs/2306.11695) |
| 8 | MoDeGPT | no | 5.12→11.88 | ~4096 | [T3](https://arxiv.org/abs/2408.09632) |
| 8 | ESPACE 50% (WikiText-103) | 200B tokens | 5.06→5.67 | n/a | [paper](https://arxiv.org/abs/2410.05437) |
| 4 | AWQ g128 | no | 5.47→5.60 | 2048 | [T4](https://arxiv.org/abs/2306.00978) |
| 4 / 3 / 2 | QTIP | light | 5.12→5.17 / 5.28 / **5.86** | 4096 | [T5](https://arxiv.org/abs/2406.11235) |
| 2.4 | CALDERA (2-bit + low rank) | yes | 5.12→5.84 | 4096 | [T3](https://arxiv.org/abs/2405.18886) |
| 2.02 / 1.02 | PV-Tuning | yes | 5.12→5.84 / 8.28 | 4096 | [T2](https://arxiv.org/abs/2405.14852) |
| 1.0 / 0.55 / 0.1 | LittleBit | QAT | 5.47→9.08 / 10.47 / 15.92 | 2048 | [paper](https://arxiv.org/abs/2506.13771) |

**Block C. Llama-3-8B and Llama-3.1-8B**

| b_eff | Method | FT | Metric before→after | Source |
|---|---|---|---|---|
| 13.6 | SVD-LLM | no / yes | MMLU 65.6→28.4 / 41.5 | [UniQL T12](https://arxiv.org/abs/2512.03383) |
| 13.6 | MoDeGPT | no | MMLU 65.6→59.5 | [UniQL T12](https://arxiv.org/abs/2512.03383) |
| 12.8 | SVD-LLM V2 | no | PPL 6.14→8.01 | [T2](https://arxiv.org/abs/2503.12340) |
| 12.8 | AA-SVD | no | PPL 6.24→9.58 | [T2](https://arxiv.org/abs/2604.02119) |
| 12.8 | MoDeGPT (audit) | no | PPL 6.24→9.01 | [LowRankArena T1](https://arxiv.org/abs/2608.26389) |
| 9.6 | AA-SVD / MoDeGPT (audit) | no | PPL 6.24→13.66 / 24.50 | [AA-SVD](https://arxiv.org/abs/2604.02119), [audit](https://arxiv.org/abs/2608.26389) |
| 4 | AWQ | no | MMLU 65.6→**63.0** | [UniQL T12](https://arxiv.org/abs/2512.03383) |
| 4 | GPTQ g128 | no | PPL 6.1→**6.5** | [Llama-3 study](https://arxiv.org/abs/2404.14047) |
| 3 | AWQ g128 | no | PPL 6.1→8.2 | [Llama-3 study](https://arxiv.org/abs/2404.14047) |
| 4 / 3 / 2 | QTIP (ctx 8192) | light | PPL 5.54→5.67 / 6.01 / **7.33** | [T7](https://arxiv.org/abs/2406.11235) |
| 2.4 | CALDERA (ctx 8192) | yes | PPL 5.54→7.34 | [T4](https://arxiv.org/abs/2405.18886) |
| 2 | D²Quant scalar | no | PPL 6.24→11.54; MMLU 63.3→28.9 | [paper](https://arxiv.org/abs/2602.02546) |
| 2 | ParetoQ | 30B tokens | PPL 6.2→8.00 | [LC-QAT T2](https://arxiv.org/abs/2606.10531) |

**Block D. Qwen3-8B, WikiText-2, ctx 2048, FP16 = 9.72 PPL / 71.64 accuracy (5 tasks)**

| b_eff | Method | FT | PPL | Acc. | Source |
|---|---|---|---|---|---|
| 12.8 | SVD-LLM | no | 27.78 | 60.12 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 12.8 | COMPOT | no | 13.14 | 67.82 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 12.8 | TileWeaver | no | 10.09 | 71.09 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 8 | SVD-LLM | no | 970.7 | 37.08 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 8 | COMPOT | no | 109.8 | 44.62 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 8 | TileWeaver | no | 11.28 | 67.91 | [TW T13](https://arxiv.org/abs/2612.10995) |
| 4.16 | GPTQ / AWQ | no | **10.09** / 10.14 | 70.05 / 69.97 | [TW T16](https://arxiv.org/abs/2612.10995) |
| 3.15 | GPTQ / AWQ | no | 11.47 / 11.84 | 66.06 / 65.54 | [TW T16](https://arxiv.org/abs/2612.10995) |
| 2.83 | TileWeaver (generated pool) + 4-bit | no | 11.26 | 68.50 | [TW T16](https://arxiv.org/abs/2612.10995) |
| 2.31 | AQLM | light | 13.27 | 65.61 | [TW T16](https://arxiv.org/abs/2612.10995) |
| 2.15 | GPTQ | no | 146.1 | 36.27 | [TW T16](https://arxiv.org/abs/2612.10995) |
| 2 | QTIP (different paper, same FP16 PPL, 6-task avg from 74.12) | light | **10.39** | 72.04 | [LC-QAT T1](https://arxiv.org/abs/2606.10531) |

(In block D, bits for the quantized rows count linear-layer weights only.)

**Block E. MoE models**

| b_eff | Method | FT | Metric before→after | Source |
|---|---|---|---|---|
| 8 | REAP, 50% of experts, Qwen3-30B-A3B | no | Eval+ 81.4→78.0 | [REAP TA5](https://arxiv.org/abs/2510.13999) |
| 4 | AWQ 4-bit | no | Eval+ 81.4→**80.5** | [REAP TA5](https://arxiv.org/abs/2510.13999) |
| 2 | AWQ 4-bit + 50% of experts | no | Eval+ 81.4→77.6 | [REAP TA5](https://arxiv.org/abs/2510.13999) |
| 2 | AWQ 2-bit ‡ | no | Eval+ 81.4→28.6 | [REAP TA5](https://arxiv.org/abs/2510.13999) |
| 4.70→2.57 | IQ2_XXS + GPTQ + 500 QAD steps, DeepSeek-V4-Flash | yes | 91.47% mean recovery vs the 4-bit release | [NVIDIA, 15 Dec 2026](https://nvidia.github.io/Model-Optimizer/announcements/20261215-deepseek-v4-flash-iq2-qad.html) |

‡ The table lists this row with 64 experts, but the surrounding text describes it as quantization alone. Probably a typo in the paper.

### Inferences
- **A new method must be placed at 2-4 b_eff to be interesting.** Results at 8-13 b_eff, where almost all low-rank papers report, are dominated by off-the-shelf 4-bit quantization.
- Target numbers at PPL level: about +1% at 4 bits, +3% at 3 bits and +14% at 2 bits on Llama-2-7B (QTIP); +2%, +8% and +32% on Llama-3-8B.
- Why this happens (own argument, not from a source): for a Gaussian source at b bits, relative error falls as 2^(-2b), about 0.4% at 4 bits. Rank truncation must discard a tail holding under 0.4% of the energy to match, while keeping only 25% of the parameters at FP16. In reverse water-filling terms, truncation is the "zero bits for this component" branch. It pays only for components whose variance is below the distortion level, which matters around or below 1 bit. That agrees with low rank becoming competitive only in the LittleBit / NanoQuant regime.
- TileWeaver (weight-tile sharing, Dec 2026) is the new strongest bytes-only structural baseline. It is a dictionary method, so it is conceptually near TN parameter sharing, but it saves memory and not FLOPs.

### Gaps
- No paper was found that runs the best 2026 low-rank method against QTIP or AQLM at matched bytes in one harness. TileWeaver Tables 1 + 16 come closest.
- 2-bit results on Qwen3-8B disagree across papers (AQLM 13.27 in TileWeaver versus 18.26 in LC-QAT). Different checkpoints are likely.
- The Dettmers k-bit scaling paper (2212.09720) was located but not read.

## 3. Low rank combined with quantization: do the gains add up?

### Takeaway
Quantizing low-rank factors to 8 or even 4 bits costs little, so the two can be stacked. But at a fixed byte budget, spending bits beats cutting rank, and published "combination wins" rely on weak quantization baselines.

### Cited Findings
- **The best-known claim fails against a proper baseline.** SVD-LLM V2 Table 7 at 2.8 GB on LLaMA-7B: GPTQ 3-bit 16.28, SVD-LLM V2 alone 119, V2 + GPTQ 4-bit 9.97 ([source](https://arxiv.org/abs/2503.12340)). The GPTQ authors report 8.07 for 3-bit without grouping and **6.61** with group size 128 on the same model ([GPTQ README](https://github.com/IST-DASLab/gptq)). AWQ 3-bit gives 6.35 ([AWQ](https://arxiv.org/abs/2306.00978)).
- **Trading rank for bits wins.** ZS-SVD Table 8, LLaMA-7B at the same 6.4 b_eff: rank truncation only 45.17; truncation with remapping 9.25; 20% rank removal + 8-bit 6.73. [ZS-SVD](https://arxiv.org/abs/2602.02848)
- **Quantizing factors is nearly free down to 4 bits.** AIR at 60% kept: FP16 11.27, 8-bit 11.27, 4-bit 11.99, 2-bit 17154 ([AIR Table 6](https://arxiv.org/abs/2606.19993)). ROCKET on Llama-3-8B, 20% removed: 66.8 accuracy / 11.04 PPL before INT8 and 66.6 / 11.04 after ([ROCKET Table 21](https://arxiv.org/abs/2602.11008)).
- **ASVD + quantization** is close to additive, with the penalty growing at lower ratio: Llama-2-7B at ratio 0.85, FP16 6.74, INT8 6.51, INT4 7.18-7.43 (NF4 / AWQ column order ambiguous). [ASVD Table 4](https://arxiv.org/abs/2312.05821)
- **Fine-tuned combination on MMLU**: Llama-3.1-8B, SVD-LLM 15% + fine-tuning + 4-bit gives 34.8, against 63.0 for AWQ 4-bit alone. [UniQL Table 12](https://arxiv.org/abs/2512.03383)
- **Low rank as a correction on top of quantization works better.** CALDERA, W ≈ Q(2-bit) + LR, Llama-2-7B (5.12), no fine-tuning: QuIP# 2 b 8.23; CALDERA 2.4 b, rank 256, 4-bit factors 6.19. With 16-bit factors at the same 2.4 b only rank 64 fits: 7.36. After fine-tuning, 5.84 at 2.4 b ([CALDERA](https://arxiv.org/abs/2405.18886)). QTIP alone reaches 5.86 at 2.0 b ([QTIP](https://arxiv.org/abs/2406.11235)).
- **A direct study of additivity** concludes the two are not orthogonal. Combined accuracy falls below its additivity threshold in most cells (Llama-2-7B, 10% removed: 55.71 versus 58.45), and low-rank-then-quantize beats the reverse order. Its absolute PPLs are poor (21.2 at 20% + W4). [2607.20434](https://arxiv.org/abs/2607.20434)
- SPQ (SVD + pruning + 8-bit) reports PPL 4.91 against 5.47 for the uncompressed Llama-2-7B. A compressed model beating its original suggests a setup difference, so this should not be used as a bar. [SPQ](https://arxiv.org/abs/2602.18420)

### Inferences
- "TN + quantization" can be claimed as complementary only if TN + 4-bit at total b_eff B beats a good B-bit quantizer. On LLaMA-7B the targets are 5.85 at 3 b and 6.52 at 2 b; the best low-rank combinations found are 7.01 at 3.3 b and 9.83 at 1.5 b.
- The most promising roles for a TN factor are (a) a small correction on a 2-bit backbone, with the correction itself stored at 4 bits, and (b) below 1 bit per parameter.
- Quantization-aware core fitting looks necessary: 2-bit GPTQ on low-rank factors collapses, and error in a long TN chain multiplies across more cores than in a two-factor SVD.

### Gaps
- No low-rank combination was found that beats QTIP or QuIP# at equal bytes. The search was not exhaustive.
- Compression Trinity / SLIM (sparsity + quantization + low rank) claims up to 0.6% better accuracy than dense models at equal parameter budget ([thesis](https://arxiv.org/abs/2608.24070)); only the abstract and summary passages were read, not the tables.

## 4. Pruning, distillation and MoE expert pruning: what do they reach, and at what compute?

### Takeaway
One-shot pruning is weaker than 4-bit quantization at far fewer bytes. Prune-and-distill does produce good half-size models, but uses around 100B-400B training tokens. Expert pruning is the only structural method that stacks convincingly with 4-bit on MoE models, and it loses factual knowledge.

### Cited Findings

**One-shot pruning**
- Wanda / SparseGPT, 50% unstructured, Llama-2-7B 5.12→6.42 / 6.51; 2:4 pattern 11.02 / 10.17. 5-shot MMLU at 50%: Llama-2-7B 52.08→39.27 / 38.68; 13B 61.69→55.01 / 54.83. [Wanda Tables 3, 21](https://arxiv.org/abs/2306.11695)
- UniComp (2026, vLLM, matched harness), Llama-3.1-8B, GSM8K from 76.80: AWQ-4 73.31, GPTQ-4 71.57, SparseGPT 50% 36.92, Wanda 50% 19.48, Minitron-Width 50% 51.63, Minitron-Depth 50% 29.95. MMLU from 61.38: AWQ-4 61.22, Wanda 50% 40.59, Minitron-Width 58.00. [UniComp Table 1](https://arxiv.org/abs/2602.09130)

**Pruning + distillation**
- Minitron: Nemotron-4 15B→8B, MMLU 63.8; →4B, MMLU 58.6 with 94B tokens. Without retraining, pruned ~9.8B baselines get 25.2-54.7. [Minitron](https://arxiv.org/abs/2407.14679)
- Llama-3.1-8B→4.5B (width-pruned) used 94B distillation tokens. Base models: MMLU 65.3→60.5, GSM8K 48.6→41.2. Mistral-NeMo-12B→8.4B used 380B tokens: MMLU 69.0→69.5, GSM8K 56.4→58.5. Teacher correction used about 100B more tokens. [Minitron in practice, Table 1](https://arxiv.org/abs/2408.11796)
- Low-Rank Clone on Qwen-2.5-7B (43%, 20B distillation tokens): MMLU 71.76→64.52, GSM8K 86.66→64.29, MATH-500 75.60→15.80. [UniComp Table 1](https://arxiv.org/abs/2602.09130)

**MoE expert pruning**
- REAP, one-shot, no fine-tuning. Qwen3-Coder-480B-FP8, 25% / 50% of experts removed: code .636→.624 / .619; SWE-bench .540→.540 / .522; multiple choice .750→.748 / .692. Qwen3-30B-A3B, 50%: code .558→.541 but multiple choice .721→.503. [REAP Tables 2-3](https://arxiv.org/abs/2510.13999)
- REAP's own summary: "quantization outperforms expert pruning up to 4-bit weights"; past that, combining the two beats lower-bit quantization. [REAP Table A5](https://arxiv.org/abs/2510.13999)
- REAM (merging) on Qwen3-30B-A3B at 25% fewer experts: average of generative tasks 70.9→69.8, REAP 68.6; GPQA 47.0→38.4. [REAM Table 1](https://arxiv.org/abs/2604.04356)

**Recovery compute, side by side**

| Method | Training data or time | Source |
|---|---|---|
| GPTQ / AWQ / training-free SVD | calibration samples only | papers above |
| Gemma 3 QAT | ~5,000 steps | [Google](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/) |
| NVIDIA 2-bit QAD, DeepSeek-V4-Flash | 500 steps, 128 GPUs | [NVIDIA](https://nvidia.github.io/Model-Optimizer/announcements/20261215-deepseek-v4-flash-iq2-qad.html) |
| LC-QAT 2-bit | 4B tokens, 61 h estimated on 8 A800 | [LC-QAT Table 7](https://arxiv.org/abs/2606.10531) |
| ParetoQ 2-bit | 30B tokens, 417 h, same estimate | [LC-QAT Table 7](https://arxiv.org/abs/2606.10531) |
| Minitron 4B | 94B tokens | [Minitron](https://arxiv.org/abs/2407.14679) |
| ESPACE low rank | 200B tokens | [ESPACE](https://arxiv.org/abs/2410.05437) |

### Inferences
- If a TN method needs training, its competitor is QAT / QAD or Minitron at the same token budget, not GPTQ.
- MoE models change the target. More than 90% of the parameters sit in many small expert matrices, so cross-expert sharing (which REAP and REAM exploit) is where a TN over the expert index could have something to compress.

### Gaps
- REAM was read only for its Table 1; Bielik-Minitron (2603.04162) and QUASAR (2608.13966) were not read.

## 5. Evaluation pitfalls: which metrics hide damage, and when is a smaller model the better choice?

### Takeaway
Perplexity and multiple-choice averages both hide damage; MMLU, GSM8K, free-form generation and non-English text reveal it. The fair competitor is not just "a natively smaller model" but "a larger model at 4 bits", which already beats the smaller model.

### Cited Findings

**Metrics that hide damage**
- 2-bit AQLM on Llama-2-7B: PPL 5.12→6.14 after tuning, but GSM8K 14.6→5.3 and MMLU 45.9→38.5. [AQLM Table 15](https://arxiv.org/abs/2401.06118)
- LLM-KICK: pruning fails knowledge tasks at 25-30% sparsity "despite negligible changes in perplexity". [LLM-KICK](https://arxiv.org/abs/2310.01382)
- The opposite failure also occurs: multiple-choice scores can look acceptable while PPL has collapsed. [LowRankArena](https://arxiv.org/abs/2608.26389)
- Calibrating and testing on WikiText-2 flatters a method. MoDeGPT on Llama-3.1-8B at 20% removed: WikiText-2 9.01 but C4 17.68; SVD-LLM 14.83 but 80.94. [LowRankArena Table 1](https://arxiv.org/abs/2608.26389)
- Multilingual: a 1.7% drop in automatic metrics for Japanese matched a 16.0% drop in human evaluation. [Marchisio et al.](https://arxiv.org/abs/2407.03211)
- Performance retention does not predict safety retention (ρ = −0.04). [UniComp](https://arxiv.org/abs/2602.09130)
- At 2.57 bits, DeepSeek-V4-Flash after GPTQ + QAD: long-context score fully recovered (72.50→72.69), but the knowledge benchmark AA-Omniscience stayed low (45.35→33.90). [NVIDIA](https://nvidia.github.io/Model-Optimizer/announcements/20261215-deepseek-v4-flash-iq2-qad.html)

**"Just use the smaller model"**
- ROCKET Table 22, Qwen3-14B compressed to 8B size: training-free 63.56 avg / 59.99 MMLU; after healing 67.96 / 65.23; **native Qwen3-8B 70.46 / 73.00**. [ROCKET](https://arxiv.org/abs/2602.11008)
- LLM-KICK: Vicuna-13B pruned to 7B parameters gets MMLU 31.7-46.3 against 46.7 for dense Vicuna-7B. [LLM-KICK](https://arxiv.org/abs/2310.01382)
- Counter-evidence: sparse LLaMA-2-13B at 50% scores 55.01 on MMLU against 52.08 for dense 7B. [Wanda Table 21](https://arxiv.org/abs/2306.11695)
- Counter-evidence: TileWeaver matches native models at equal GB. OLMo-2-32B at OLMo-2-7B size gets MMLU 68.10 against 62.80; Qwen3-14B at 8B size gets 72.53 accuracy against 71.64. It breaks down once the source is more than about four times larger. [TileWeaver Table 2](https://arxiv.org/abs/2612.10995)
- **Quantized larger model versus native smaller model:** Qwen3-14B at GPTQ 4-bit occupies 9.98 GB with PPL 8.85 / accuracy 73.91. Qwen3-8B at FP16 occupies about 16.4 GB with 9.72 / 71.64. [TileWeaver Tables 13, 16](https://arxiv.org/abs/2612.10995)

### Inferences
- Minimum credible evaluation for a new method: at least one model from Llama-3.x and one from Qwen3 or newer; PPL on WikiText-2 **and** C4 with calibration data from neither; 5-shot MMLU, GSM8K or MATH, one code benchmark; total bytes including all metadata; and rows for AWQ or GPTQ g128 at 4 and 3 bits, QTIP or AQLM at 2 bits, and the native smaller sibling at 4 bits.
- Results only on LLaMA-1/2 are not persuasive in late 2026 (see section 6).

### Gaps
- Decoding Compressed Trust (2403.15447) was read in abstract only.

## 6. How much redundancy is there, and are newer models harder to compress?

### Takeaway
Independent estimates put stored information at roughly 2-4 bits per parameter, which matches the point where quantization starts to hurt. Models trained on more tokens per parameter are harder to compress, and low rank suffers more from this than quantization does.

### Cited Findings

**Capacity estimates**
- Synthetic-knowledge experiments: 2 bits of knowledge per parameter. INT8 loses nothing; INT4 cuts capacity to 0.7 bit per parameter. MoE with 32 experts loses only 1.3× capacity. [Allen-Zhu & Li](https://arxiv.org/abs/2404.05405)
- GPT-style models memorise about 3.6 bits per parameter; going from bf16 to fp32 raises it only from 3.51 to 3.83. [Morris et al.](https://arxiv.org/abs/2505.24832)

**Precision scaling laws**
- "Overtrained language models are more sensitive to post-training quantization." Degradation grows as a power of tokens per parameter and exponentially as precision falls. Fitted on models up to 1.7B parameters and 26B tokens. The authors treat low precision as a lower effective parameter count. [Kumar et al.](https://arxiv.org/abs/2411.04330)
- Over 1,500 checkpoints: low-bit quantization favours undertrained and larger models; low-bit quantization of models trained on 100T tokens is projected to be undesirable. [Ouyang et al.](https://arxiv.org/abs/2411.17691)

**Direct evidence across generations (PPL increase)**

| Method | Llama-2-7B | Llama-3-8B | Source |
|---|---|---|---|
| QTIP, 2 b | +14% (5.12→5.86) | +32% (5.54→7.33) | [QTIP](https://arxiv.org/abs/2406.11235) |
| QuIP# without fine-tuning, 2 b | +61% (5.12→8.23) | +149% (5.54→13.8) | [CALDERA](https://arxiv.org/abs/2405.18886) |
| AA-SVD, 12.8 b | +25% (5.47→6.84) | +54% (6.24→9.58) | [AA-SVD](https://arxiv.org/abs/2604.02119) |
| AIR, 9.6 b | 14.47 | 67.95 | [AIR](https://arxiv.org/abs/2606.19993) |

- Small models are hurt more: Qwen3-0.6B at per-channel 4-bit GPTQ, MMLU 47.1→40.0; Qwen3-8B 74.7→71.6. [Qwen3 study](https://arxiv.org/abs/2505.02214)

### Inferences
- If a modern model stores 2-4 bits of information per parameter, no method, TN included, can go far below about 2 b_eff without losing knowledge. The remaining room is between 4 bits (deployed) and about 2 bits.
- A TN has to find structure that a scalar or vector quantizer cannot use. Structure that only shows up as "FP16 is wasteful" is already harvested by quantization.
- Current evidence predicts that TN results on GPT-2, OPT or Llama-2 will overstate what is achievable on 2026 models.

### Gaps
- No scaling law for low-rank or tensor truncation error against tokens per parameter was found. This would be cheap to measure and useful for a go / no-go decision.
- Capacity estimates come from synthetic or small-scale setups; transfer to frontier models is an assumption.

## 7. What is actually deployed in 2026, and why is low-rank weight compression absent?

### Takeaway
Frontier open models now ship natively at about 4 bits (often trained that way), and 2-bit formats are entering the engines. No native support for SVD-type weight compression was found in the source of vLLM, SGLang or llama.cpp, or in TensorRT-LLM's documentation and quantization enum; the measured decode slowdown is a likely reason.

### Cited Findings

**Released models**
- gpt-oss: MoE weights (over 90% of parameters) in MXFP4 at 4.25 bits, post-trained with quantization. 116.8B parameters in 60.8 GiB, i.e. 4.47 bits per parameter overall. [gpt-oss card](https://arxiv.org/abs/2508.10925)
- Kimi-K2-Thinking: native INT4 through QAT on MoE components, about 2× generation speed; all benchmarks reported at INT4. [Model card](https://huggingface.co/moonshotai/Kimi-K2-Thinking)
- DeepSeek-V4-Pro (1.6T total / 49B active): expert parameters in FP4, most others in FP8. [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- NVFP4 is ~4.5 bits per value and MXFP4 ~4.25, with native 4-bit GEMM on Blackwell at up to 4× throughput. [NVIDIA EAI](https://research.nvidia.com/labs/eai/blogs/pushing-intelligence-to-4-bit/)
- NVIDIA published a 2-bit expert recipe for DeepSeek-V4-Flash on 15 Dec 2026: 166.88→91.13 GB. [NVIDIA](https://nvidia.github.io/Model-Optimizer/announcements/20261215-deepseek-v4-flash-iq2-qad.html)

**Engines: checked in source, 27 Dec 2026**
- Case-insensitive search of `.py/.cpp/.h/.cu/.md/.mdx` files for "SVD-LLM", "ASVD" and "low-rank weight / factorization / decomposition / approximation / compression":
  - vLLM at [7e3a2fe](https://github.com/vllm-project/vllm/tree/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d): only Mamba kernel comments and one comment about DeepSeek's MLA attention.
  - SGLang at [34cf0c4](https://github.com/sgl-project/sglang/tree/34cf0c427a40f8a41b11bd799537b4306f02529f): only Mamba kernel comments.
  - llama.cpp at [96585a5](https://github.com/ggml-org/llama.cpp/tree/96585a55b40f7262bffabb0093e13ed3de24f4e7): no matches.
- The same vLLM tree does ship 1-3-bit formats: IQ2_XS / IQ2_XXS ([b12x.md](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/docs/features/quantization/b12x.md)) and ModelOpt PRQ1 / PRQ2 / PRQ3 ([modelopt.md](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/docs/features/quantization/modelopt.md)).
- TensorRT-LLM's quantization page lists FP4, FP8, INT4 GPTQ / AWQ and KV-cache formats, with no low-rank weight format ([docs](https://nvidia.github.io/TensorRT-LLM/features/quantization.html)). Its `QuantAlgo` enum on the main branch contains only integer, FP8, NVFP4, MXFP and mixed-precision entries ([mode.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/quantization/mode.py)).
- NVIDIA Model Optimizer's README lists quantization, pruning, NAS, distillation, speculative decoding and sparsity; no low-rank method was seen in the part read. [README](https://github.com/NVIDIA/Model-Optimizer)
- GitHub issue / PR keyword search on the four engines found no request for SVD-compressed weights. SGLang had one closed proposal for SVD compression of the **KV cache** ([PR #22364](https://github.com/sgl-project/sglang/pull/22364)).
- Low rank is in production as an architecture or adapter: LoRA, and MLA's low-rank KV projection.

**Why low rank does not pay at decode time**
- LowRankArena Table 3 (Llama-3.1-8B, SVD-LLM, 40% removed, RTX A5000, vLLM). End-to-end speedup: prefill-heavy 1.06×, balanced **0.80×**, decode-heavy **0.68×**. Time to first token: 3.37×, 3.80×, 0.91×. The authors cite memory bandwidth, kernel-launch overhead and two GEMMs replacing one optimized GEMM. [LowRankArena](https://arxiv.org/abs/2608.26389)
- WSVD (ICLR'26, VLMs): SVD on QKV "does not consistently yield latency improvements"; its own fine-grained version reports over 1.8× faster decoding. [WSVD](https://arxiv.org/abs/2604.02570)
- By contrast, 2-bit QTIP runs Llama-2-7B at 188 tokens/s against 55.9 at FP16. [QTIP Table 4](https://arxiv.org/abs/2406.11235)

### Inferences
- Three reasons for non-adoption fit the evidence: it loses to 4-bit at equal bytes, it slows decoding when two kernels replace one, and it gives nothing on models already released at 4 bits. No maintainer statement confirming this was found.
- A TN contraction uses more and smaller kernels than a two-factor SVD, so the decode problem should be worse unless kernels are fused. A fused small-core kernel would be a real systems contribution, but only if quality is competitive first.
- The starting checkpoint for many 2026 models is already 4-bit, so "compression from FP16" is no longer the baseline. The question becomes whether TN can go from 4.5 to about 2.5 bits with better than 91% recovery.

### Gaps
- TensorRT-LLM was checked through its docs, issues and quantization enum, not a full source search (the archive download was cut off).
- The source search is keyword-based. Support under another name could have been missed.
- SGLang's documentation page body was not readable; its source directory was used instead.
- Gemma 4 and Qwen3.5 QAT releases were seen only in search summaries.

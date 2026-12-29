# Who else sells tensor-network or low-rank LLM compression, and what do they actually ship? (as of 28 Dec 2026)

Scope: companies other than Multiverse Computing that claim to compress or speed up LLMs with (a) tensor networks or "quantum-inspired" methods, (b) low-rank weight factorization, or (c) related structured compression. Multiverse is used only as a comparison point; see `multiverse_compactifai.md`.

Evidence labels used below:
- **[Verified]**: read in a primary source (paper, model card, config or checkpoint header, company press release) on 2026-12-28.
- **[Press]**: from trade press, a vendor blog, LinkedIn, or a search-engine summary of those. Not independently checked.
- **[Inference]**: my reading of the evidence. Not stated by the source.

"Checkpoint inspected" means I read `config.json` and the tensor names, either from the safetensors header or from the pickle names in a `pytorch_model.bin`, fetched by HTTP range request. No weights were loaded and nothing was run.

## Takeaways

- **Only one shipped company checkpoint containing TN-style factors was found, and it is a 2024 GPT-2-small demo.** Terra Quantum's TQCompressedGPT2 stores permuted Kronecker factors (`A`, `B`, `p_inv`, `q`) in the MLPs of 6 of the 12 layers. It is licensed for non-commercial use only. No later or larger TN checkpoint from any company turned up. [Verified]
- **Minima AI repeats the Multiverse pattern.** In February 2026 it published a Tucker/TT/TR pipeline for Qwen3-32B (−35% parameters). Its only public checkpoint, from August 2026, is plain NVFP4 W4A4 quantization of Qwen3.8-27B with no factors, and the accompanying paper does not mention tensor networks. [Verified]
- **The low-rank structure that does ship at scale is trained in from the start, not applied after training.** DeepSeek's Multi-head Latent Attention (MLA) uses `kv_lora_rank=512` and `q_lora_rank=1536`. The same structure appears in Kimi-K2 and in GLM-5 (`q_lora_rank=2048`), and the checkpoints really do contain the `q_a/q_b` and `kv_a/kv_b` factor matrices. It shrinks the KV cache, not the weights. [Verified]
- **The commercial compression vendors ship quantization, pruning and distillation.** These are Pruna, Nota AI, Neural Magic/Red Hat, NVIDIA (Minitron, and Deci's Puzzle NAS), Huawei (Pangu Light) and Fujitsu. None of their shipped products or model cards use low-rank or TN factorization of weights. Pruna's "factorizer" fuses several matmuls into one; it does not decompose them. [Verified]
- **The one low-rank object in a shipped extreme-compression checkpoint is a rank-1 scale.** Fujitsu's 1-bit Command A stores, for each linear layer, a packed sign matrix plus two FP16 vectors `a_scale` and `b_scale`. That is OneBit's W ≈ sign(W) ⊙ (a bᵀ). [Verified] This is a quantization format, not a tensor network. Fujitsu's headline of a 94% memory reduction does not match its own model card, which reports 85% (207 GB → 30.2 GB). [Verified]
- **No TN or low-rank vendor reports a comparison against 4-bit or 3-bit quantization at equal memory.** Minima explicitly positions itself as not relying on 3–4-bit quantization. Terra Quantum compares only against DistilGPT-2 and KnGPT-2. [Verified] This matches my own MPO/SVD vs GPTQ result.
- **The new TN-adjacent entrants are either opaque or not compression at all.** Ora Computing (Vienna, €3.5M seed in June 2026, founded by quantum-many-body researchers from ISTA) and QuTwo ("quantum-inspired precision-recovery layer") disclose no method. [Press] SandboxAQ, Zapata, Quantinuum, IonQ and Pasqal made no LLM-compression claim I could find.

## 1. Terra Quantum (Switzerland): TQCompressor

**Claim.** HPCwire carried the March 2024 release, describing TQCompressor as a method that "utilises a tensor network technique to restructure the connections between neurons while preserving the structural integrity of the model" ([HPCwire](https://www.hpcwire.com/off-the-wire/terra-quantum-unveils-tqcompressor-enhancing-large-language-model-efficiency/)). [Press]

**Technique.**
- The method permutes rows and columns of each weight matrix, then fits a Kronecker product (W ≈ P (A ⊗ B) Q). The compressed model is recovered with iterative knowledge distillation on 3.1% of OpenWebText. GPT-2 small goes from 124M to 81M parameters ([arXiv:2401.16367](https://arxiv.org/abs/2401.16367); [model card](https://huggingface.co/tq-ag/TQCompressedGPT2)). [Verified]
- A Kronecker product is a bond-dimension-1 two-site MPO, so this is a TN only in the weakest sense. [Inference]

**Checkpoint inspected** ([`tq-ag/TQCompressedGPT2`](https://huggingface.co/tq-ag/TQCompressedGPT2)):
- `config.json` is a stock `GPT2LMHeadModel`. [Verified]
- The pickle names show factored tensors `mlp.c_fc.{A,B,b,q,p_inv}` and `mlp.c_proj.{A,B,b,q,p_inv}` in **layers 1, 3, 5, 7, 9 and 11 only**. The even layers and every attention block keep dense `weight`. The embedding is wrapped (`wte.B`, `wte.p`, `wte.embedding.embedding.weight`), and there is a separate `lm_head.weight`. [Verified]
- The file is 480 MB of FP32, about 120M floats. That is more than the claimed 81M, which is consistent with an untied 38.6M-parameter `lm_head` (50257 × 768) being stored on top. [Inference] So the shipped file is barely smaller than the original GPT-2 checkpoint.
- License: CC BY-NC-ND 4.0, and commercial use requires contacting Terra Quantum. [Verified]

**Independent evaluation.**
- None at equal memory.
- Krony-PT later compared its own Kronecker GPT-2 against this one ([arXiv:2412.12351](https://arxiv.org/abs/2412.12351)). [Press-level: abstract only]

**Business.**
- I found no LLM-compression product, customer or later model after 2024. [Gap]

## 2. Minima AI, Inc.: Tucker/TT/TR pipeline, then an NVFP4-only release

**Claim (paper).**
- "A Practical Tensor-Network Compression Pipeline for Production-Scale Large Language Models", by Kozyrev and Maiboroda of Minima AI, Inc., February 2026 ([arXiv:2602.01613](https://arxiv.org/abs/2602.01613)). [Verified]
- A small CNN predicts how sensitive each layer and patch is. Tucker, TT or TR is applied to low-sensitivity sub-blocks of the attention and FFN matrices, followed by "a few thousand" healing steps. Triton kernels perform the factor contractions. [Verified]

**Numbers on Qwen3-32B** (self-reported, single runs) ([HTML](https://arxiv.org/html/2602.01613v1)) [Verified]:

| Metric | Baseline | Minima |
|---|---|---|
| Parameters | 32.0B | 20.8B |
| Peak VRAM, 8K context | 64 GiB | 40 GiB |
| Perplexity | 8.3 | 8.5 |
| MMLU | 64.1 | 63.3 |
| GSM8K | 23.0 | 22.6 |
| Throughput (tokens/s) | 40 | 50 (75 with speculative decoding) |

- **There is no comparison against AWQ, GPTQ or FP8 at equal memory.** The paper says the throughput comes "without relying on extremely low-bit quantization schemes (e.g., 3–4 bit)". [Verified]
- A −35% parameter cut at BF16 is about 10.4 effective bits per weight. 4-bit quantization reaches ~4.2 bits per weight with smaller losses on models of this size. [Inference, from `baselines_frontier.md`]
- No code or checkpoint was released with this paper.

**What they actually ship.**
- The only Hugging Face model under `minima-ai` is [`mnma_qwen3.8_27b_nvfp4`](https://huggingface.co/minima-ai/mnma_qwen3.8_27b_nvfp4), created 2026-08-31. Its model card says it was built "by post-training quantization alone" with llm-compressor NVFP4 W4A4, FP8 KV scales, and "no distillation". [Verified]
- Its config is the stock `Qwen3_5ForCausalLM`, with no factor tensors listed. [Verified]
- The companion paper ([arXiv:2609.04098](https://arxiv.org/abs/2609.04098), September 2026, same authors) is about NVFP4 for Gated DeltaNet and does not mention tensor networks. [Verified]
- **Inference:** as with Multiverse, the TN method appears in a paper while the shipped artifact is standard quantization.

**Business.**
- No funding, customers or revenue found. [Gap]

## 3. DeepSeek, and MLA adopters (Moonshot Kimi-K2, Zhipu GLM-5): low rank as an architecture

**Claim.** MLA "guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector". DeepSeek-V2 "reduces the KV cache by 93.3%" compared with DeepSeek 67B ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). The main text says "MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache". The KV cache costs (d_c + d_h^R)·l elements per token, "equal to GQA with only 2.25 groups" ([HTML §2.1](https://arxiv.org/html/2405.04434)). [Verified; the appendix ablation itself was not read]

**Technique.**
- Low-rank down-projection and up-projection of K/V (and of Q), learned during pretraining. Only the latent is cached.
- This is a matrix low-rank factorization, not a TN, and it targets the activation cache, not weight bytes. [Verified/Inference]

**Configs and checkpoints inspected** [Verified]:

| Model | `kv_lora_rank` | `q_lora_rank` | Heads | Hidden size |
|---|---|---|---|---|
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) | 512 | 1536 | 128 | 7168 |
| [Kimi-K2-Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct) (reuses `DeepseekV3ForCausalLM`) | 512 | 1536 | 64 | — |
| [GLM-5](https://huggingface.co/zai-org/GLM-5) (`GlmMoeDsaForCausalLM`) | 512 | 2048 | — | — |
| [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | 512 | none | — | — |

- The DeepSeek-V3 safetensors index lists, per layer, the factor matrices `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa` and `kv_b_proj`, with `q_a_layernorm`/`kv_a_layernorm` between each pair. The factors are stored in FP8 with `weight_scale_inv`, so low rank and quantization are used together.

**Post-hoc conversion.** TransMLA (Peking University) converts GQA models to MLA. Its abstract reports a 93% KV cut on LLaMA-2-7B and a 10.6× speedup at 8K context, after about 6B tokens of fine-tuning ([arXiv:2502.07864](https://arxiv.org/abs/2502.07864)). [Press-level: search summary of the abstract]

**Relevance.** This is the one place where low-rank structure is unambiguously in production at frontier scale. It is trained in, combined with FP8, and saves KV memory rather than weight memory. [Inference]

## 4. NVIDIA: Minitron, and Deci/Puzzle (the pruning + distillation reference)

**Claim and technique.**
- Minitron prunes depth, or jointly prunes hidden, attention and MLP widths, then distills. The paper reports "up to 40x fewer training tokens per model", "compute cost savings of 1.8x" for the 15B/8B/4B family, and "up to a 16% improvement in MMLU" over training from scratch ([arXiv:2407.14679](https://arxiv.org/abs/2407.14679); Llama-3.1/Mistral-NeMo follow-up [arXiv:2408.11796](https://arxiv.org/abs/2408.11796)). [Verified]

**Checkpoints inspected.**
- [`Llama-3.1-Minitron-4B-Width-Base`](https://huggingface.co/nvidia/Llama-3.1-Minitron-4B-Width-Base): stock `LlamaForCausalLM` with hidden size 3072 and intermediate size 9216. That is narrower than Llama-3.1-8B's 4096/14336, and it keeps 32 layers.
- [`Mistral-NeMo-Minitron-8B-Base`](https://huggingface.co/nvidia/Mistral-NeMo-Minitron-8B-Base): stock `MistralForCausalLM` with intermediate size 11520.
- Both are standard dense architectures with no factors. [Verified] This is the same artifact type as Multiverse's released models (see `multiverse_compactifai.md`).

**Deci.**
- NVIDIA agreed to acquire Deci in May 2024 for a reported ~$300M ([Ynet](https://www.ynetnews.com/business/article/bk5j2kwz0); price not officially disclosed). [Press]
- Deci's NAS lineage shows in [`Llama-3_1-Nemotron-51B-Instruct`](https://huggingface.co/nvidia/Llama-3_1-Nemotron-51B-Instruct). Its config is `DeciLMForCausalLM` with 80 heterogeneous `block_configs`, varying `n_heads_in_group` (8, 16, …) and `ffn_mult` (1.3125, 2.625, 5.25, …) per block, plus `no_op` and `replace_with_linear` options. [Verified]
- This is per-block architecture search followed by distillation, not factorization. [Inference]

## 5. Neural Magic → Red Hat: sparsity + quantization

**Business.** Red Hat completed the acquisition on 13 January 2025 ([Red Hat PR](https://www.redhat.com/en/about/press-releases/red-hat-completes-acquisition-neural-magic-fuel-optimized-generative-ai-innovation-across-hybrid-cloud)). [Verified-title / Press-body]

**Technique.** The tooling is `llm-compressor`: GPTQ, SmoothQuant, FP8/NVFP4, and SparseGPT 2:4.

**Flagship structured-sparsity model.** [`Sparse-Llama-3.1-8B-2of4`](https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4) [Press, model card via search summary]:
- 98.37% recovery on Open LLM Leaderboard v1 and 97.3% on the Mosaic Gauntlet.
- Recovery needed 13B tokens of distillation.
- Red Hat attributes only 1.1–1.2× of the 2.1–3.0× speedup to sparsity. The rest comes from quantization ([Red Hat Developers](https://developers.redhat.com/articles/2025/02/28/24-sparse-llama-smaller-models-efficient-gpu-inference)).

**Low-rank.** None found in their shipped models. [Inference]

## 6. Pruna AI (France/Germany): toolkit of standard methods

**Claim and technique.** The open-source `pruna` package groups its methods into these categories ([GitHub](https://github.com/PrunaAI/pruna)) [Verified]:
- Quantizer (e.g. HQQ)
- Pruner, which is structured
- Distiller
- Cacher, compiler and kernel options
- "Factorizer", defined as "batches several small matrix multiplications into one large fused operation". This is QKV fusion, **not** low-rank factorization.

**Business.**
- $6.5M seed led by EQT Ventures, November 2024. Named customers include Scenario and PhotoRoom ([TechCrunch](https://techcrunch.com/2025/03/20/pruna-ai-open-sources-its-ai-model-optimization-framework/)). [Press]
- No TN or low-rank claim found.

## 7. Nota AI (Korea): quantization + expert pruning for MoE

**Claim.** NetsPresso "can reduce AI model size by up to 90 percent or more while maintaining accuracy" ([Seoul Economic Daily](https://en.sedaily.com/news/2026/07/07/nota-offers-model-optimization-for-companies-adopting-aws)). [Press]

**Technique, from Nota's own blog** ([Nota blog](https://blog.nota.ai/insights/compress-large-scale-moe-models)) [Verified]:

| Model | Method | Size | Quality |
|---|---|---|---|
| Solar-Open-100B | W4A16/NVFP4 | 191.2 → 51.9 GB | perplexity 6.06 → 6.81 |
| Solar Open 2 (250B) | INT4/NVFP4 + "non-uniform global pruning" of experts | 500.6 → 117.8 GB | "remained stable" (no numbers) |
| K-EXAONE-236B | NVFP4 after rotation/outlier migration | −71% | 99.2% retention |

- Two NVFP4 checkpoints are published on Hugging Face (`nota-ai/...-NVFP4`; listed on the blog, not opened).
- No low-rank or TN method is used. The blog lists SVDQuant only as an option the toolchain can select.
- Earlier, pre-LLM marketing described "filter decomposition" for CNNs ([LegalTech Hub listing](https://www.legaltechnologyhub.com/vendors/netspresso-by-nota-ai/)). [Press]

**Business.**
- Listed on KOSDAQ on 3 November 2025 ([PR Newswire](https://tools.prnewswire.com/en-us/live/20813/release/20251104EN12334)).
- 2024 revenue about KRW 8.44B (≈$5.9M). [Press]

## 8. Fujitsu (Japan): 1-bit quantization (QEP + OneBit), with rank-1 scales

**Claim.**
- "Applying 1-bit quantization technology to Takane has enabled a 94% reduction in memory consumption", with "89%" accuracy retention, versus "less than 20%" for GPTQ.
- A separate "specialized distillation" step involves "pruning (unnecessary knowledge removal), transformer block additions" and knowledge transfer from Takane.
- Release dated 8 September 2025 ([ACN Newswire](https://www.acnnewswire.com/press-release/english/102450/fujitsu-develops-generative-ai-reconstruction-technology-for-optimized-and-energy-efficient-ai-models-based-on-takane-llm)). [Verified press release]

**Checkpoint inspected** ([`qep/qep-1bit-extreme`](https://huggingface.co/qep/qep-1bit-extreme), Command A 111B, "Developed by Fujitsu, Cohere and Cohere Labs") [Verified]:
- Each linear layer stores `sign_packed` (U8), `a_scale` (FP16, length d_out) and `b_scale` (FP16, length d_in). That is OneBit's sign ⊙ rank-1 value decomposition ([OneBit arXiv:2402.11295](https://arxiv.org/abs/2402.11295)), tuned with Fujitsu's QEP ([arXiv:2504.09629](https://arxiv.org/abs/2504.09629)).
- Layers 62–63 are kept in FP16.
- The card reports 207 GB → 30.2 GB, i.e. 6.7× or −85%, **not** −94%.
- License: CC-BY-NC.

**Independent evaluation.** None found. The 89% retention figure is self-reported, and the card gives no task scores.

**Relevance.** The rank-1 `a bᵀ` envelope is the only "low-rank" tensor in a shipped extreme-compression checkpoint, and it is part of the quantizer. [Inference]

## 9. Huawei: Pangu Light (structured pruning) and quantization

**Claim.** Pangu Light prunes "model width, depth, attention heads, and RMSNorm", with re-initialization methods CLAP and SLNP. "Pangu Light-32B's 81.6 average score and 2585 tokens/s throughput exceed Qwen3-32B's 80.9 average score and 2225 tokens/s" on Ascend ([arXiv:2505.20155](https://arxiv.org/abs/2505.20155)). [Verified abstract]

**Other compression work.**
- INT8 and W4A8 quantization of openPangu ([arXiv:2512.23367](https://arxiv.org/abs/2512.23367)). [Press-level]
- SINQ quantization ([Gigazine](https://gigazine.net/gsc_news/en/20251006-sinq-sinkhorn-normalized-quantization-huawei)). [Press]

**Low-rank or TN.** No Pangu low-rank or TN deployment found. [Gap]

## 10. Renmin University (RUCAIBox; Gao, Liu, Zhao, Lu, Wen): academic MPO line, no company product found

**Technique.** MPO decomposition of pre-trained language models, used for:
- Lightweight fine-tuning: "91% reduction" in fine-tuned parameters ([arXiv:2106.02205](https://arxiv.org/abs/2106.02205)).
- MPO-shared MoE (MPOE): "27.2x reduction in total parameters" versus Switch Transformers on T5/GPT-2 ([arXiv:2203.01104](https://arxiv.org/abs/2203.01104)).
- MPO-based cross-layer parameter sharing (EMNLP Findings 2023, [arXiv:2303.16753](https://arxiv.org/abs/2303.16753)). [Press-level: abstracts via search]

**Code and models.**
- The GitHub repos are small and stale: [MPOP](https://github.com/RUCAIBox/MPOP) (13★, last push 2021), [MPOE](https://github.com/RUCAIBox/MPOE) (19★, 2022), MPOBERT-code (0★, 2023).
- A [`Wenlan_MPO`](https://github.com/RUCAIBox/Wenlan_MPO) repo, "MPO-Compressed version of Wenlan1.0", has 0★ and was last pushed in 2022. [Verified via GitHub API]
- No Kuaishou or other industrial deployment was found. [Gap]

## 11. Ora Computing (Vienna): TN-pedigree founders, undisclosed method

**Claim.**
- Software that "compresses AI models by up to 80 per cent", running "up to four times faster", with accuracy loss "typically ranging between 0 and 5 per cent".
- No retraining needed. A 70B model was compressed "within hours at a compute cost of less than $1,000" ([Tech.eu](https://tech.eu/2026/06/24/ora-computing-raises-eur35m-to-build-the-efficiency-layer-of-the-ai-stack/)). [Press]

**Founders.** Stefan Sack and Raimel Medina, quantum-computing researchers from the Serbyn group at ISTA ([The Recursive](https://therecursive.com/constructor-capital-backs-ora-computing-ai-model-compression)). [Press]

**Technique.** Not disclosed.
- The founders' tensor-network and variational-circuit background makes a TN-flavoured method plausible. [Inference]
- "No retraining" combined with an 80% size cut is also consistent with ordinary quantization (16 → ~3 bits). [Inference]

**Business.**
- €3.5M seed in June 2026 (Constructor Capital, Greencode Ventures, XISTA).
- Product not yet commercially launched. No customers named.

## 12. Claims with no technical substance found (short entries)

- **QuTwo.** A LinkedIn post claims models of "up to 2.4 trillion parameters" compressed by more than 90% while retaining ~95% of quality. The method is "industry-standard compression" plus a proprietary "Quantum-Inspired Precision-Recovery Layer", run on LUMI ([LinkedIn, via search](https://fi.linkedin.com/in/jonathan-winterfield)). [Press, unverifiable] The headline is close to what 2–3-bit quantization gives on very large MoE models. [Inference]
- **KARIPAP.** A single-author arXiv preprint on iPEPS + TRG compression of LLaMA-2-7B ([arXiv:2510.21844](https://arxiv.org/abs/2510.21844)). It claims "93% memory reduction, 70% parameter reduction, 2-3% accuracy loss", the same numbers as CompactifAI's abstract. No affiliation, code or quantization baseline. [Verified abstract] Treat with caution.
- **QuLoC (Ni, …, Xian-Min Jin; quant-ph; affiliations not shown on the abstract page).** "Photonic quantum-assisted" SVD-based low-rank compression of Qwen3.5-4B and LLaMA-7B ([arXiv:2609.40146](https://arxiv.org/abs/2609.40146)). Academic work; the abstract does not identify the baselines. [Verified abstract]
- **Zapata AI.** Ceased operations around 9 October 2024 ([The Quantum Insider](https://thequantuminsider.com/2024/10/12/zapata-computing-holdings-inc-ceases-operations/)). It re-emerged as Zapata Quantum in 2025 with a "quantum-inspired AI" focus ([The Quantum Insider](https://thequantuminsider.com/2025/09/03/viva-zapata-zapata-quantum-reemerges-after-bankruptcy-filing-with-restructuring-and-new-financing/)). No LLM-compression claim or artifact found. [Press]
- **SandboxAQ.** Only a secondary roundup lists it among startups "moving toward" tensor networks for AI ([Science News Investors Lab](https://www.sciencenews.org/investors-lab/the-quantum-bargain); page returned 403 to my fetcher, so this is from the search summary). No SandboxAQ paper, product or checkpoint on LLM compression found. [Press]
- **Quantinuum, IonQ, Pasqal, Phasecraft, Quantum Brilliance.** Searches found TN work on quantum simulation (e.g. [Quantinuum blog](https://www.quantinuum.com/blog/were-not-just-catching-up-to-classical-computing-were-evolving-from-it)), but no claim to compress LLMs. [Press]

## Gaps

**Not checked**
- **Samsung, Embedl, Clika, Nyun AI, Moreh, SqueezeBits, Enot.ai, Quantum Brilliance, QC Ware and Phasecraft** were not researched individually. A combined search found nothing linking them to low-rank or TN LLM compression. Embedl, Clika and SqueezeBits are believed to be quantization/pruning tool vendors, but that is not verified here.
- **Google Gemma 3n (MatFormer nested FFNs)** was not checked because its config is gated.
- **Apple's on-device models** were not checked.

**Partly checked**
- **DeepSeek MLA vs MHA ablation:** the Appendix D numbers were not read, only the main-text statement.
- **No independent equal-memory comparison exists for MLA versus GQA + KV-cache quantization (e.g. FP8/INT4 KV).** I did not find one, and it is the obvious open question for "low-rank KV" claims.
- **Minima AI:** funding, headcount and customers not found. It is unknown whether its TN pipeline is offered commercially at all.
- **Terra Quantum:** funding (a large 2022 round is reported in the press but not checked here) and any post-2024 LLM product are unverified.
- **Fujitsu:** the "89% accuracy retention" benchmark set and the Takane distilled model are not public. The Hugging Face card gives no task scores.
- **Kuaishou or other Chinese industrial MPO use:** not found in English sources. Chinese-language sources were not searched.

**Not verified at all**
- **Ora Computing and QuTwo:** methods undisclosed. Nothing technical could be verified.

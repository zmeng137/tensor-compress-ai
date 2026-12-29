# Code landscape for tensor-network compression of LLMs

Access date 2026-12-27. Links are pinned to the commit that was read. Star counts come from the GitHub API on the same day. All statements about code come from **reading** it; nothing was installed, imported or run, so every bug below is a reading result that needs a small test before it is cited in a paper.

Terms: **MPO** = TT-matrix with paired modes (each core holds one output mode and one input mode). **Split TT** = all output modes first, then all input modes; its middle bond is the ordinary matrix rank, so it is an SVD whose two factors are themselves TT-compressed. **Equal budget** = same number of stored parameters or bits.

## 1. Which repositories implement tensor-network compression of LLMs, and what do they really do?

### Takeaway
There is no official CompactifAI compression code, and no public repo combines a correct MPO layer, activation-aware truncation, an equal-budget SVD baseline and a modern MoE model. The two most useful repos are TT-LLM (EMNLP 2026, a mostly negative study) and TD-MoE (ICLR 2026); both contain implementation problems that affect how their results can be used.

### Cited Findings

#### Post-training compression repos

| Repo (stars, last commit, license) | What the core function does | Models | Reproduction scripts | SVD at equal budget? |
|---|---|---|---|---|
| **brain-lab-research/TT-LLM** (8★, 2026-08-30, no license) [Source](https://github.com/brain-lab-research/TT-LLM/tree/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1) | MPO by TT rounding with paired modes, forward is a tensordot chain [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/modular_compression_experiment.py#L986-L1080) | GPT-J, Llama-2/3, Qwen3-30B-A3B, gpt-oss-20b | One driver, `run_exp.py` [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/notebooks/second_stage/run_exp.py) | No sweep. SVD is run at one fixed rank, 1024 [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/notebooks/second_stage/run_exp.py#L355-L366) |
| **ust-xu/TD-MoE** (15★, 2026-04-23, MIT, official) [Source](https://github.com/ust-xu/TD-MoE/tree/4b93f43e03c1b371e9568d5e245db9141a12f1b0) | Tucker/HOSVD on experts stacked as (K, d_out, d_in), with whitening [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/tucker_decomposition.py#L104-L211) | Qwen2-57B-A14B, Mixtral-8x7B | Yes, configs at 0.2/0.4/0.6 [Source](https://github.com/ust-xu/TD-MoE/tree/4b93f43e03c1b371e9568d5e245db9141a12f1b0/configs) | No SVD script in the repo |
| **Tangshengku/TD-MoE** (0★, no license, unofficial) [Source](https://github.com/Tangshengku/TD-MoE/tree/a84b9906bcefe6195f3abfaf930ab311a9ea752b) | HOOI plus whitening, then precomputes a dense (r1 × d_out × d_in) tensor, which removes the memory saving [Source](https://github.com/Tangshengku/TD-MoE/blob/a84b9906bcefe6195f3abfaf930ab311a9ea752b/src/factorized.py#L24-L37) | MoE | README commands name a package that does not exist in the tree | No |
| **inclusionAI/MoBE** (42★, main at 2025-12-24, no license) [Source](https://github.com/inclusionAI/MoBE/tree/7f3501da2a9f7b12d773cb52c454a0be0ceeb185) | Not a TN: W_e = A_e · f(Σ α_i B_i), fitted with Adam on plain weight error [Source](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/train.py#L100-L189) | Qwen3-MoE, DeepSeek-V3, Kimi-K2, Ling | Training and conversion scripts | It is the matrix baseline for MoE |
| **lbannb/LLM_Compression_Demo** (0★, 2026-08-28, MIT) [Source](https://github.com/lbannb/LLM_Compression_Demo/tree/1c1a971705c6ce203b961148d26dae38dd416fb3) | CompactifAI re-implementation, TT-SVD to MPO [Source](https://github.com/lbannb/LLM_Compression_Demo/blob/1c1a971705c6ce203b961148d26dae38dd416fb3/src/llm_compression_demo/compression.py#L50-L82) | Llama-2-7B | Partial; healing marked in progress | No |
| **smarthi/compactifAI** (0★, 2026-06-13, MIT, unofficial) [Source](https://github.com/smarthi/compactifAI/tree/b524693bb5315fba550ca334dcd99cfdb5f2fda1) | Sequential-SVD MPO and a correct streaming MPOLinear [Source](https://github.com/smarthi/compactifAI/blob/b524693bb5315fba550ca334dcd99cfdb5f2fda1/src/quantum_tensors/mpo.py#L95-L261) | gpt-oss-20b | CLI only, no results | No |
| **FanXuTheRealOne/llm-entanglement-compression** (0★, 2026-12-08, no license) [Source](https://github.com/FanXuTheRealOne/llm-entanglement-compression/tree/3e66418aed0ddab1c6a153dd5553366f1cf561dc) | MPO, SVD and gates+MPO "menus" at equal stored size, greedy rank allocation [Source](https://github.com/FanXuTheRealOne/llm-entanglement-compression/blob/3e66418aed0ddab1c6a153dd5553366f1cf561dc/code/complib.py#L64-L178) | SmolLM2-135M | Code and stored results | **Yes, the only clean one found** |
| **mohamed-bal/tt-linear-pytorch** (3★, 2026-07-05, MIT) [Source](https://github.com/mohamed-bal/tt-linear-pytorch/tree/aff03acf7a385b0e6c319c63b5f3252a012527ca) | TT-SVD and streaming forward, 266 lines, with tests [Source](https://github.com/mohamed-bal/tt-linear-pytorch/blob/aff03acf7a385b0e6c319c63b5f3252a012527ca/src/tt_linear/core.py#L107-L192) | Any nn.Linear | Benchmarks only | No |
| **nzt108-dev/compression-capability-dissociation** (0★, 2026-07-07, no license) [Source](https://github.com/nzt108-dev/compression-capability-dissociation/tree/5a742ee537d7f7d4cffc293251e558dfd474f280) | Split TT; rebuilds the dense W in every forward [Source](https://github.com/nzt108-dev/compression-capability-dissociation/blob/5a742ee537d7f7d4cffc293251e558dfd474f280/src/tt_layer.py#L289-L346) | Qwen2.5-1.5B | Results folder empty | Compared with quantization and pruning |
| **guyuxuan9/TensorLLM** (9★, 2025-12-23, MIT) [Source](https://github.com/guyuxuan9/TensorLLM/tree/90020686ed3932ced3788a73f46c594d6201108b) | Partial Tucker on stacked Q,K,V,O of **one layer**, reconstructed to dense [Source](https://github.com/guyuxuan9/TensorLLM/blob/90020686ed3932ced3788a73f46c594d6201108b/src/laser/llama2_laser.py#L160-L252) | GPT-J, Llama-2, RoBERTa | Per-task commands in README | LASER (SVD of one layer) |
| **rmsolgi/saten** (2★, 2025-05-14, no license) [Source](https://github.com/rmsolgi/saten/tree/6049a6518c700c49009bd79f8fd0a893d082df56) | Split 2+2 TT, forward hard-coded to 4 cores, dense weight always materialised [Source](https://github.com/rmsolgi/saten/blob/6049a6518c700c49009bd79f8fd0a893d082df56/src/layers/tens.py) | Llama-3.2-3B on WikiText only | One script | SVD config exists, but TT is set by an error tolerance, so budgets are not matched |
| **younesjavanmard/mpo-picogpt** (3★, 2026-03-30, MIT) [Source](https://github.com/younesjavanmard/mpo-picogpt/tree/9c99ff4508eb5f00a181c9e0a3fcd02e7baf713f) | MPOLinear [Source](https://github.com/younesjavanmard/mpo-picogpt/blob/9c99ff4508eb5f00a181c9e0a3fcd02e7baf713f/mpo_picogpt.py#L183-L258) | 1M-parameter character GPT | Benchmark script | No |
| **eigenAyoub/krony-PT** (1★, no license) [Source](https://github.com/eigenAyoub/krony-PT/tree/6b05cafde123efc97e442ff1383ca04b93794e0e) | Van Loan Kronecker SVD; `torch.kron` materialised in each forward [Source](https://github.com/eigenAyoub/krony-PT/blob/6b05cafde123efc97e442ff1383ca04b93794e0e/model.py#L84-L140) | GPT-2 | Not checked | No |

**No code behind the claims**
- The official `CompactifAI/CompactifAI` repo has zero Python files, only API documentation [Source](https://github.com/CompactifAI/CompactifAI/tree/9ffd87d1c58cb2576a974fde4d3f2ab723032471).
- `Richard-Valenz/Compressible-Tensor-Language-Models` (4★, 2026-10-27) contains a poster and says code is coming soon [Source](https://github.com/Richard-Valenz/Compressible-Tensor-Language-Models/tree/ae3dc25f4c59ec75788c1888b8e89e77ad782289). The poster reports Llama-2-7B-chat MPO at −67% parameters: perplexity 5.93 → 11,923 after truncation → 7.14 after 6.5 h of retraining on an A100. It shows no SVD comparison [Source](https://github.com/Richard-Valenz/Compressible-Tensor-Language-Models/tree/ae3dc25f4c59ec75788c1888b8e89e77ad782289).
- The MetaTT paper gives pseudo-code and no repository link [Source](https://arxiv.org/abs/2506.09105). `ZacharyD37/MetaTT` is an unrelated table-tennis app.
- No link was found in Minima (Tucker/TT/TR with custom kernels) [Source](https://arxiv.org/abs/2602.01613), TensorGPT [Source](https://arxiv.org/abs/2307.00526) or the original TT-LoRA paper [Source](https://arxiv.org/abs/2408.01008).

#### Problems found in TT-LLM (the main negative result)
Paper: "Rethinking the Role of Tensor Decompositions in Post-Training LLM Compression" [Source](https://arxiv.org/abs/2606.03465).
- The paper has no table at matched bits either. An example from it: TT on one GPT-J feed-forward block saves 2.3% and moves C4 perplexity from 11.71 to 12.35 [Source](https://arxiv.org/abs/2606.03465).
- TT is applied to raw weights: no mode permutation, no activation weighting, no calibration. Order is 12 and rank 64 in the driver [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/notebooks/second_stage/run_exp.py#L60-L70).
- TD-MoE is run with `whitening_mode="none"` hard-coded, so the method's main component is off [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/modular_compression_experiment.py#L1650-L1668).
- A second TT class runs TT-SVD on the 2d separate modes and then merges pairs, so it also truncates bonds that the MPO parameter count does not charge for [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/tt_llm/tensor_utils.py#L165-L227).
- **Head axis (confirmed by reading):** the Tucker attention path takes Q/K/V weights as (hidden_in, heads × head_dim) [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/modular_compression_experiment.py#L1416-L1432). Hugging Face stores them as (heads × head_dim, hidden) because `q_proj = nn.Linear(hidden, heads × head_dim)` [Source](https://github.com/huggingface/transformers/blob/a4609052430032ce013f16f13701d49009257660/src/transformers/models/llama/modeling_llama.py#L219-L221). The view therefore splits the residual-stream axis, not the heads. Another file of the same repo uses the correct layout [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/head_decomp_methods.py#L28-L60).
- TensorLLM has the same problem for Llama-2 [Source](https://github.com/guyuxuan9/TensorLLM/blob/90020686ed3932ced3788a73f46c594d6201108b/src/laser/llama2_laser.py#L160-L168) and GPT-J [Source](https://github.com/guyuxuan9/TensorLLM/blob/90020686ed3932ced3788a73f46c594d6201108b/src/laser/gptj_laser.py#L137-L143). It fails silently because heads × head_dim equals the hidden size in both models.
- Correct and reusable: it handles the two different expert layouts explicitly [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/modular_compression_experiment.py#L1606-L1623), and `td_moe.py` (610 lines) is a clean HOSVD module with a budget-constrained rank search [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/td_moe.py#L228).

#### Problems found in the official TD-MoE code
- **Calibration:** the hook loop visits only the selected layers, starting from cached embedding outputs [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/data_collection.py#L132). The caller passes only those layers [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/run_covariances.py#L46-L49). The first selected layer (6 in the Qwen2 20% config) is thus fed raw embeddings, and skipped layers are never applied.
- **"Gradient" covariance:** it is built from a random cotangent (`torch.randn_like`), not from a loss gradient [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/data_collection.py#L204-L205).
- **Whitening direction:** inputs are multiplied by the Cholesky factor of the input covariance, but outputs by an inverse factor [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/tucker_decomposition.py#L118-L140).
- **`k` is ignored:** `run.py` never passes `--k` to the whitening step, so the configured expert rank has no effect [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/run.py#L149-L165).
- **The ratio covers only hand-picked layers.** The Qwen2 "0.2" config lists 6 of 28 layers [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/configs/qwen2/qwen2_0.2.yaml#L21-L22).
- **Runtime:** the layer keeps extra unabsorbed inverse factors as buffers and loops over the expert rank in Python [Source](https://github.com/ust-xu/TD-MoE/blob/4b93f43e03c1b371e9568d5e245db9141a12f1b0/src/modeling/modeling_tucker_mixtral.py#L50-L127).

#### Other bugs and gaps
- `smarthi/compactifAI` replaces only `nn.Linear` modules [Source](https://github.com/smarthi/compactifAI/blob/b524693bb5315fba550ca334dcd99cfdb5f2fda1/src/quantum_tensors/modeling/tensorize.py#L45-L48) and its README says every expert projection becomes an MPO [Source](https://github.com/smarthi/compactifAI/blob/b524693bb5315fba550ca334dcd99cfdb5f2fda1/README.md#L183-L188). In Transformers the gpt-oss experts are fused 3-D parameters, not `nn.Linear` [Source](https://github.com/huggingface/transformers/blob/a4609052430032ce013f16f13701d49009257660/src/transformers/models/gpt_oss/modeling_gpt_oss.py#L68-L79), so the experts would be skipped.
- The lbannb MPO layer densifies when a batch has 32 or more tokens [Source](https://github.com/lbannb/LLM_Compression_Demo/blob/1c1a971705c6ce203b961148d26dae38dd416fb3/src/llm_compression_demo/build_compressed_model.py#L104-L108).
- `tt-linear-pytorch` runs the SVD in the checkpoint dtype, so a bf16 checkpoint needs a manual cast first [Source](https://github.com/mohamed-bal/tt-linear-pytorch/blob/aff03acf7a385b0e6c319c63b5f3252a012527ca/src/tt_linear/core.py#L237-L266).

#### The one clean MPO-versus-SVD comparison
On SmolLM2-135M at equal stored size, SVD has lower error on about 97% of the matrices. With 14 matrices replaced at 50%, perplexity is 23.44 for SVD, 32.53 for MPO and 27.79 for gates+MPO, against 17.10 originally. SVD also wins at 75% and 90% [Source](https://github.com/FanXuTheRealOne/llm-entanglement-compression/blob/3e66418aed0ddab1c6a153dd5553366f1cf561dc/README.md).

#### Adapters and training-time tensor methods (not post-training compression)

| Repo | What it is |
|---|---|
| yifanycc/loretta (40★, 2025-01-09, GPL-3.0) [Source](https://github.com/yifanycc/loretta/tree/c66bbb3fe0a717d04dd02e4c5278bf2b61016348) | TT adapters; rebuilds the full matrix [Source](https://github.com/yifanycc/loretta/blob/c66bbb3fe0a717d04dd02e4c5278bf2b61016348/loretta/loretta/tensor_layers/layers.py#L179-L184) |
| lanl/TTLoRAMoE (8★, 2025-05-08, BSD-3) [Source](https://github.com/lanl/TTLoRAMoE/tree/f2c87e05a39c4802456c92e292d7bd6de7c496f5) | TT-LoRA with both a contraction and a reconstruction path [Source](https://github.com/lanl/TTLoRAMoE/blob/f2c87e05a39c4802456c92e292d7bd6de7c496f5/TTLoRAWrapper_utils.py#L138-L312); paper [Source](https://arxiv.org/abs/2504.21190) |
| quanta-fine-tuning/quanta (42★, 2025-11-18, Apache-2.0) [Source](https://github.com/quanta-fine-tuning/quanta/tree/14f02f431278e1c2c74f9cf46b6c8418caf2b06c) | Quantum-circuit-like adapter through opt_einsum; base model frozen [Source](https://github.com/quanta-fine-tuning/quanta/blob/14f02f431278e1c2c74f9cf46b6c8418caf2b06c/quanta/quanta/tuners/quanta.py#L250-L486) |
| ziyangjoy/CoMERA (9★, 2024-10-25, no license) [Source](https://github.com/ziyangjoy/CoMERA/tree/8583b35da3286d0d00ad1eb442d8c97b21adba68) | Rank-adaptive tensor training of a 6-encoder Transformer on MNLI only |
| tensorgi/TPA (466★, 2026-09-04, MIT) [Source](https://github.com/tensorgi/TPA/tree/c276c80d5ad807881dedb4707d8d3c20b4e97ec6) | Tensor-product attention, trained from scratch, with Triton decode kernels [Source](https://github.com/tensorgi/TPA/tree/c276c80d5ad807881dedb4707d8d3c20b4e97ec6/decode) |
| KhrulkovV/tt-pytorch (59★, 2020-07-06, no license) [Source](https://github.com/KhrulkovV/tt-pytorch/tree/3182e8d90fb4c4473b66105159e54486562b6e33) | TT-embeddings; forward rebuilds the full table, the efficient gather is commented out [Source](https://github.com/KhrulkovV/tt-pytorch/blob/3182e8d90fb4c4473b66105159e54486562b6e33/t3nsor/layers.py) |
| facebookresearch/FBTT-Embedding (193★, 2022-05-15, MIT) [Source](https://github.com/facebookresearch/FBTT-Embedding/tree/b95947ccd32cf9ab851242cc606562f2a74d9efa) | TT embeddings for recommendation models, with custom kernels |

### Inferences
- **The negative result is real but narrow.** TT-LLM tests high-order TT at small rank on raw weights. It does not test low-order MPO, permutation, activation-weighted truncation or whitened TD-MoE. A careful study of those would be new. The SmolLM2 result suggests that plain MPO will still lose to SVD in weight error.
- **TD-MoE's published numbers may not come from the published code.** Setting k=8 on 6 of 28 layers removes about 86.5% of those layers' expert parameters, or about 18.5% overall, by my own recomputation. That matches the paper's "20%" row better than the released configuration does. The authors should be asked before relying on it.
- An order-2 MPO is exactly a sum of Kronecker products, so Krony-PT's Van Loan routine is an order-2 MPO solver.
- Code with no license is all-rights-reserved by default, so it should not be copied. This includes TT-LLM, the SmolLM2 code, MoBE and saten: re-implement from the paper or ask for a license.

### Gaps
- No bug above was confirmed by running code.
- D2MoE (88★, Apache-2.0) and TensorPEFT (AGPL-3.0) were cloned but not read. For MoBE only the training script and README were read.
- Whether TD-MoE's paper results used different, unreleased settings is unknown.
- "No public code" means not found by GitHub search and by link search in the papers; private or renamed repos could exist.

## 2. Which general tensor libraries support autograd, GPU, bf16 and efficient MPO layers?

### Takeaway
None of them offers a ready MPO linear layer that is documented for bf16 and fast for batched tokens. torchTT is the best base for algorithms (rounding, AMEn/DMRG), and plain PyTorch is enough for the layer itself.

### Cited Findings

| Library (stars, last commit, license) | PyTorch autograd + GPU | MPO layer | Notes |
|---|---|---|---|
| **torchTT** (89★, 2026-12-06, MIT) [Source](https://github.com/ion-g-ion/torchTT/tree/678931832613bad313090a3ef3167a2a1f9fc7da) | Yes | `LinearLayerTT`, streaming tensordot over trailing modes [Source](https://github.com/ion-g-ion/torchTT/blob/678931832613bad313090a3ef3167a2a1f9fc7da/torchtt/nn.py#L314-L380) | Layer only has random init. `mat_to_tt` builds cores from a matrix [Source](https://github.com/ion-g-ion/torchTT/blob/678931832613bad313090a3ef3167a2a1f9fc7da/torchtt/_decomposition.py#L228-L256). `CompressedTTLayer` keeps activations in TT form and truncates by SVD [Source](https://github.com/ion-g-ion/torchTT/blob/678931832613bad313090a3ef3167a2a1f9fc7da/torchtt/nn.py#L383-L465) |
| **tensorly-torch** (84★, 2026-08-12, BSD-3) [Source](https://github.com/tensorly/torch/tree/25c915d554476d62dfc80c91de8e50fcd3d13542) | Yes | `FactorizedLinear` with BlockTT | `from_linear` defaults to `implementation="reconstructed"`, which rebuilds W [Source](https://github.com/tensorly/torch/blob/25c915d554476d62dfc80c91de8e50fcd3d13542/tltorch/factorized_layers/factorized_linear.py#L132-L140). The factorized path is a single einsum [Source](https://github.com/tensorly/torch/blob/25c915d554476d62dfc80c91de8e50fcd3d13542/tltorch/functional/factorized_linear.py#L39-L60). Latest PyPI release is from 2024-06 [Source](https://pypi.org/project/tensorly-torch/) |
| **tensorly** (1697★, 2026-12-23, BSD-3) [Source](https://github.com/tensorly/tensorly/tree/d819e9acc4fb4150bdd26e2209464dd09801b60e) | Via backend | No layer | `tensor_train_matrix` pairs modes correctly before TT-SVD [Source](https://github.com/tensorly/tensorly/blob/d819e9acc4fb4150bdd26e2209464dd09801b60e/tensorly/decomposition/_tt.py#L87-L146); also Tucker/HOOI |
| **tntorch** (313★, 2024-05-23, LGPL-3.0) [Source](https://github.com/rballester/tntorch/tree/6be3903e37d30d13da4600d493dcf0e92016c01e) | Yes | `TTMatrix` + `tt_multiply` [Source](https://github.com/rballester/tntorch/blob/6be3903e37d30d13da4600d493dcf0e92016c01e/tntorch/matrix.py#L420-L448) | No commits since 2024; used by TT-LLM |
| **TensorKrowch** (52★, master at 2025-01-10, MIT) [Source](https://github.com/joserapa98/tensorkrowch/tree/2a95c16bad87ec537ebcc8665c2e5a546d123875) | Yes | `MPO` network class [Source](https://github.com/joserapa98/tensorkrowch/blob/2a95c16bad87ec537ebcc8665c2e5a546d123875/tensorkrowch/models/mpo.py#L21) | `mat_to_mpo` with rank, energy or cutoff truncation [Source](https://github.com/joserapa98/tensorkrowch/blob/2a95c16bad87ec537ebcc8665c2e5a546d123875/tensorkrowch/decompositions/svd_decompositions.py#L165); built for MPS machine learning; newer work is on other branches |
| **quimb** (684★, 2026-12-17, Apache-2.0) [Source](https://github.com/jcmgray/quimb/tree/c1da4280e54655c531b5ae6e1f2a2173e1d949e5) | Via backend, `pack`/`unpack` [Source](https://github.com/jcmgray/quimb/blob/c1da4280e54655c531b5ae6e1f2a2173e1d949e5/quimb/tensor/interface.py#L34-L63) | No layer | `MatrixProductOperator.from_dense` [Source](https://github.com/jcmgray/quimb/blob/c1da4280e54655c531b5ae6e1f2a2173e1d949e5/quimb/tensor/tn1d/core.py#L4667-L4680). The only library where I found an explicit bf16 mention [Source](https://github.com/jcmgray/quimb/blob/c1da4280e54655c531b5ae6e1f2a2173e1d949e5/quimb/tensor/decomp.py#L554) |
| **cotengra** (255★, 2026-12-09, Apache-2.0) [Source](https://github.com/jcmgray/cotengra/tree/6d7f7578b6d6aaffe7cd4487f8c45992446b63fe) | Path search only | No | Good for contraction-order search |
| **opt_einsum** (999★, 2026-11-28, MIT) [Source](https://github.com/dgasmith/opt_einsum/tree/7d5959b27df7bdecc5be66fe60408e541ded9af7) | Works on torch tensors | No | Enough for chains |
| **cuTensorNet / cuQuantum** (515★, 2026-12-14, BSD-3 Python layer) [Source](https://github.com/NVIDIA/cuQuantum/tree/5caba3a80881b64a03976e6cd7d379044ec9f446) | Yes: `contract()` is wrapped as an autograd function for torch [Source](https://github.com/NVIDIA/cuQuantum/blob/5caba3a80881b64a03976e6cd7d379044ec9f446/python/cuquantum/tensornet/tensor_network.py#L1586-L1594) | No | Decompositions accept only float32/64 and complex [Source](https://github.com/NVIDIA/cuQuantum/blob/5caba3a80881b64a03976e6cd7d379044ec9f446/python/cuquantum/tensornet/_internal/decomposition_utils.py#L24) |
| **t3f** (228★, 2021-04-06, MIT) [Source](https://github.com/Bihaqo/t3f/tree/8096b3883867087206f44e32a99d8ab19255dc25) | No, TensorFlow | Yes | Unmaintained since 2021 |
| **ITensors.jl** (691★) [Source](https://github.com/ITensor/ITensors.jl/tree/6e8a243a5703cd25d12029d1cc8385d8c84c36e2), **ITensorMPS.jl** (90★) [Source](https://github.com/ITensor/ITensorMPS.jl/tree/90a776e540a9d0a73ed7643b98dcb9e66e62f3de), both Apache-2.0, 2026-12 | Julia | No | Good for offline checks, not for a PyTorch pipeline |
| **TeNPy** (509★, 2026-12-26, Apache-2.0) [Source](https://github.com/tenpy/tenpy/tree/2f2b1e56523702b880de6cb9f5b72dbc35caeebb) | No | No | Physics DMRG |
| **block2** (137★, 2026-12-22, GPL-3.0) [Source](https://github.com/block-hczhai/block2-preview/tree/bbf8a39707f648cb8b79421e62b32bcfaf678e9b) | No | No | Quantum-chemistry DMRG; GPL limits reuse |

- PEFT ships LoHa and LoKr (Kronecker) tuners, but no tuner named TT, LoRETTA or MetaTT [Source](https://github.com/huggingface/peft/tree/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners).
- `mem-efficient-blr` (5★, 2025-12-26, no license) has Triton kernels for low-rank, Monarch and BLAST layers, including fp16 low-rank kernels [Source](https://github.com/pabillam/mem-efficient-blr/blob/d3e02c1741bdc824c5112b55472ca5f5ca300b6c/triton_funcs/low_rank_kernels.py#L74-L118). Paper: [Source](https://arxiv.org/abs/2512.20861).

### Inferences
- **bf16:** every library calls LAPACK/cuSOLVER-style SVD, which needs float32 or float64. The workable rule is: decompose in fp32/fp64, store and apply cores in bf16.
- **Why a library layer is slow at LLM ranks.** Contracting an MPO chain token by token uses core k for N/m_k separate multiplications, where m_k is its mode size. My calculation for a 4096 × 4096 matrix at **equal parameter count**:

| Budget | SVD MACs/token | MPO 64×64, order 2 | MPO 16³, order 3 | MPO 8⁴, order 4 |
|---|---|---|---|---|
| 50% | 8.4M (0.5× dense) | 537M (32× dense) | 2,147M (128×) | 4,295M (256×) |
| 25% | 4.2M (0.25×) | 268M (16×) | 1,074M (64×) | 2,148M (128×) |
| 10% | 1.7M (0.1×) | 107M (6.4×) | 419M (25×) | 856M (51×) |

- For order 2 with mode 64, a streamed MPO is cheaper than the dense matrix only below about 1/64 of the dense parameters. At practical ratios an MPO saves **memory, not arithmetic**. This agrees with the lbannb choice to densify for 32 or more tokens. It is the central systems problem for this project and a natural HPC contribution.

### Gaps
- bf16 behaviour was not tested in any library. A missing mention in the source is not proof that it fails.
- Whether cuTensorNet contraction (not decomposition) accepts half precision was not established.
- cotengra, ITensor, TeNPy and block2 were checked for status and license only.

## 3. Which baseline repositories are usable today?

### Takeaway
Use LowRankArena for SVD-family baselines, llm-compressor or GPTQModel for quantization, REAP for MoE pruning and lm-evaluation-harness for scoring. The original SVD repos are pinned to old Transformers versions and Llama-1/2-era models.

### Cited Findings

#### LowRankArena: the most valuable find
`Zishan-Shao/lowrankarena` (12★, 2026-10-02, MIT) [Source](https://github.com/Zishan-Shao/lowrankarena/tree/298842c6932263b2ced83cf7c8763b00cfd1b1e2), paper [Source](https://arxiv.org/abs/2608.26389), with hosted checkpoints and results [Source](https://huggingface.co/Duke-CEI-SVD/LowRankArena).
- It compares methods at the same parameter keep ratio with the same evaluation scripts. WikiText-2 perplexity from its README [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/README.md):

| Method | Llama-3.1-8B, keep 80% | keep 60% | Qwen3-8B-Base, keep 80% | keep 60% |
|---|---|---|---|---|
| Dense | 6.24 | 6.24 | 7.00 | 7.00 |
| MoDeGPT | 9.01 | 24.50 | 10.34 | 18.40 |
| ZS-SVD | 9.78 | 48.02 | not listed | not listed |
| AA-SVD | 14.82 | 15.96 | not listed | not listed |
| SVD-LLM v1 | 14.83 | 199.84 | 11.08 | 20.44 |
| Basis Sharing | 15.61 | 82.96 | 11.05 | 18.59 |
| DoBi-SVD | 556.59 | 987.51 | 51.21 | 107.63 |
| ASVD | 2011.38 | 22684.63 | 11.88 | 1359.38 |

- Only AA-SVD, GFW-SVD, Swift-SVD and ZS-SVD can be **re-run** end to end through its command line; the other methods are blocked at the planning stage [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/compress/README.md). Hosted checkpoints cover the rest.
- Its environment is pinned to Transformers 4.57.6 and vLLM 0.18.1. Some hosted files may require accepting access conditions [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/README.md).

#### Individual repos

| Repo (stars, last commit, license) | Models in the code | Status |
|---|---|---|
| SVD-LLM (309★, 2025-08-27, Apache-2.0) [Source](https://github.com/AIoT-MLSys-Lab/SVD-LLM/tree/7538cca98880ff312a79a16252aab5a7b480fbe9) | Branches for Llama, Vicuna, Mistral, OPT [Source](https://github.com/AIoT-MLSys-Lab/SVD-LLM/blob/7538cca98880ff312a79a16252aab5a7b480fbe9/SVDLLM.py#L25-L27) | Pinned to Transformers 4.35.2 [Source](https://github.com/AIoT-MLSys-Lab/SVD-LLM/blob/7538cca98880ff312a79a16252aab5a7b480fbe9/requirements.txt#L5). Attention rank is `hidden × ratio / 2`, which assumes square projections [Source](https://github.com/AIoT-MLSys-Lab/SVD-LLM/blob/7538cca98880ff312a79a16252aab5a7b480fbe9/component/svd_llama.py#L130) |
| Basis_Sharing (26★, 2026-11-22, Apache-2.0) [Source](https://github.com/TUDa-HWAI/Basis_Sharing/tree/62b0f0a59eca96a5e87ce1fd84302ecbd1f61085) | GPT-2, Llama-2, OPT, Mistral [Source](https://github.com/TUDa-HWAI/Basis_Sharing/blob/62b0f0a59eca96a5e87ce1fd84302ecbd1f61085/model_factory.py#L25-L31) | Research code |
| Dobi-SVD (54★, 2025-10-18, MIT) [Source](https://github.com/wangqinsi1/Dobi-SVD/tree/220ab55026dccfa520b68130d8ce88736a24e055) | Llama-1/2, 7B and 13B checkpoints [Source](https://github.com/wangqinsi1/Dobi-SVD/blob/220ab55026dccfa520b68130d8ce88736a24e055/readme.md#L94-L98) | Research code |
| MoDeGPT | No official repo found. Third-party: cbacary (9★, 2026-08-31, **no license**) tested on OPT, Llama-2-7B, Llama-3-8B [Source](https://github.com/cbacary/MoDeGPT/blob/926f6c044cf3aa49467a9bfa06b17934700b38be/README.md#L51); it extends XinruiXiong/MoDeGPT (1★, no license) [Source](https://github.com/XinruiXiong/MoDeGPT/tree/62f501f902dbd98b4387a2a75227a272715c1539) | Usable as a reference only |
| SliceGPT (470★, 2026-09-10, MIT) [Source](https://github.com/microsoft/TransformerCompression/tree/183cd92d8469bf3f1e979585a08dc382692bfbed) | Llama, OPT, Phi-2, Phi-3 adapters [Source](https://github.com/microsoft/TransformerCompression/tree/183cd92d8469bf3f1e979585a08dc382692bfbed/src/slicegpt/adapters) | Still receives commits; no Qwen or MoE adapter |
| **llm-compressor** (4056★, 2026-12-24, Apache-2.0) [Source](https://github.com/vllm-project/llm-compressor/tree/aec885d3cdb5df4ffabafeff0b109449e7148bcd) | README lists Qwen3.5/3.8, Qwen4 MoE and GLM-5.3 work [Source](https://github.com/vllm-project/llm-compressor/blob/aec885d3cdb5df4ffabafeff0b109449e7148bcd/README.md) | Very active. Includes a REAP example [Source](https://github.com/vllm-project/llm-compressor/tree/aec885d3cdb5df4ffabafeff0b109449e7148bcd/examples/reap_expert_pruning). No SVD or tensor modifier in its list [Source](https://github.com/vllm-project/llm-compressor/tree/aec885d3cdb5df4ffabafeff0b109449e7148bcd/src/llmcompressor/modifiers) |
| **GPTQModel** (1323★, 2026-12-28, Apache-2.0 AND MIT) [Source](https://github.com/ModelCloud/GPTQModel/tree/85c774ddaa14e6ec84d7c4030ed4bea33375ad15) | Separate definitions for llama, qwen3, qwen3_moe, gpt_oss and many more [Source](https://github.com/ModelCloud/GPTQModel/tree/85c774ddaa14e6ec84d7c4030ed4bea33375ad15/gptqmodel/models/definitions) | Very active |
| AutoAWQ (2341★, 2025-05-11, MIT) [Source](https://github.com/casper-hansen/AutoAWQ/tree/88e4c76b20755db275574e6a03c83c84ba3bece5) | — | **Archived**; README says deprecated and points to llm-compressor [Source](https://github.com/casper-hansen/AutoAWQ/blob/88e4c76b20755db275574e6a03c83c84ba3bece5/README.md) |
| QTIP (212★, 2025-06-21, **GPL-3.0**) [Source](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0) | Llama scripts [Source](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama) | Inactive; authors point to YAQA [Source](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/README.md) |
| AQLM (1337★, 2026-02-26, Apache-2.0) [Source](https://github.com/Vahe1994/AQLM/tree/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2) | Prequantized models listed in README | Low activity |
| HQQ (970★, 2026-12-12, Apache-2.0), now at `dropbox/hqq` [Source](https://github.com/dropbox/hqq) | HF wrappers for llama, mistral, mixtral, phi [Source](https://github.com/mobiusml/hqq/tree/a658cda516b2f755d7afef848b58651202eb2a48/hqq/models/hf) | Active, calibration-free |
| **REAP** (562★, 2026-04-17, Apache-2.0) [Source](https://github.com/CerebrasResearch/reap/tree/1970473c51ca3caeb98c10392f15b3a08a672974) | Qwen3-MoE, Llama-4, Mixtral, DeepSeek-V2, Ernie-4.5, GLM-4 MoE; **no gpt-oss entry** [Source](https://github.com/CerebrasResearch/reap/blob/1970473c51ca3caeb98c10392f15b3a08a672974/src/reap/model_util.py#L8-L110) | Pinned to vLLM 0.10.0 and Transformers 4.55.0 [Source](https://github.com/CerebrasResearch/reap/blob/1970473c51ca3caeb98c10392f15b3a08a672974/pyproject.toml#L19-L23) |
| **lm-evaluation-harness** (14762★, 2026-12-21, MIT) [Source](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f) | HF, vLLM and SGLang backends [Source](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/models) | Very active; custom backends and metrics can now be plugins [Source](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/README.md) |

- FlashSVD (20★, 2026-08-26, MIT) is an inference runtime for SVD-compressed models [Source](https://github.com/Zishan-Shao/FlashSVD/tree/dd1a433d1efe35d61ae49d901b1ddc653cf98f03).

### Inferences
- SVD baselines are much weaker on Llama-3.1 than on Llama-1 (SVD-LLM at 80%: 14.83 versus 7.88). A tensor method that beats SVD-LLM on Llama-3.1 has therefore not beaten the state of the art. **MoDeGPT and ZS-SVD at 80%, and AA-SVD at 60%, are the baselines to beat.**
- A fair comparison also needs a quantization baseline at equal **bits**. I found no tensor repo that reports one alongside SVD at equal bits.

### Gaps
- LowRankArena's numbers are the authors' own; I did not recompute them or open the hosted files.
- I did not check whether REAP works with gpt-oss through llm-compressor's example.
- SVD-LLM's repo cites the V2 paper, but I did not check whether the V2 algorithm is in the code.

## 4. How can a TT or low-rank linear layer be served?

### Takeaway
Start with a Hugging Face custom model run through vLLM's Transformers backend: it needs no vLLM changes, and LowRankArena already serves SVD models this way. Move to a vLLM plugin when speed or tensor parallelism matters.

### Cited Findings

#### Hugging Face Transformers (5.27.1)
- `register_quantization_config` and `register_quantizer` accept out-of-tree methods [Source](https://github.com/huggingface/transformers/blob/a4609052430032ce013f16f13701d49009257660/src/transformers/quantizers/auto.py#L306-L335).
- Expert weights are fused 3-D parameters, and **the layouts differ**. gpt-oss: (experts, hidden, 2 × inter) with gate and up columns interleaved [Source](https://github.com/huggingface/transformers/blob/a4609052430032ce013f16f13701d49009257660/src/transformers/models/gpt_oss/modeling_gpt_oss.py#L74-L82). Qwen3-MoE: (experts, 2 × inter, hidden) [Source](https://github.com/huggingface/transformers/blob/a4609052430032ce013f16f13701d49009257660/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L211-L221).
- LowRankArena's per-architecture model file is only 31 lines [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/src/modeling/llama/modeling_lowrank_llama.py), on top of a shared 107-line module that swaps layers by name [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/src/modeling/common.py#L8-L107).

#### vLLM (0.36.0)
| Route | Evidence | What it needs |
|---|---|---|
| **A. Transformers backend** | `model_impl="transformers"` with `auto_map.AutoModel` in `config.json` [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/docs/models/supported_models.md#L46-L68) | Attention must call `ALL_ATTENTION_FUNCTIONS`; MoE blocks need an `experts` attribute [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/docs/models/supported_models.md#L73-L100) |
| **B. Custom quantization method** | `@register_quantization_config("name")` [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/layers/quantization/__init__.py#L66-L108) | Implement `create_weights` and `apply` [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/layers/quantization/base_config.py#L26-L60) |
| **C. Out-of-tree model** | `ModelRegistry.register_model` [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/models/registry.py#L1358-L1405) called from a `vllm.general_plugins` entry point [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/docs/design/plugin_system.md) | A full model class per architecture |
| **D. Replace a layer class globally** | `register_oot` on pluggable layers, which include all linear layers [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/custom_op.py#L83-L106) [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/layers/linear.py#L257) | Affects every linear layer in the process |

- In route A, vLLM replaces each `nn.Linear` child with its own linear class [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/models/transformers/base.py#L773-L786) and allocates any other raw parameter as is [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/models/transformers/base.py#L988-L1014). Without a tensor-parallel plan it shards what it can and replicates the rest [Source](https://github.com/vllm-project/vllm/blob/7e3a2fe06ceafa780c8811fb5e16ae2e8638f09d/vllm/model_executor/models/transformers/base.py#L656-L670).
- LowRankArena uses route A for its speed tests [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/src/vllm/benchmark_vllm_svdllm.py#L75-L90).
- `vllm-hust-slicegpt` (0★, 2026-12-26, Apache-2.0) is a working example of route C: a 41-line plugin [Source](https://github.com/vLLM-HUST/vllm-hust-slicegpt/blob/2cceb7ac36ffce5b1a9760320e47926607e534b7/packages/runtime/src/vllm_hust_slicegpt/plugin.py) plus about 550-625 lines per architecture [Source](https://github.com/vLLM-HUST/vllm-hust-slicegpt/blob/2cceb7ac36ffce5b1a9760320e47926607e534b7/packages/runtime/src/vllm_hust_slicegpt/models/llama.py). It is limited to one GPU, eager mode and unquantized weights [Source](https://github.com/vLLM-HUST/vllm-hust-slicegpt/blob/2cceb7ac36ffce5b1a9760320e47926607e534b7/README.md).
- `compressed-tensors` compressors are registered classes tied to a `QuantizationScheme` [Source](https://github.com/vllm-project/compressed-tensors/blob/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/compressors/base.py#L38-L60). No low-rank or TT format is present in the format list [Source](https://github.com/vllm-project/compressed-tensors/blob/c5128863a2cbd301f02905a0a5e7b241d78f9b38/src/compressed_tensors/compressors/format.py).

#### SGLang (1.0.1)
- `SGLANG_EXTERNAL_MODEL_PACKAGE` loads model classes from an external package through `EntryClass` [Source](https://github.com/sgl-project/sglang/blob/38eaf91baea2efb4d041c064c6c8e7d8f6602972/python/sglang/srt/models/registry.py#L128-L169).
- Quantization methods are a plain dictionary, with no registration function in that file [Source](https://github.com/sgl-project/sglang/blob/38eaf91baea2efb4d041c064c6c8e7d8f6602972/python/sglang/srt/layers/quantization/__init__.py#L174-L182).
- It also has a Transformers fallback that swaps `nn.Linear` [Source](https://github.com/sgl-project/sglang/blob/38eaf91baea2efb4d041c064c6c8e7d8f6602972/python/sglang/srt/models/transformers.py#L786-L800).

#### llama.cpp
- There is no plugin route. A new model needs a conversion class, an architecture entry and a graph [Source](https://github.com/ggml-org/llama.cpp/blob/96585a55b40f7262bffabb0093e13ed3de24f4e7/docs/development/HOWTO-add-model.md).
- The LoRA path always computes the full base product first and then adds B(A x), so it cannot stand in for a pure low-rank layer [Source](https://github.com/ggml-org/llama.cpp/blob/96585a55b40f7262bffabb0093e13ed3de24f4e7/src/llama-graph.cpp#L1969-L2011).

### Inferences
- **SVD through route A is almost free**: two `nn.Linear` layers. **MPO through route A works but is slow**, because of the arithmetic in section 2; use it for accuracy, not for speed claims.
- **MPO tensor parallelism is simple in one case.** Slicing the first core along its output mode gives a contiguous output shard, and slicing along its input mode gives an input shard, if that mode is divisible by the number of GPUs. No repo does this.
- Route B looks best for a fast MPO kernel, because it keeps vLLM's own model code. Two complications: vLLM fuses Q, K and V into one layer, so each needs its own cores, and MoE experts do not go through the linear classes.
- In llama.cpp an SVD layer is two matrix products; an MPO also needs reshape and permute steps. I would leave llama.cpp out of the first version.

### Gaps
- None of these routes was executed.
- I did not trace how vLLM treats an unknown `quant_method` in `config.json` when Transformers does not know it either.
- I did not read vLLM's fused MoE kernels, so the effort for factorized experts is uncertain.

## 5. What software stack should the project use, and what must be written?

### Takeaway
Reuse the evaluation, baseline and serving layers; write the tensor core yourself in plain PyTorch. I estimate about 3,000-4,500 lines of custom code without GPU kernels, and 1,000-2,500 more for a fast MPO kernel.

### Cited Findings
Size references used for the estimate:
- A complete MPO layer with TT-SVD and streaming forward: 266 lines [Source](https://github.com/mohamed-bal/tt-linear-pytorch/blob/aff03acf7a385b0e6c319c63b5f3252a012527ca/src/tt_linear/core.py) or 315 lines [Source](https://github.com/smarthi/compactifAI/blob/b524693bb5315fba550ca334dcd99cfdb5f2fda1/src/quantum_tensors/mpo.py).
- Expert Tucker with rank search: 610 lines [Source](https://github.com/brain-lab-research/TT-LLM/blob/9fe6a2ae44e2b16a3320fe56fb3595b018caf0a1/src/td_moe.py).
- Equal-budget menus and greedy allocation: 178 lines [Source](https://github.com/FanXuTheRealOne/llm-entanglement-compression/blob/3e66418aed0ddab1c6a153dd5553366f1cf561dc/code/complib.py).
- Effective bits-per-parameter accounting: 334 lines [Source](https://github.com/nzt108-dev/compression-capability-dissociation/blob/5a742ee537d7f7d4cffc293251e558dfd474f280/src/size.py).
- vLLM adapter for low-rank checkpoints: 268 lines [Source](https://github.com/Zishan-Shao/lowrankarena/blob/298842c6932263b2ced83cf7c8763b00cfd1b1e2/src/vllm/vllm_adapter.py).
- Triton low-rank kernels: about 450 lines [Source](https://github.com/pabillam/mem-efficient-blr/blob/d3e02c1741bdc824c5112b55472ca5f5ca300b6c/triton_funcs/low_rank_kernels.py).

### Inferences

#### Recommended stack
| Layer | Choice | Reason |
|---|---|---|
| Models | PyTorch + Transformers 5.x | Fused experts are the current layout; older repos assume separate experts |
| Decomposition | Own code; torchTT for rounding and as a cross-check; quimb for small exact tests | MIT and Apache-2.0, both active |
| Contraction order | opt_einsum; cotengra only for non-chain networks | A chain has few sensible orders |
| SVD baselines | LowRankArena checkpoints and protocol | Matched budgets, MIT |
| MoE baselines | REAP; MoBE re-run separately | MoBE has no license |
| Quantization | llm-compressor, GPTQModel | Active, wide model support |
| Evaluation | lm-evaluation-harness | Standard; plugin support |
| Serving | vLLM route A first, then route B | See section 4 |

Avoid as dependencies: AutoAWQ (archived), t3f (TensorFlow), tntorch (LGPL, inactive), block2 and QTIP (GPL).

#### What to write from scratch
| Component | Lines (estimate) |
|---|---|
| MPO/Tucker/SVD layers with one interface, fp32 decomposition, bf16 application, densify switch | 500-700 |
| Activation-weighted truncation (input and output covariances) and ALS refinement | 500-800 |
| Correct sequential calibration, streaming through all layers, with expert routing | 400-600 |
| Budget accounting in bits and global rank allocation shared by SVD, MPO and Tucker | 300-500 |
| Expert adapters for the gpt-oss and Qwen3-MoE layouts | 300-400 |
| Healing / distillation loop | 200-300 |
| HF packaging and vLLM route A | 300-500 |
| Tests | 500-700 |
| **Total without kernels** | **about 3,000-4,500** |
| Fast MPO kernel (CUDA or Triton) and vLLM route B | 1,000-2,500 |

#### Suggested order of work
1. Build the layer interface, bit accounting and tests, including a head-layout test and a check that calibration sees every layer.
2. Compare SVD, order-2 MPO, order-3 MPO and permuted MPO at equal bits on Llama-3.1-8B, using LowRankArena's protocol.
3. Stop or redirect if activation-weighted MPO does not come close to MoDeGPT or ZS-SVD at 80%.
4. Move to MoE experts, where the expert axis gives a real third mode; compare with REAP and MoBE.
5. Write a fast kernel only for a format that has already won on accuracy.

### Gaps
- Line counts are my estimates from the sizes above, not measurements.
- No memory or run-time figure for compressing a full model was measured.

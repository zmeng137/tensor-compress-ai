# Tensor networks for LLMs: theory (why TN should or should not work on weights) and non-weight-compression niches — state as of late December 2026

Scope: (A) theory of TN/TT/MPO structure in trained LLM weights; (B) other places TN can enter an LLM. Post-training weight-compression benchmarks, systems cost and the company Multiverse are covered in sibling notes. Tags: **[full]** = I read the PDF text (pdftotext); **[abs]** = abstract/first page only; **[snip]** = search-engine snippet or summary only; **[2nd]** = second-hand (number quoted by another paper); **[NPR]** = not peer reviewed (preprint, repo, blog). "Inference:" marks my own reasoning, not a source claim. arXiv IDs with 26xx prefixes are 2026 preprints.

---

## A1. Is there a structural or physical reason for trained LLM weights to have low operator entanglement (low TT/MPO rank) after reshaping (e.g. 4096 → 8×8×8×8)?

### Takeaway
No positive reason has been shown, and the direct measurements that exist say the opposite. Reshaping a trained weight matrix into an MPO gives a cut spectrum no better than (usually slightly flatter than) the ordinary row|column SVD spectrum. The cheap "free" gauges (permuting neurons, rotating the residual stream) change MPO error by about 0.01. Low-rank or area-law structure does show up in other objects: token–token attention matrices, fine-tuning updates stacked across layers, and stacks of relation operators. It does not show up in the pretrained weight matrices themselves.

### Cited Findings
- **Taxonomy: imposed vs mode-specific tensorisation.** A 2026 survey separates "mode-specific" tensorisation, where tensor modes carry meaning (position, head, layer), from "imposed" reshaping of an arbitrary index. It notes that a classical embedding table "carries no higher-order organization" (§4.2), calls the choice of tensorisation scheme "under-theorized", and says "a universal and generally applicable method for adaptive rank allocation is still missing" (§9.2). It lists as open whether "semantically meaningful tensor modes are more robust than imposed reshaping at scale" (§9.3). [full] [Survey 2608.30505](https://arxiv.org/abs/2608.30505)
- **Direct test of the MPO premise on 7–8B weights.** This is a pre-registered study, single-author, in cond-mat.dis-nn; v2 is dated 18 Dec 2026 and the paper says an autonomous research agent produced it [NPR] [full] ([Pre-registered tests, 2609.34292](https://arxiv.org/abs/2609.34292)). Its §3.1 regroups `up_proj` into 2-site form: Mistral-7B-v0.3 layer 16 (4096×14336 → 64×64 / 64×224) and Qwen3-8B layer 18.
  - **Rank needed for 98% of the Frobenius energy:** Mistral needs 3804 after regrouping vs 3713 for the original matrix. Qwen needs 3764 vs 3668. The authors' verdict: "The reshaped spectrum is flatter", and the MPO premise "died at stage-0".
  - **Per-row TT embedding (TensorGPT style):** bond dimension vs token surprisal gives r = 0.016 against a pre-registered threshold of ≥ 0.65. The best ratio was 0.644×, which is an inflation, with 94% of rows at the bond cap on GPT-2. On OPT-1.3B, 100% of the 50,272 rows sit at the cap.
  - **Attention decay with distance:** decay is stretched-exponential (12/16 heads, median layer, GPT-2-medium). A pure exponential wins in only 2/384 heads. A tight-binding cutoff at 3λ raises PPL from 23.71 to 46.47 (+96%).
  - **Wannier-type localising rotation:** s* = 0.054 ± 0.004, indistinguishable from PCA, random or identity rotations.
  - **Overall:** 17 of the 18 studies in its catalogue are negative. Conclusion: a reshaped weight/embedding matrix "carries no special low-entanglement structure to exploit".
- **Controlled comparison on all 210 matrices of SmolLM2-135M.** [NPR; numbers read through a summarising web fetch, not verbatim] [GitHub: llm-entanglement-compression](https://github.com/FanXuTheRealOne/llm-entanglement-compression)
  - **Normalised entropy S/S_max:**
    - SVD cut: 0.914 trained vs 0.956 Gaussian.
    - MPO cut: 0.932 trained, 0.938 row/column-shuffled, 0.940 Gaussian.
    - So on the MPO cut, trained weights are almost indistinguishable from shuffled or Gaussian ones.
  - **Mean relative error at equal storage (SVD / MPO):** 30% storage 0.673/0.749; 50% 0.521/0.611; 75% 0.362/0.450. MPO wins on only 3.8% / 3.3% / 1.9% of matrices.
  - **Free gauges:** permuting neurons or rotating the residual stream changes MPO error by ≤ ~0.01 (0.615 → 0.612).
  - **Perplexity at 50% storage**, gates counted in storage (baseline 17.10): SVD 23.44, MPO 32.53, gates+MPO 27.79.
  - **Entropy is useful for deciding *where* to compress:** 90% compression of linear weights with activation-aware SVD gives PPL 103.1 with uniform allocation vs 29.8 with entropy-based allocation (baseline 17.34).
- **"Artificial entanglement" of LLaMA 1B/8B fine-tuning** (Tulu3, OpenThoughts3). [full] [2601.06788](https://arxiv.org/abs/2601.06788)
  - The LoRA/FFT *updates* ΔW_Q and ΔW_V, read as MPS with local dimension 2, follow a **volume law** with a central dip ("entanglement valley"). A random Gaussian baseline is also volume law.
  - The token–token **attention matrices** follow an "area law with logarithmic corrections", robust to LoRA hyperparameters. The authors call this a "no-hair" property; it breaks at α = 4096.
  - The paper does not measure pretrained base weights.
- **Index ordering and the cost of storing a permutation (EinSort, MERL).** [full] [EinSort 2606.08565](https://arxiv.org/abs/2606.08565)
  - Index ordering "has received relatively little attention".
  - Full sorting makes a matrix nearly rank-1 (Lemma 2.1: sorted i.i.d. entries are ≈ rank ≤ 3). But storing the permutation costs ~18.6 bits/entry for 1024×1024 (row sorting alone 8.6 bits), which "often exceeds the memory footprint of the original tensors in FP16".
  - A shared sliced permutation costs ~0.35–1.4 bits/weight in their settings.
  - Inference: ordering freedom can move information into the permutation, but it does not create compressibility for free.
- **Mode-to-vertex permutation search.** TN structure/permutation search (TR with O(N!) candidate mappings; tnGPS; domain-aware TN-SS) permutes *modes* onto vertices, not entries within a mode. These methods have been shown at image/small-parameter scale. [full: [Li et al. 2206.06597](https://arxiv.org/abs/2206.06597); downloaded but only skimmed: [tnGPS 2402.02456](https://arxiv.org/abs/2402.02456), [2505.23537](https://arxiv.org/abs/2505.23537)]
- **Permutation-enhanced Kronecker compression (TQCompressor):** GPT-2 small, 81M vs 124M parameters, with distillation healing. [snip] [2401.16367](https://arxiv.org/abs/2401.16367)
- **The residual-stream orthogonal gauge exists in practice.** SliceGPT's "computational invariance" applies an orthogonal Q to the residual stream through RMSNorm, absorbed into adjacent weights. [abs + §3 theorem located by text search, not read in full] [SliceGPT 2401.15024](https://arxiv.org/abs/2401.15024)
- **Gauge freedom breaks naive channel-norm penalties.** Penalising operator norms channel by channel is "provably destabilized by gauge freedom"; the fix is a symmetric group-lasso ("GaugeLasso"). Compute compresses 148–255× on an algorithmic task. On character-level language modelling, the compressed models outperform a hand-designed baseline at equal FMA. [abs] [2609.07264](https://arxiv.org/abs/2609.07264)
- **Position paper (Hamreras, Singh, Orús, v2 Sep 2026) for weight correlations.** It argues trained weights should inherit the correlations of the data, so small bond dimensions may suffice. Its own experiments are MNIST-scale. Its control finds that "a dense layer of matched width develops comparable, if not slightly stronger, class-selective structure". [full] [2505.20132](https://arxiv.org/abs/2505.20132)
- **When does quantised-TT reshaping provably work?** Approximation theory (Ali & Nouy) shows Besov-smooth functions on an ordered grid embed in tensorised approximation classes, which justifies quantised-TT reshaping for smooth functions. [abs + intro] [2007.00118](https://arxiv.org/abs/2007.00118)
- **Low entanglement is a property of the *data* in this result.** Locally connected networks can fit/predict iff the *data* tensor has low entanglement under canonical partitions; the paper gives a feature-rearrangement preprocessing. [full] [Alexander et al. 2303.11249](https://arxiv.org/abs/2303.11249)
- **Topographic training losses.** Spatial-smoothness losses train GPT-Neo-125M and NanoGPT (10B FineWeb-Edu tokens) with BLiMP "comparable to" / "close to" baseline, and report lower effective dimensionality. They do not measure TT/MPO ranks. [partial read: results paragraph + methods] [TopoNets 2501.16396](https://arxiv.org/abs/2501.16396); also [TopoLM 2410.11516](https://arxiv.org/abs/2410.11516) [snip]
- **Hierarchical sparse+low-rank with reordering.** HSS uses a reverse Cuthill–McKee permutation to push large weights toward the diagonal before hierarchical (HSS) low-rank factorisation. [abs] [2601.07839](https://arxiv.org/abs/2601.07839)

### Inferences
- **The balanced 2-site MPO comparison is exactly a comparison of two matricisations.** Take a 4096×4096 matrix with sites (i1 j1), (i2 j2) of 64×64 each. Bond χ costs 2·4096·χ parameters, the same as rank-χ SVD. Both matricisations, rows|cols and (i1 j1)|(i2 j2), are 4096×4096 with equal Frobenius norm. For an i.i.d.-like bulk both give the same Marchenko–Pastur spectrum. So only the learned outliers decide the comparison, and those are low-rank with respect to rows|cols (A2), which favours SVD. This matches the measurements above.
- **More sites make it worse.** With 4 sites of 8×8 and bond χ, the cost is ≈128χ + 128χ²; interior cores scale with χ²d². There is no compensating structure unless the spectrum across interior cuts decays much faster. Nobody has shown that it does.
- **A physicist's "area law" needs locality, and weights have none.** Weight indices are neurons whose order is arbitrary up to permutation (and up to rotation for the residual stream). Locality would have to be created: by training-time regularisers (topographic losses, GaugeLasso-style penalties), by architectures with built-in modes, or by moving to objects that do have an order (token position, layer depth).
- **The positive "low entanglement" evidence all lives in objects with natural modes** (attention over tokens, updates stacked across layers/heads/matrices, relation stacks; see B7). This supports targeting those objects rather than reshaped weights.

### Gaps
- No peer-reviewed, multi-model (≥ 7B), multi-matrix study compares MPO-cut vs SVD spectra with shuffled/Gaussian controls. The two existing tests are a non-peer-reviewed repo (135M model) and an agent-produced preprint (2 matrices for the MPO test).
- No test of whether *optimised* gauges improve MPO spectra: a learned orthogonal residual rotation chosen to minimise MPO cut entropy (beyond the PCA/Wannier/random checks above), or neuron permutations from matching/graph-bandwidth algorithms.
- No study trains LLMs with locality or entanglement regularisers and then measures TT/MPO compressibility. TopoNets measured dimensionality only.

---

## A2. What do the empirical spectra of LLM weights and activations look like, and what do they imply for truncation?

### Takeaway
Weight matrices look like a random (Marchenko–Pastur) bulk plus outliers at *both* ends. Small singular values can be functionally critical. Activations are dominated by a few massive dimensions. Weighting the truncation by activations or the Fisher information changes which layers look compressible, by orders of magnitude. Frobenius-optimal truncation, and therefore TT-SVD, is targeting the wrong quantity.

### Cited Findings
- **MP bulk plus outliers at both ends** (BERT, Pythia-410m, Llama-3.1-8B, NeurIPS 2025). Outlier singular vectors overlap with activation-covariance eigenvectors. Table 1 (Llama-3-8B, GSM8K 3-shot, baseline 43.2%):
  - Removing the *smallest* decile of Down-Proj singular values drops accuracy to 2.0%; removing the largest decile gives 0%.
  - Smallest decile removed elsewhere: Att-Out 40.0%, Query 40.3%, Gate 34.1%.
  - Small-singular-value importance appears for non-square matrices.
  - [full] [Staats, Thamm, Rosenow 2410.17770](https://arxiv.org/abs/2410.17770)
- **MP analysis of attention weights across 11 transformers.** Zeroing MP-identified outliers in Mistral-7B drives HellaSwag/MMLU/PIQA close to chance; zeroing a count-matched set of bulk values causes "smaller but non-negligible" degradation. Q projections carry the most outliers. Entry-level outliers form row-bands in Q and column-bands in O, and specific residual-stream dimensions persist as band outliers across layers. [abs + intro] [2608.07921](https://arxiv.org/abs/2608.07921)
- **Power-law fits on Qwen3-30B-A3B expert tensors** (σ_i ∝ i^−α, Table 1):
  - Expert mode α₀ = 0.160–0.187 at layer 0 and 0.025–0.052 at layers 12–47.
  - Output mode 0.045–0.075; input mode 0.402 (layer-0 gate) down to 0.134–0.202.
  - The paper calls these "heavy-tailed". Note: α this small means a *flat* spectrum, so slow decay is the relevant fact.
  - The super-weight in Llama-2-7B layer-1 `mlp.down_proj` needs SVD rank ≥ 1500 to be restored.
  - [full] [Zagitov et al. 2606.03465](https://arxiv.org/abs/2606.03465)
- **Heavy-tailed self-regularisation** (5+1 phases of training spectra). [abs] [Martin & Mahoney 1810.01075](https://arxiv.org/abs/1810.01075); [2506.03470](https://arxiv.org/abs/2506.03470) [abs]
- **"Features are low-rank, but weights are not!"** (AAAI 2023; also quoted by 2410.17770). [abs] [Yu & Wu](https://mlanthology.org/aaai/2023/yu2023aaai-compressing/)
- **Spectral scaling laws for FFNs** (70M–250M models). Soft (Shannon) rank ∝ D^1.069 (R² = 0.93); hard (participation-ratio) rank ∝ D^0.604 (R² = 0.68). [full] [2510.00537](https://arxiv.org/abs/2510.00537)
- **Massive activations:** up to ~100,000× larger than typical values; zeroing a handful collapses the model. [abs/snip] [2402.17762](https://arxiv.org/abs/2402.17762)
- **Super weight:** pruning one scalar raises PPL by three orders of magnitude, while pruning the other top-7,000 outliers costs a few points. [abs] [2411.07191](https://arxiv.org/abs/2411.07191)
- **Effective rank depends on preprocessing.** For raw intermediate hidden states the covariance effective rank is "near 1 out of d" (massive activations). [abs] [2610.09647](https://arxiv.org/abs/2610.09647) (NeurIPS 2026 workshop). A figure of ~309/1024 after per-token normalisation came from a snippet only.
- **Activation covariance is strongly non-diagonal.** Diagonal covariance mass is 0.032 / 0.142 / 0.212 and the off-diagonal Frobenius ratio 0.984 / 0.926 / 0.885 (Llama 3.1 8B / Ministral 8B / Qwen2.5 7B, Table A.12). [full] [AWT 2610.10085](https://arxiv.org/abs/2610.10085)
- **Weighting changes which layers look compressible.** In Qwen3-1.7B, layer-2 MLP `down_proj` has activation-weighted error > 900× the median and Fisher-weighted error > 37,000× the median, yet it is invisible in the singular spectrum and in plain Frobenius error. [full] [Martínez Martín et al. 2612.30995](https://arxiv.org/abs/2612.30995)
- **Continual pre-training rotates rather than reshapes.** It leaves singular-value spectra "largely invariant"; adaptation happens mainly in singular vectors; up to 60% of head updates can be removed. OLMo-2 1B/7B/13B. [abs] [Diffract 2608.10850](https://arxiv.org/abs/2608.10850)

### Inferences
- **What these facts mean for an MPO:**
  - The bulk is MP-like, i.e. maximally "entangled" under any cut.
  - The important structure is a set of outliers aligned with the neuron/residual basis (band outliers in specific residual dimensions, super weights).
  - Some important directions sit deep in the spectrum (small singular values).
  - Each of these hurts a uniform-χ MPO: the MP bulk costs χ on every cut; the outliers are sparse in the natural basis, which suggests sparse + low-rank, not a TN; the deep-spectrum directions are exactly what Frobenius truncation discards first.
- **The relevant "density matrix" is not the bare weight Gram matrix.** It is the activation/Fisher-weighted one, and that reweighting changes layer importance by 10²–10⁴×. A DMRG practitioner should treat this as the environment (A4).

### Gaps
- No like-for-like study measures the effective rank of a layer's *output activations* (W·X) vs its weight W across many layers and models, in units that map onto TT ranks.
- No study measures MPO-cut spectra of activation-weighted matrices (W Σ^{1/2}) vs their SVD spectra.

---

## A3. Hard limits: best approximation, quasi-optimality of TT-SVD, storage counts, expressivity and capacity

### Takeaway
Tensor approximation lacks an Eckart–Young theorem, and most best-approximation problems are NP-hard. TT-SVD/HOSVD are only quasi-optimal, within √(d−1). The expressivity results for TNs (deep vs shallow, entanglement of deep networks) concern functions over *inputs*, not weight matrices, so they say nothing direct about compressing weights.

### Cited Findings
- **Norm gap and quasi-optimality bounds** (2606.03465 §4):
  - Prop. 1: the ratio of the matrix spectral norm to the tensor injective norm lies in [1, √min(m, n)].
  - Corollary 1: a spectral-to-Frobenius gap with a √d factor that grows Θ(N^{1/2−α}) for spectral exponent α < 1/2.
  - HOSVD/TT-SVD are quasi-optimal within √(d−1).
  - The authors claim "None of these failures can be mitigated by reweighting the Frobenius loss or reordering modes; they require either an operator-aware objective or post-decomposition repair". This is their reading of sufficient, worst-case bounds; they do not show the bounds are tight.
  - [full] [2606.03465](https://arxiv.org/abs/2606.03465)
- **Same paper, empirical:** at ≈17% bits saved, GPT-J 6B with Tucker (MHA) + LASER (FFN) reaches PPL ≈ 19, while TT combinations exceed 28 (baseline 11.71). RTN 4/8-bit dominates. [full] [2606.03465](https://arxiv.org/abs/2606.03465)
- **Most tensor problems are NP-hard:** rank, best rank-1 approximation, spectral norm of 3-tensors. [abs] [Hillar & Lim 0911.1393](https://arxiv.org/abs/0911.1393)
- **Depth efficiency:** for deep (hierarchical Tucker) vs shallow (CP) networks, all but a negligible set of functions require exponential size from the shallow one. [abs] [Cohen, Sharir, Shashua 1509.05009](https://arxiv.org/abs/1509.05009)
- **Deep networks and entanglement:** deep convolutional/recurrent networks support volume-law entanglement through "information re-use", which cannot be naively represented as a TN. [abs] [Levine et al. 1803.09780](https://arxiv.org/abs/1803.09780). Depth-to-width trade-offs in self-attention: [2006.12467](https://arxiv.org/abs/2006.12467) [abs].
- **Capacity:** VC/pseudo-dimension bounds for linear models parameterised by arbitrary TNs, tight up to a log factor for CP/TT/TR/Tucker. Capacity is governed by the parameter count of the TN (for TT, O(d p r² log p)-type bounds). The paper answers the Cirac–Garre-Rubio–Pérez-García open problem on MPS classifiers. [full, §3–4] [Khavari & Rabusseau 2106.11827](https://arxiv.org/abs/2106.11827)
- **Tensor (3-way) attention complexity:** computable in n^{1+o(1)} time if entries are o((log n)^{1/3}); otherwise no faster than n^{3−o(1)} under SETH. [abs] [Alman & Song 2310.04064](https://arxiv.org/abs/2310.04064)
- **Expressivity limits of one-layer softmax attention:** one-layer softmax transformers fail on Match3 and on compositional tasks even with infinite precision; third-order "Strassen attention" addresses this. [abs] [2501.19215](https://arxiv.org/abs/2501.19215)

### Inferences
- **Storage arithmetic:** rank-k SVD of m×n stores k(m+n). An N-site MPO with site dimensions (p_i, q_i) stores Σ p_i q_i χ_{i−1} χ_i. MPO beats SVD at equal error only if the interior cut spectra decay fast enough to pay the χ² interior cost. No measurement on trained LLM weights shows this (A1).
- **Capacity arguments cut against MPO layers:** at equal parameters a TT layer has no more statistical capacity than a low-rank layer, so any advantage would have to be inductive bias. That bias is "locality in an arbitrary neuron order", which is unmotivated (A1).
- **Where a TN theory would genuinely bite:** in operator norms and data-dependent metrics, not Frobenius. A bound on ‖(W − W_TT)Σ^{1/2}‖ for MPO truncation under a structured Σ, analogous to DMRG truncation-error bounds, appears to be missing.

### Gaps
- I found no paper giving tight (not worst-case) bounds on TT-SVD vs optimal TT error for matrices with MP-bulk + spike spectra (a natural random-matrix model of LLM weights). I also found no Eckart–Young-like statement for the "spiked MP" class under reshaping.
- I did not read the full exact constant in the Khavari–Rabusseau TT bound; the O(·) form above is from §4.

---

## A4. Loss- or activation-aware truncation (the analogue of environment-weighted DMRG truncation): what exists for TN in NNs, and what is missing?

### Takeaway
Only *diagonal* activation or Fisher scaling before TT/TTN-SVD has been done on LLMs (AWT, AMPO/FWMPO). It helps TT, but plain activation-aware SVD is still better at matched compression. A genuine full-environment truncation (non-diagonal Σ_x and/or Fisher metric inside an ALS/DMRG sweep) has not been built for LLM MPOs. The one full-covariance oracle comparison overfit on held-out data.

### Cited Findings
- **AWT** (Beatini, Maronese, Rodolà, Oct 2026): diagonal activation scaling before TT/TTN on Llama 3.1 8B, Ministral 8B and Qwen2.5 7B. [full] [AWT 2610.10085](https://arxiv.org/abs/2610.10085)
  - **Gap closed:** 12–35% of the WikiText PPL gap for a single operator, 27–60% for multi-operator suffixes.
  - **Llama single operator (dense 8.64), vanilla TT/TTN → AWT:** 2× 8.79 → 8.76; 4× 8.90 → 8.85; 6× 8.97 → 8.93.
  - **SVD at matched compression is better:** 8.71 / 8.81 / 8.87 (Table A.11).
  - **Full-covariance oracle vs diagonal (Table A.12):** full covariance wins its own weighted objective in 80/81 cases. Diagonal wins held-out output error in 53/81 (Llama 13 vs 14, Ministral 10 vs 17, Qwen 5 vs 22).
  - **Output error predicts ΔPPL better than weight error:** Spearman 0.427 vs 0.246 (Llama).
  - **TTN often beats TT,** especially on W_q and W_k.
  - **No full-metric solver:** they state that optimising ‖(W − Ŵ)Σ^{1/2}‖_F inside TT/TTN "would require either a solver that handles a non-isotropic least-squares metric or an explicit dense preconditioner".
- **AMPO / FWMPO** (Dec 2026): diagonal activation and Fisher-like scaling before TT-SVD on Qwen3-1.7B/8B. [full] [2612.30995](https://arxiv.org/abs/2612.30995)
  - **Layer-2 MLP, 10% compression (PPL 14.64):** SVD 424.45, MPO 300.81, ASVD 14.63, AMPO 14.54.
  - **Same layer, 50%:** SVD 14,399.63, MPO 93.39, ASVD 15.22, AMPO 16.00.
  - **Table 4 medians:** layer-2 MLP Q_m ASVD 1.044 vs AMPO 1.109. Layer-0 attention ASVD 103.0, AMPO 11.4, FWMPO 3.07.
  - **Elsewhere:** gains are modest.
- **The single-matrix SVD-LLM analogy.** 2609.34292 states that White's reduced-density-matrix truncation is SVD-LLM's whitening "bit for bit": Cholesky of XXᵀ, SVD of WS, truncate. [full] [2609.34292](https://arxiv.org/abs/2609.34292)
- **Covariance-weighted ALS for Tucker-2/CP on CNNs** recovers most of the fine-tuning accuracy; CNNs only. [abs] [Kalle et al. 2511.04494](https://arxiv.org/abs/2511.04494)
- **Activation-aware preconditioning + joint HOSVD of attention projections**, using the natural head structure. [full, method] [LatentLLM 2505.18413](https://arxiv.org/abs/2505.18413)
- **Input/output whitening before an expert-mode Tucker** ("multi-linear whitening"). [full] [TD-MoE, ICLR 2026](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)

### Inferences
- **Why the TT case is harder than SVD:**
  - In SVD-LLM, Σ^{−1/2} is absorbed into the right factor at zero cost.
  - In a 2-site MPO the input index j = (j1, j2) straddles the cut. A general Σ_x^{−1/2} therefore cannot be absorbed into one core; you need either a dense preconditioner (which destroys compression) or a *Kronecker-factored* metric Σ ≈ Σ₁ ⊗ Σ₂ (K-FAC-like).
  - A K-FAC-structured environment fits naturally into an MPO, and its per-core ALS/DMRG update is a small weighted least-squares problem. To my knowledge nobody has implemented this for LLMs.
- **The held-out loss of the full-covariance oracle looks like calibration overfitting.** A DMRG person would add shrinkage/regularisation of the environment and a validation-based truncation rule. Untested.
- **A global, multi-layer environment is also missing:** truncating each layer while holding the true downstream sensitivity (Fisher/Hessian of the loss with respect to that layer's output) fixed is the analogue of a converged environment in a sweep.

### Gaps
- No LLM-scale implementation exists of TT/MPO-ALS or DMRG in a non-diagonal (Σ_x and/or Fisher, Kronecker-factored) metric, and no comparison of such a method with SVD-LLM / ASVD at matched parameters.
- Nobody tests gauge/canonical-form-consistent weighted truncation: which core absorbs the weights, and whether an orthogonality centre helps.

---

## A5. Optimising TN-parameterised layers: DMRG/ALS sweeps, Riemannian methods, initialisation, stability

### Takeaway
TN-structured layers in LLMs are trained almost exclusively with Adam(W). The few "DMRG-like" ingredients are TT rounding between epochs, not local loss-minimising sweeps. Structured layers need structure-specific initialisation, learning-rate scaling and weight normalisation. Gradient-trained MPS can fall into a "causality trap". This is an under-explored area where a TN expert has genuine know-how.

### Cited Findings
- **MetaTT** (TMLR 2026): a "DMRG-inspired sweep" is two-site TT rounding between AdamW epochs, with Adam moments reset. Table 4, AdamW vs +DMRG at r = 4:

  | Model / task | AdamW | +DMRG |
  |---|---|---|
  | RoBERTa-base MRPC | .839 | .852 |
  | RoBERTa-large MRPC | .854 | .887 |
  | RoBERTa-base RTE | .652 | .658 |
  | RoBERTa-large RTE | .640 | .701 |

  A true local-loss-minimising DMRG is proposed but not done (App. C). The paper cites [Barratt et al. 2203.03366](https://arxiv.org/abs/2203.03366) on gradient-descent instability with many cores (I did not read that one). [full] [MetaTT 2506.09105](https://arxiv.org/abs/2506.09105)
- **Causality trap:** GD-trained MPS fall into a "causality trap" and miss non-local correlations; DMRG-type training shows it too, and over-parameterisation does not help. Natural gradient plus a TTNS-Sketch warm start fixes it, shown on periodic spin chains only. [full] [Tang, Khoo, Ying 2505.06419](https://arxiv.org/abs/2505.06419)
- **Two-site MPO sweeping SGD (variational tensor NNs):** small-scale only. [snip] [2211.14657](https://arxiv.org/abs/2211.14657)
- **Riemannian/geometry-aware precedents (none for transformers):**
  - Geometry-aware dynamical low-rank (Tucker) training of conv layers. [abs] [2305.19059](https://arxiv.org/abs/2305.19059)
  - Riemannian optimisation on tree TNs for kernel learning. [snip] [2507.21726](https://arxiv.org/abs/2507.21726)
  - Riemannian unitary MPS generative models. [snip] [2603.12026](https://arxiv.org/abs/2603.12026)
- **BTT (ICML 2024):** structured layers need structure-specific init scales and learning rates (µP). Weight normalisation was required to stabilise GPT-2 with BTT layers; alternatives (lower LR, more weight decay) only slowed activation growth "at the cost of worse performance". BTT matches dense ViT-S/32 on ImageNet with up to 3.8× fewer FLOPs. BTT is more compute-efficient than dense for small GPT-2, but the paper says the gain "primarily comes from reducing the compute spent in the language modeling head and may therefore diminish at larger scales". [full] [Qiu et al. 2406.06248](https://arxiv.org/abs/2406.06248)
- **Controlled from-scratch comparison** (survey §10.1: GPT-2 124M, 2.5B FineWeb-Edu tokens, 3 seeds, ~33–35M non-embedding parameters). [full] [2608.30505](https://arxiv.org/abs/2608.30505)
  - **Validation loss:** Kronecker 3.559, low-rank 3.621, TTM (MPO) 3.769, TT 3.874; dense (85.0M) 3.345.
  - **Speed at batch 1:** factorised layers 2.5–5.2× slower in eager mode, 1.3–1.8× slower compiled.
  - **Speed at batch 32:** TT 67.1 ms vs dense 86.0 ms; the others within 6%.
  - **Interpretation:** the authors note that matrix rank alone does not explain the ordering.
- **CoMERA:** rank-adaptive tensorised training, 2–3× speed-up per epoch and 9× more memory-efficient than GaLore on a six-encoder transformer. [abs] [2405.14377](https://arxiv.org/abs/2405.14377)
- **PicoGPT (~1M-parameter character-level model):** replacing every linear layer with an MPO gives up to 13× compression per block at χ = 4. Toy scale. [abs] [2603.28534](https://arxiv.org/abs/2603.28534)
- **Gauge balance matters for penalties on factorised weights** (GaugeLasso). [abs] [2609.07264](https://arxiv.org/abs/2609.07264)

### Inferences
- **The obvious TN-expert contribution is a real sweep:** one-/two-site updates that minimise the *task loss* locally (or a Gauss–Newton/K-FAC model of it), with an orthogonality centre and SVD-based rank adaptation, compared head-to-head with Adam/Muon on the same TT layers. MetaTT App. C explicitly leaves this undone.
- **Canonical-form gauge fixing** (a fixed orthogonality centre) should regularise scale drift, the problem BTT fixes with weight normalisation. Untested.

### Gaps
- No Riemannian-TT optimiser (fixed-rank manifold, retraction by TT rounding) has been evaluated for transformer/LLM layers.
- No study compares Muon/Shampoo-type optimisers with DMRG/ALS for TT layers.
- No µP-style hyperparameter-transfer theory exists for MPO layers beyond BTT.

---

## B1. TN parameter-efficient fine-tuning adapters (LoRETTA, LoRTA, QuanTA, TeRA, MetaTT, TT-LoRA, …): do they beat LoRA meaningfully?

### Takeaway
They usually match LoRA with 5–100× fewer *trainable parameters*. Claims of beating LoRA rest mostly on weak or copied LoRA baselines. LoRA baselines for the same model and task vary by more than the claimed gains. With matched tuning, LoRA at a higher rank is equal or better. GPU memory and speed are not improved. The plausible niches are those where the parameter count itself matters: differential privacy, storing or serving many adapters, and multi-task/meta adapters.

### Cited Findings
- **Survey §10.2, Table 17** (Llama-3.2-1B, Commonsense170K, 3 seeds; LR tuned for LoRA only). [full] [2608.30505](https://arxiv.org/abs/2608.30505)
  - **Accuracy:** LoRA r32 (15.20M) 74.41 ± 0.33; Kronecker (6.55M) 73.15; TT (6.13M) 71.28; TTM (5.93M) 70.14.
  - **Training time:** TT 1.69 h, TTM 2.49 h vs 1.82–1.90 h for LoRA/Kronecker.
- **MetaTT, one global TT adapter, Table 1:** [full] [2506.09105](https://arxiv.org/abs/2506.09105)
  - **Llama-2-7B average:** LoRA r8 (4.19M) 69.86, r16 (8.39M) 70.0; MetaTT-4D r64 (0.66M) 69.2, r16 (0.14M) 67.8; LoTR r64 (0.786M) 68.6; VeRA 65.6.
  - **13B:** LoRA r8 71.6, r32 71.9; MetaTT r64 (0.83M) 71.5.
  - **Authors' wording:** MetaTT "trails very closely" to LoRA.
- **QuanTA (NeurIPS 2024), commonsense average:** [full] [2406.00132](https://arxiv.org/abs/2406.00132)
  - **LLaMA-3-8B:** 85.8 (0.035%) vs LoRA† 80.8 (0.70%).
  - **LLaMA-2-7B:** 81.6 vs LoRA† 77.6.
  - **LLaMA-2-13B:** 84.8 vs LoRA 82.3.
  - **Baselines:** LoRA rows marked * / † are taken from other papers.
- **TeRA (v2 Apr 2026)**, Llama commonsense averages (Tables 1 and 7):

  | Model | LoRA r32 | LoRA r128 | LoRETTA | TeRA | HiRA r32 | HiRA r128 |
  |---|---|---|---|---|---|---|
  | Llama-2-7B | 77.35 (0.2484%) | 80.88 (0.9861%) | 77.06 (0.0052%) | 78.63 (0.0039%) | 79.97 | – |
  | Llama-3-8B | 82.88 (0.1695%) | 86.20 (0.6744%) | 83.58 (0.0045%) | 85.31 (0.0033%) | 85.31 | 86.78 |

  [full] [2509.03234](https://arxiv.org/abs/2509.03234)
- **LoRETTA** (Table 2, LLaMA-2-7B, 1,000-example low-data setting). [full] [2402.11417](https://arxiv.org/abs/2402.11417)
  - **7B, LoRA r8 (4.19M) vs LoRETTA_adp (0.88M):** CB 67.86 / 66.07; BoolQ 84.8 / 87.0; COPA 81 / 87; SQuAD 90.56 / 90.17; DROP 45.96 / 51.60.
  - **70B (Table 3):** LoRA (16.38M) SQuAD 93.78, DROP 72.99; LoRETTA_adp (4.79M) 94.33 / 74.50.
- **LoRTA: no memory or speed gain.** GPU memory at rank 4 is 12.84 vs 12.88 GB (LoRTA vs LoRA); at rank 64, 13.08 vs 12.98 GB. Step time is 0.14 vs 0.07 s/step (LoRTA slower). The appendix says the "reduction in GPU memory usage from shrinking optimizer states is marginal for parameter reductions beyond LoRA". [full] [2410.04060](https://arxiv.org/abs/2410.04060)
- **TTLoRA under differential privacy (GPT-2):** TTLoRA uses "on average 7.6× fewer parameters than LoRA" and gives better privacy–utility. On Enron at ε = 0.5, PPL is 27.52 vs 29.29 for LoRA, and membership leakage is lower even without DP. [full, §5] [TTLoRA-DP 2601.10045](https://arxiv.org/abs/2601.10045)
- **ChainDoRA (LLaMA-7B, 15,119 examples, single backbone):** 72.30% (5.35M) vs LoRA 69.88 (56.10M) and DoRA 69.39. [full] [2609.25058](https://arxiv.org/abs/2609.25058)
- **TRAC (ICLR 2026),** TT cores shared/frozen across layers. [abs/snip] [ICLR page](https://iclr.cc/virtual/2026/poster/10006929). A third-party paper reports "up to 20×" reduction on LLaMA-2-13B SuperGLUE [2nd, [2602.01613](https://arxiv.org/abs/2602.01613)].

### Inferences
- **Baseline noise exceeds the claimed gains.** On LLaMA-3-8B commonsense, the LoRA numbers reported across papers span 80.8 (QuanTA's copied baseline), 82.88 (TeRA, r32) and 86.20 (TeRA, r128). That spread exceeds most claimed TN-adapter gains. A fair verdict needs a matched-tuning, multi-seed benchmark.
- **Reducing trainable parameters below LoRA saves almost no memory or compute,** because activations and frozen weights dominate. So the value of TN adapters is statistical (regularisation, privacy) or logistical (storage of many adapters). That is a narrow niche.
- **The natural modes in MetaTT/LoTR** (layer, matrix type, head) are where the low-rank structure lives (B7). This is the scientifically interesting part, not the parameter count.

### Gaps
- No independent, multi-seed, tuning-matched benchmark of TN adapters vs LoRA / DoRA / HiRA at ≥ 7B.
- FacT and the original TT-LoRA were not read directly. TRAC numbers are second-hand.

---

## B2. Attention and KV cache: Tensor Product Attention (T6), Kronecker Product Attention, Tucker attention, KV-cache tensor compression

### Takeaway
Factorising K/V *activations* with token-dependent factors (TPA, KPA) and Tucker-structuring attention weights look competitive or better than MHA/MLA at 0.1–1.5B under the authors' own training. Neither has an independent large-scale replication. For post-hoc KV-cache compression, the head and layer modes are "index-like" (nearly full rank), the token and key-feature modes are compressible, and quantisers dominate at ≥ 4×.

### Cited Findings
- **TPA/T6** (NeurIPS 2025; v7 Jan 2026). Trained on FineWeb-Edu-100B, 50B tokens, 124M–1.5B parameters, equal parameter counts. The cache holds (R_K + R_V)(H + d_h) scalars vs 2·H·d_h. [full] [2501.06425](https://arxiv.org/abs/2501.06425)
  - **353M zero-shot average:** MHA 50.11, MLA 50.13, TPA 51.41.
  - **773M:** MHA 52.52, MLA 53.32, TPA-KVonly 53.52, TPA 53.10.
  - **1.5B:** MHA 54.49, MLA 54.08, TPA 55.01, TPA-KVonly (R = 4) 55.03.
- **KPA** (Huawei; NeurIPS 2026 workshop SLM-Agents): sums of Kronecker products of token-dependent matrix factors; strictly generalises TPA; up to 10× KV compression. [full] [2610.12657](https://arxiv.org/abs/2610.12657)
  - **353M:** best KPA h=(8×2) 52.90 vs TPA 51.41, MHA 50.11.
  - **773M:** KPA h=(10×2) 55.12 vs TPA 53.14, MLA 53.32.
  - **1.5B:** KPA h=(5×5) 56.56 vs TPA 55.01, MHA 54.49.
  - **125M:** KPA up to 47.06 vs TPA 46.21.
  - **Caveat:** the 1.5B table caption says "Baselines from Zhang et al. [2025]", i.e. copied from the TPA paper. Its 773M TPA figure (53.14) differs slightly from the TPA paper's 53.10.
- **Tucker Attention** (ICML 2026): MHA, GQA and MLA are special Tucker-rank cases. [full] [2603.30033](https://arxiv.org/abs/2603.30033)
  - **LLaMA3-1B, OpenWebText2 (Table 3):**

    | Variant | Attention params | Val loss | PPL | KV cache |
    |---|---|---|---|---|
    | MHA | 268 MB | 2.55 | 12.87 | – |
    | GQA-8 | 168 MB | 2.61 | – | – |
    | MLA(128) | 93.3 MB | 2.68 | – | – |
    | Tucker[32,128,128] | 33.5 MB | 2.65 | 14.29 | 16.7 MB |
    | Tucker[32,64,64] | 12.6 MB | 2.69 | – | – |

  - **GPT-2:** Tucker[8,128,128] 15.74 MB, val 2.868 vs MHA 56.62 MB, 2.861.
  - **Summary claim:** 10–20% of baseline attention parameters for a 1–3% increase in validation loss.
- **KV-cache tensor structure** (Krishnan & Schulz; Mistral-7B, LLaMA-2-13B, T = 1024). [full] [2609.28029](https://arxiv.org/abs/2609.28029)
  - **Head mode is "index-like":** Mistral layer 15 σ₁/σ_min = 1.4, 8/8 ranks needed, tail energy 0.28. The layer mode is likewise nearly full rank.
  - **Token mode is compressible:** 10% error needs 225/1024 for keys and 576/1024 for values.
  - **Feature mode:** keys 100/128, values 126/128.
  - **Relative error at 2× (K/V):** Tucker .087/.279, CP .098/.301, t-SVD .147/.427, TT .224/.552. At 5×: Tucker .176/.503, TT .387/.779.
  - **Post-RoPE keys** lose 41–64% of their compressibility.
  - 2D unfoldings beat Tucker for keys.
- **JoLT:** partial Tucker over (token, feature) plus rotated residual quantisation. [full] [2607.12550](https://arxiv.org/abs/2607.12550)
  - **Five models:** 2–3× with < 0.2% PPL drift.
  - **Mistral-7B PPL increase at 2× / 3× / 4×:** +0.01 / +0.04 / +5.65%. For comparison: xKV +6.75 / +13.2 / +19.4%; KIVI-2bit +1.70% at 4.2×; TurboQuant +0.28% at 3.82×; int8 at 2× ≈ 0.
  - **Decode latency:** 7.5×–65.9× that of dense for one attention layer.
  - **Without the residual:** rank-only 2× PPL rises 6.54 → 7.27.
- **EinSort on Qwen3-0.6B KV, PPL (Table 2):**

  | Compression | SVD | TT | TR | CP | TD |
  |---|---|---|---|---|---|
  | 90% | 47.38 | 27.04 | 36.94 | 26.88 | 27.04 |
  | 80% | 53.24 | 29.81 | 36.95 | 27.99 | 29.81 |

  Decoding throughput is 62% of the original for TT and 3–4% for CP. [full] [2606.08565](https://arxiv.org/abs/2606.08565)
- **Multi-linear (block-term) attention (2019).** WikiText-103 test PPL 18.9 at 85.3M vs Transformer-XL Base 24.0 at 151M. One-Billion 19.5 at 0.16B vs Transformer-XL Large 21.8 at 0.8B. Old baselines; no large-scale adoption found. [full] [Ma et al. 1906.09777](https://arxiv.org/abs/1906.09777)
- **Kronecker-structured higher-order attention** for multiway (2D/3D) data, not language. [abs] [HOT 2412.02919](https://arxiv.org/abs/2412.02919)
- **DecoQuant:** MPO + quantisation for KV. [2nd, via survey] [2405.12591](https://arxiv.org/abs/2405.12591)

### Inferences
- **Factorise the activations along their token-dependent structure, not the weights after the fact.** This is where TN-flavoured attention wins (TPA/KPA/Tucker attention are all *trained* with the structure). This is consistent with A1: structure must be built in during training.
- **In KV caches, token × feature is the compressible pair and head/layer are index-like.** A TN over (layer, head, token, feature) should keep head/layer as open (physical) legs and compress along tokens.

### Gaps
- No independent replication of TPA or KPA at ≥ 1B with matched tokens and multiple seeds was found.
- Neither TPA nor KPA has been tested on long-context retrieval or at ≥ 7B in the papers I read.
- No theory explains why token-dependent rank-R K/V factors lose almost nothing relative to MHA.

---

## B3. Optimiser-state and gradient compression; tensorised training from scratch

### Takeaway
Treating the head mode of gradients as a natural tensor mode (head-wise Muon / t-SVD) gives small, consistent perplexity gains at 60M–1.3B in single runs. Monarch/BTT-structured MoE training cuts optimiser memory about 2×. TN-structured optimiser states (TensorGRaD) are shown for neural operators, not LLMs.

### Cited Findings
- **T-Muon** (UCSB, Oct 2026): head-wise grouping via t-SVD; with the identity transform it reduces to per-head Muon. LLaMA-style models on FineWeb-Edu, single runs; DFT/DCT/DST mode mixing does not beat Head-I. [full] [2610.24938](https://arxiv.org/abs/2610.24938)

  | Size | AdamW PPL | Muon PPL | Head-I PPL |
  |---|---|---|---|
  | 60M | 23.89 | 20.58 | 20.23 |
  | 130M | 16.59 | 15.30 | 15.09 |
  | 350M | 11.92 | 11.60 | 11.41 |
  | 1B (1.3B) | – | 9.45 | 9.34 |

- **Monarch–Muon.** [full] [2610.17429](https://arxiv.org/abs/2610.17429)
  - **Loss:** 1B MoE 2.68 vs Monarch-AdamW 2.77; 257M 3.06 vs 3.09.
  - **6.89B system:** peak memory 68.9 → 52.9 GB, optimiser state 14.60 → 6.77 GB, step time 1288 → 304 ms.
- **TensorGRaD:** robust (low-rank tensor + sparse) decomposition of gradients/optimiser states for Fourier Neural Operators; "over 50%" total memory reduction. [abs] [2501.02379](https://arxiv.org/abs/2501.02379)
- **CoMERA** (see A5); BTT (see A5). The survey (§9.3) states that gradients, optimiser moments and activations "have natural modes", and lists exploiting them as open. [full] [2608.30505](https://arxiv.org/abs/2608.30505)

### Inferences
- **Gradients have natural modes (head, layer, expert) and change every step.** Online TT/Tucker tracking (a time-dependent variational principle / dynamical low-rank analogue) is a natural TN-expert project. It is unexplored for LLM optimisers beyond matrix GaLore-type projections, as far as I found.

### Gaps
- No LLM-scale study of TT/Tucker-compressed Adam/Muon states with natural modes (layer × head × feature).
- T-Muon results are single runs.

---

## B4. TN as sequence/language models and TN components on the generation side (MPS/Born machines, uMPS, HMM surrogates, multi-token heads, n-gram memories, SSM links)

### Takeaway
Pure MPS/TT language models are far from transformers in quality. TN *components* do work:
- an HMM (a non-negative uMPS) distilled from an LLM for constrained decoding;
- low-rank (CP/HMM-circuit) joint heads for multi-token prediction;
- a CP-factorised n-gram memory.

The token axis is where TN structure is natural (SSMs are finite-"bond" semiseparable operators, and log-linear attention is hierarchical).

### Cited Findings
- **TTLM** (Table 1, hidden/rank 20, embedding 400) — the "Transformer" baseline here is a weak 1-layer model. [full] [2405.04590](https://arxiv.org/abs/2405.04590)
  - **WikiText-2 PPL:** TTLM 546.4, TTLM-Tiny 94.9, TTLM-Large 82.3, RNN 96.6, "Transformer" 293.0.
  - **PTB:** 559.8 / 106.8 / 99.3 / 115.3 / 208.7.
  - **Equivalences** to second-order RNNs, recurrent arithmetic circuits (RACs) and MI-RNNs are shown.
- **Uniform MPS:** O(log n) parallel evaluation and exact sampling conditioned on an arbitrary regular expression. [full] [Miller et al. 2003.01039](https://arxiv.org/abs/2003.01039)
- **Language as MPS (theory):** [abs] [1711.01416](https://arxiv.org/abs/1711.01416).
- **TN Born machine with trainable embedding** (~0.8M parameters). [snip] [2311.05050](https://arxiv.org/abs/2311.05050)
- **TT ↔ HMM:** they coincide when cores are non-negative and stochastic (survey §7). [full] [2608.30505](https://arxiv.org/abs/2608.30505)
- **Ctrl-G:** an HMM with 32,768 hidden states (≈ 2B parameters), distilled from TULU2-7B samples, guides the LLM under DFA constraints. Over 30% higher satisfaction than GPT-4 in human evaluation of text insertion. [full] [2406.13892](https://arxiv.org/abs/2406.13892)
- **CP joint distribution for multi-token prediction** (Basharin, Chertkov, Oseledets). [full] [2410.17765](https://arxiv.org/abs/2410.17765)
  - **1B GPT-2-like model:** base 43.8 s; rank 1 34.0 s (acceptance 1.58); rank 2 28.9 s (1.96); rank 4 31.5 s (1.85).
  - **Inconsistency in the paper:** the text claims a 24% increase in accepted length (1.96/1.58 ≈ 1.24 ✓) and a "44% reduction in execution time". The table implies about 34% (43.8 → 28.9 s).
  - **TinyStories:** accepted drafts up about 30% with rank.
- **Probabilistic-circuit MTP heads (CP/HMM/BTree) for bytes:** EvaByte 6.5B 5.15× vs AR; Llama3.2-3B 2.24×; both 1.17× vs independent MTP. [full] [MTPC 2511.11346](https://arxiv.org/abs/2511.11346)
- **TN-gram** (CP-tensorised Engram; Table 1, small GPT trained 6,000 steps):
  - L = 9: val BPB raw 1.251, Engram (+26M) 1.209, TN-gram (+19M) 1.208; CORE 0.06 / 0.072 / 0.083.
  - L = 18: raw 1.086, Engram (+60M) 1.070, TN-gram (+48M) 1.071; CORE 0.107 / 0.115 / 0.120.
  - Not yet faster in wall clock.
  - [full] [2606.08347](https://arxiv.org/abs/2606.08347)
- **SSMs are finite-rank token-axis operators.** Mamba-2 / SSD: the causal SSM matrix is N-semiseparable (every submatrix in the lower triangle has rank ≤ N = state size). [snip, from the paper/blog search result; my grep of the PDF text did not find the term, so treat as unverified wording] [2405.21060](https://arxiv.org/abs/2405.21060), [Tri Dao blog](https://tridao.me/blog/2024/mamba2-part2-theory/)
- **Log-linear attention** (ICLR 2026): a HODLR-type hierarchical matrix with logarithmically growing states. Table 6: WikiText PPL Mamba-2 22.44 → 22.11 with log-linear; Gated DeltaNet 21.73 → 21.44; Transformer 21.56, 24-layer Transformer 21.13. [full] [2506.04761](https://arxiv.org/abs/2506.04761)
- **Earlier H-matrix attention:** H-Transformer-1D [snip] [2107.11906](https://arxiv.org/abs/2107.11906); Fast Multipole Attention [snip] [2310.11960](https://arxiv.org/abs/2310.11960).
- **Softmax attention blocks are full rank.** A vision-Mamba analysis states that softmax makes off-diagonal blocks of standard attention full rank. [snip] [2511.18380](https://arxiv.org/abs/2511.18380)
- **Measured token-axis structure:** attention matrices obey an area law with logarithmic correction [full] [2601.06788](https://arxiv.org/abs/2601.06788). Attention decay is stretched-exponential, and truncation at 3λ costs +96% PPL [full] [2609.34292](https://arxiv.org/abs/2609.34292).

### Inferences
- **For a physicist:** an N-semiseparable sequence mixer is a bond-N MPO along time. Log-corrected entanglement of attention is the signature of critical (scale-invariant) correlations, for which MPS needs growing χ and MERA/tree structures are natural. Log-linear attention / H-matrices are effectively tree-structured operators along time. A MERA-like or tree-TN sequence mixer, designed from measured entanglement scaling of attention, is a well-motivated and (as far as I found) untried architecture.
- **Born machines (MPS with amplitudes) remove the non-negativity constraint of HMMs** while keeping exact conditioning on regular languages (Miller et al.). Whether a uMPS surrogate beats Ctrl-G's HMM at equal parameters is untested.

### Gaps
- No paper explicitly connects SSM state size or log-linear hierarchies to MPS/MERA bond-dimension scaling with measured attention entanglement.
- No uMPS/Born-machine LLM surrogate for constrained decoding has been compared with an HMM.
- The bond-dimension scaling of LLM-distilled TN surrogates is unmeasured.

---

## B5. Interpretability, editing, unlearning, censorship removal

### Takeaway
Bilinear MLPs turn a layer into an exact third-order tensor that can be decomposed. Relation operators across many relations compress into TNs with <1M parameters. These are the strongest "TN for interpretability" results. Claims that TN compression removes censorship or does unlearning are company marketing; I found no peer-reviewed TN study. The one controlled test of TN bond-space interpretability found dense layers comparable.

### Cited Findings
- **Bilinear MLPs** (ICLR 2025): the layer is an exact 3-tensor and its eigen-spectra are low rank. [full] [2410.08417](https://arxiv.org/abs/2410.08417)
  - **Cost on TinyStories** (Table 6, loss at constant epochs): bilinear 1.337 vs ReGLU 1.332 vs SwiGLU 1.321. Equal at constant time; about 6% less data-efficient.
  - **Conversion:** fine-tuning TinyLlama-1.1B to bilinear costs ~0.05 loss.
- **Relation decoders:** 47 relation matrices for GPT-J (d = 4096), ~788M parameters as a stack. TNs with "less than one million parameters significantly outperform the baselines" in faithfulness; the Jacobian-based baseline gets mean faithfulness 0.41 at ~788M. On the extended dataset, mean test faithfulness is 0.42 vs a 0.30 majority baseline. [full] [2510.26543](https://arxiv.org/abs/2510.26543)
- **Survey on interpretability.** It names TN interpretability as "new and, in our view, the most promising" direction (§5.7) and cites TensorLens (ACL 2026) and PolySAE (ICML 2026; ~3% extra parameters on GPT-2 small) [2nd]. [full] [2608.30505](https://arxiv.org/abs/2608.30505)
- **Position paper's own control (MNIST):** a matched-width dense layer gets "comparable, if not slightly stronger" class selectivity than MPO bond spaces. [full] [2505.20132](https://arxiv.org/abs/2505.20132)
- **Censorship-removal claim (DeepSeek R1 Slim, ~55% smaller):** company blog, ~25 questions, GPT-5 as judge. [NPR, snip] [Multiverse blog](https://multiversecomputing.com/resources/deepseek-r1-uncensored-full-power-fraction-of-the-size). Multiverse's own refusal paper uses *activation steering vectors*, not TNs. [abs] [2512.16602](https://arxiv.org/abs/2512.16602)

### Inferences
- **Bilinear/polynomial layers are the one place weights become a genuine higher-order tensor.** There, CP/TT decomposition is a native interpretability tool, not an imposed reshaping. Scaling this beyond ~1B is open.
- **Censorship/unlearning via TN truncation** would need an explanation of why low-χ truncation selectively removes a behaviour. Nothing published supports this.

### Gaps
- No peer-reviewed TN unlearning or editing paper was found.
- TensorLens and PolySAE were not read directly.
- No large-model evidence that TN bond indices are more interpretable than dense latents.

---

## B6. Quantum-computing links: TN-to-circuit adapters, dequantisation

### Takeaway
Quantum adapters for LLMs so far give ~1% PPL gains with tiny blocks (2–3 qubits) that are trivially classically simulable. Unconstrained classical adapters do better. Dequantisation results show that MPS-simulable variational circuits offer no advantage.

### Cited Findings
- **VQC + MPO disentangling of one layer** (SmolLM2-type 576×192; v2 Aug 2026). [full] [2410.17397](https://arxiv.org/abs/2410.17397)
  - **Disentangled:** VQC (10-qubit U, 8-qubit V) + MPO at χ = 1 keeps 36 classical parameters vs 110,592; PPL +0.26%.
  - **Undisentangled χ = 1:** +9.7%.
  - **As an adapter:** lowers PPL by ≤ 1.6%.
  - **Authors' caveat:** the circuits "carry at least as many trainable parameters as W, realized on the QPU".
- **Cayley unitary adapters** (Multiverse, May 2026; Llama 3.1 8B; IBM 156-qubit device). [full] [2605.05914](https://arxiv.org/abs/2605.05914)
  - **Gain:** PPL −1.4% with 6,144 parameters, trained entirely classically.
  - **Block size:** 2-qubit (4×4) blocks.
  - **Classical comparison:** an unconstrained dense classical adapter reaches 3.29% improvement (PPL 8.585).
  - **Hardware noise:** with 3 qubits, PPL increases 35×.
- **Quantum self-attention (QSA, Dec 2026, classical simulation only):** its classical sibling MBSA gets the lowest perplexity on all three datasets. [full] [2612.10917](https://arxiv.org/abs/2612.10917)
- **Dequantisation:** variational QML models are a subset of MPS-representable models, which gives conditions for dequantisation. [abs] [Shin et al. 2307.06937](https://arxiv.org/abs/2307.06937)

### Inferences
- **4×4 unitaries cost nothing to simulate classically.** Any reported "quantum adapter" benefit at this size is a property of the constrained (unitary, Cayley) classical parameterisation, not of quantum hardware.

### Gaps
- No experiment shows a quantum adapter beating a classical adapter at equal trainable parameters and matched tuning.

---

## B7. MoE and other natural modes (expert, layer, head, token, relation, update): which are low-rank?

### Takeaway
In *base weights* and *KV caches*, natural "index" modes are nearly full rank: experts are "not interchangeable" and heads/layers are "index-like". Low-rank structure appears instead in:
- fine-tuning updates stacked over layers/heads;
- relation stacks;
- the token axis;
- architectures *trained* with shared cores (MPOE).

Expert-mode Tucker compression beats MoE-SVD but loses to matrix basis-sharing.

### Cited Findings
- **TD-MoE** (ICLR 2026, Qwen2-57B-A14B, Table 6; original Wiki2 PPL 5.87). [full] [TD-MoE](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf)
  - **PPL by compression:** 20% 6.75–6.98; 40% 8.01–8.53 (MoE-SVD 13.43); 60% 12.40 (MoE-SVD 19.46).
  - **Rank plots** use r₁ = 54 of K = 64, i.e. the expert mode is kept nearly full.
- **TD-MoE vs matrix basis-sharing.** TD-MoE is clearly worse than matrix-based MoBE on Qwen3-30B-A3B. On GPT-OSS-20B, compressing the expert mode was always worse than keeping r₁ = K: "expert directions are not interchangeable". Expert-mode α₀ ≈ 0.03–0.05 at intermediate layers, i.e. a very flat spectrum. [full] [2606.03465](https://arxiv.org/abs/2606.03465)
- **MPOE** (COLING 2022): experts share a central MPO tensor and keep expert-specific auxiliary tensors; trained, not post-hoc. [full] [2203.01104](https://arxiv.org/abs/2203.01104)
  - **T5-Large GLUE average:** +MPOE 88.82 with 956M total parameters vs Switch 88.50 with 26,000M (Switch figure from Fedus et al.); the paper's abstract cites a 27.2× parameter reduction.
  - **GPT-2 WikiText-2 PPL:** 20.72 (157M) vs Switch re-implementation 21.25 (578M), vanilla GPT-2 21.27 (124M).
- **KV cache:** head and layer modes are index-like, the token mode is compressible. [full] [2609.28029](https://arxiv.org/abs/2609.28029)
- **Updates shared across layers/matrices:** MetaTT (one TT over layer × matrix × head …, 0.14–0.83M parameters) reaches near-LoRA quality (B1). [full] [2506.09105](https://arxiv.org/abs/2506.09105)
- **Relation stacks** compress from ~788M to < 1M parameters while improving faithfulness. [full] [2510.26543](https://arxiv.org/abs/2510.26543)
- **Head structure used in practice:** Tucker over heads in attention *weights trained with the structure* (Tucker attention; B2), and joint HOSVD of attention projections with activation preconditioning (LatentLLM). [full] [2603.30033](https://arxiv.org/abs/2603.30033), [2505.18413](https://arxiv.org/abs/2505.18413)
- **The survey lists as open** whether semantically meaningful modes are more robust than imposed reshaping (§9.3). [full] [2608.30505](https://arxiv.org/abs/2608.30505)

### Inferences
- **Pattern:** a mode is low-rank when gradient descent has a reason to *share* information along it.
  - Updates driven by one task share across layers.
  - Relations share a decoder geometry.
  - Experts that were trained with shared cores share.
  - Modes that pretraining pushes toward specialisation (experts, heads, layers) end up index-like.
- **A theory of when specialisation vs sharing emerges along a mode** is the missing scientific piece. In TN language, it would say which legs should be physical (open) and which virtual.

### Gaps
- No systematic measurement of mode spectra (head, layer, expert, token, feature, task) across base models, updates and activations in one framework.
- No study of whether training with a shared-core prior (MPOE-style) at modern MoE scale preserves quality.

---

## Ranked list of open scientific questions

Ranking criterion (my judgement): how likely a TN expert is to add something a standard ML group would not, multiplied by how open the question is and by its payoff. Every entry is a question for which I found no conclusive answer.

1. **Does the measured entanglement scaling along the token axis justify hierarchical (tree/MERA-like) sequence mixers or KV representations that beat log-linear/semiseparable baselines at scale?**
   - **Why it is promising:**
     - Attention matrices show area law + log correction (one study, LLaMA 1B/8B fine-tuning; [2601.06788](https://arxiv.org/abs/2601.06788)).
     - Attention decay is stretched-exponential and short cutoffs cost +96% PPL ([2609.34292](https://arxiv.org/abs/2609.34292)).
     - SSMs are bond-N semiseparable operators ([2405.21060](https://arxiv.org/abs/2405.21060), snip).
     - Log-linear (HODLR) attention gives small gains (WikiText 22.44 → 22.11 on Mamba-2; [2506.04761](https://arxiv.org/abs/2506.04761)).
   - **Why it is open:** I found no paper that measures entanglement scaling of attention or hidden states over long contexts and designs a MERA/tree mixer from it, or that tests such a mixer against these baselines.

2. **Can a full-environment (non-diagonal, e.g. Kronecker-factored Σ_x or Fisher) DMRG/ALS truncation make MPO/TTN compression of weights or KV match or beat SVD-LLM at matched parameters, and why did the full-covariance oracle lose held-out?**
   - **The record so far:**
     - Diagonal-only methods exist: AWT [2610.10085](https://arxiv.org/abs/2610.10085) and AMPO/FWMPO [2612.30995](https://arxiv.org/abs/2612.30995).
     - AWT still loses to SVD at matched compression (8.76 vs 8.71 at 2×).
     - Full covariance wins its training objective in 80/81 cases but wins held-out in only 28/81.
     - AWT explicitly did not build a non-isotropic TT solver.
     - 2606.03465 claims reweighting cannot fix TT, but from worst-case bounds only.
   - **Why it is TN-native:** this is DMRG environment construction plus regularisation.

3. **Is there any basis, gauge or ordering in which trained LLM weights have MPO-cut spectra decaying faster than their SVD spectra, and can training-time locality regularisers create one at no quality cost?**
   - **Evidence so far is all negative and thin:**
     - An NPR repo on a 135M model (trained ≈ shuffled ≈ Gaussian on MPO cuts; gauges change error by ≤ 0.01) [repo](https://github.com/FanXuTheRealOne/llm-entanglement-compression).
     - An agent-produced preprint on 2 matrices (98%-energy rank 3804 vs 3713) [2609.34292](https://arxiv.org/abs/2609.34292).
   - **Missing pieces:**
     - Optimised residual rotations / permutations: EinSort shows permutation storage can exceed FP16 [2606.08565](https://arxiv.org/abs/2606.08565).
     - TT-rank measurements after topographic training: TopoNets reports dimensionality only [2501.16396](https://arxiv.org/abs/2501.16396).
   - **Value of an answer:** a decisive, peer-reviewed negative (or positive) result would settle the premise of most weight-MPO work.

4. **A theory and systematic measurement of which natural modes are low-rank (sharing) vs index-like (specialisation): expert, head, layer, token, feature, task/update.**
   - **Index-like:**
     - Expert mode: TD-MoE keeps r₁ = 54/64 [TD-MoE](https://zeyiwen.github.io/papers/iclr26-td-moe.pdf); "not interchangeable" [2606.03465](https://arxiv.org/abs/2606.03465).
     - KV head/layer modes [2609.28029](https://arxiv.org/abs/2609.28029).
   - **Low-rank:**
     - Update stacks [2506.09105](https://arxiv.org/abs/2506.09105).
     - Relation stacks [2510.26543](https://arxiv.org/abs/2510.26543).
     - Shared-core experts when trained that way [2203.01104](https://arxiv.org/abs/2203.01104).
   - **Status:** the survey lists the question as open (§9.3) [2608.30505](https://arxiv.org/abs/2608.30505). No unified study exists.

5. **Do token-dependent TN factorisations of attention activations (TPA, KPA, Tucker attention) hold up under independent, multi-seed replication at ≥ 1–7B and on long-context tasks, and what explains their parity with MHA?**
   - **Evidence:**
     - Results come from the authors' own runs only ([2501.06425](https://arxiv.org/abs/2501.06425), [2610.12657](https://arxiv.org/abs/2610.12657), [2603.30033](https://arxiv.org/abs/2603.30033)).
     - KPA copies TPA's baselines.
     - Gains are 0.5–2 points of zero-shot average.
     - I found no theory of why rank-R token-dependent K/V lose little.

6. **Optimisation of TN-parameterised layers: do genuine DMRG/ALS or Riemannian fixed-rank sweeps (with canonical-form gauge fixing) beat Adam/Muon on TT/MPO layers, and do they avoid the causality trap at scale?**
   - **Evidence:**
     - MetaTT's "DMRG" is rounding only, yet it helps (RoBERTa-large RTE .640 → .701); a true DMRG is left to future work [2506.09105](https://arxiv.org/abs/2506.09105).
     - The causality trap is shown on spin chains only [2505.06419](https://arxiv.org/abs/2505.06419).
     - No Riemannian-TT transformer study was found.
     - BTT needs weight normalisation for stability [2406.06248](https://arxiv.org/abs/2406.06248).

7. **Scaling laws for TN-structured layers trained from scratch: does any TN family (TT, MPO, BTT, Kronecker) have a better compute- or memory-scaling exponent than dense or low-rank?**
   - **Evidence:**
     - The only controlled LM comparison is GPT-2 124M on 2.5B tokens, where TT is worst (3.874 vs low-rank 3.621, dense 3.345) [2608.30505](https://arxiv.org/abs/2608.30505).
     - BTT's GPT-2 gains may come from the LM head [2406.06248](https://arxiv.org/abs/2406.06248).

8. **Generation-side TN surrogates:**
   - **Questions:**
     - Can uMPS/Born machines (signed amplitudes, exact regular-language conditioning) beat HMMs at equal parameters as LLM-distilled surrogates for constrained decoding?
     - What is the bond-dimension scaling of distillation error?
     - Do MPS/TT joint heads beat CP/HMM heads for multi-token prediction?
   - **Evidence:**
     - Ctrl-G uses a 2B-parameter HMM [2406.13892](https://arxiv.org/abs/2406.13892).
     - The RE-conditioned uMPS sampling theory exists [2003.01039](https://arxiv.org/abs/2003.01039).
     - CP/HMM MTP heads give 1.17× over independent MTP [2511.11346](https://arxiv.org/abs/2511.11346).
     - No MPS-head or uMPS-surrogate comparison was found.

9. **TN-structured optimiser states and gradients with natural modes (layer × head × feature) for LLMs.**
   - **Evidence:**
     - Head-wise Muon gains are small and from single runs [2610.24938](https://arxiv.org/abs/2610.24938).
     - TensorGRaD is shown on neural operators only [2501.02379](https://arxiv.org/abs/2501.02379).
     - The survey lists this as open (§9.3).

10. **Do TN adapters offer a real advantage over well-tuned LoRA, and is that advantage confined to parameter-count-sensitive settings (DP, many-adapter serving, multi-task)?**
    - **Evidence:**
      - LoRA baselines vary 80.8–86.2 on the same model and task across papers ([2406.00132](https://arxiv.org/abs/2406.00132), [2509.03234](https://arxiv.org/abs/2509.03234)).
      - Under tuning matched for LoRA, LoRA wins ([2608.30505](https://arxiv.org/abs/2608.30505) Table 17).
      - There is no memory benefit ([2410.04060](https://arxiv.org/abs/2410.04060)).
      - The DP benefit is shown only on GPT-2 ([2601.10045](https://arxiv.org/abs/2601.10045)).

11. **Does exact tensor structure (bilinear / polynomial layers decomposed with CP/TT) give interpretability that scales beyond ~1B and beats dense baselines?**
    - **Evidence:**
      - Bilinear models are tested up to TinyLlama-1.1B fine-tuning [2410.08417](https://arxiv.org/abs/2410.08417).
      - The only controlled bond-space test (MNIST) found dense comparable [2505.20132](https://arxiv.org/abs/2505.20132).
      - The survey calls it promising but new.

12. **Is there any regime where quantum/unitary TN adapters beat classical adapters at equal trainable parameters?**
    - **Evidence:**
      - The best result is −1.4% PPL with 2-qubit blocks, while an unconstrained classical adapter reaches 3.29% [2605.05914](https://arxiv.org/abs/2605.05914).
      - A classical sibling wins in QSA [2612.10917](https://arxiv.org/abs/2612.10917).
      - The dequantisation framework exists [2307.06937](https://arxiv.org/abs/2307.06937).
    - **Ranking:** lowest, because the evidence leans negative.

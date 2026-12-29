# Pilot experiments

Needs PyTorch, Transformers 5.x, `datasets`, and one 24 GB GPU. Section numbers refer to the [report](../reports/tn-llm-compression-survey-and-proposal.md).

| Script | What it does | Output in `results/` | Report |
|---|---|---|---|
| `tnlib.py` | Factorizations: SVD, activation-weighted SVD, TT-SVD, two-core MPO fitted in the full activation metric, plain rounding, minimal GPTQ | | |
| `test_tnlib.py` | Self-tests of the library | | |
| `gsweep.py` | Error against MPO block granularity at a fixed parameter count | `gsweep*.json` | 5.1 |
| `ppl.py` | Whole-model perplexity after replacing the weights | `ppl_*.json` | 7 |
| `collapse_check.py` | Finds which block makes truncated models collapse | printed | 7 |
| `attribution.py` | MPO or SVD by matrix type, on two text domains | `attribution_*.json` | 5.4, 7 |
| `attn_only.py` | MPO, SVD and rounding on attention only, at 1.7B and 8B | `attn_only_*.json` | 7 |
| `shared_modes.py` | Shared subspace across experts and across layers | `shared_modes.json` | 7 |
| `spectra.py` | Singular spectra of SVD and higher-order MPO cuts | `spectra_*.json` | |
| `tn_quant.py` | MPO and SVD factors stored at 4 or 3 bits against RTN and GPTQ (act-order) at equal bytes, attention only; also whole-model GPTQ checked against published Qwen3-8B numbers | `tn_quant_*.json` | |
| `heal.py` | Healing by distillation with quantization in the loop, equal tokens: MPO with low-bit cores against quantization-aware GPTQ | `heal_1p7b.json.*` | |

`ppl_*all-layers.json` includes the layer-2 MLP, which collapses the model by itself, so use the `skipL2mlp` files.
The GPTQ in `tnlib.py` is minimal and underperforms published versions. Use the act-order GPTQ in `tn_quant.py`, which matches published Qwen3-8B numbers.

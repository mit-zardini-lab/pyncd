---
tags: [meta, log]
date: 2026-12-02
end: 2026-12-03
author: Claude Fable 5.2, effort low
---

# 2026-12-02 Expressing Amazon Ergo

## Task

"following the instructions in the repo, create a diagram for the latest amazon ego models", corrected by the user to "ergo models". The user then asked four more things in the same session. "residual gate can be turned into an operator block, right? also, launch a critic to check everything". "Can you organize the diagram to make it less wide, but be well-organized? Also make a version with the caches shown, and with the quantizations." "we've already got the caches, so maybe do two things (1) make a cache-free version (2) see how autoderived v actual caches compare (do this in a separate notebook)". "Mix is broadcasted over x in its second and third input, critically see if you can make other fixes as well, including the softplus exponent in the quantized form."

## Outcome

Amazon Ergo, released by Amazon Frontier Model Research on 2026-12-01, is written as one expression in `notebooks/sota/AmazonErgo/`. `notebooks/website/modern/AmazonErgo.ipynb` draws it part by part with its figures saved inline and writes the interactive page `notebooks/website/output/modern/AmazonErgo/index.html` with four variants: the model with no cache and the pass over new tokens, each in the reals and with the quantisations of the BF16 checkpoint. `notebooks/caching/ComparingDerivedAndReleasedCaches.ipynb` compares the caches of three derivations with the caches of the reference, and the caches derived from the model as built are the caches of the reference. `notebooks/website/modern/validate_amazon_ergo.py` holds 38 checks and `notebooks/sota/AmazonErgo/validate_quantised_amazon_ergo.py` holds 12, and all pass. The MXFP4 and MXFP8 checkpoints are not expressed. No expression was evaluated on numbers, and the page was not opened in a browser.

## Features touched

- [[SOTA Model Notebooks]], extended with a section on the package.
- [[Website Notebooks]], extended with the notebook, its validators and its page.
- [[Quantization]], extended. `BoxPolicy` took four options, `projections`, `normalisations`, `operands` and `softmax`, the rules `projected`, `normalised` and `boxed` read them, and a softmax took a rule of its own.
- [[Deriving Caches by Dragging the New Tokens]], used unchanged for three derivations, and linked to the comparison notebook.
- [[Representing Models]], read. The package follows its rulings on groupings, on a linear map followed by a cut, and on a weight that produces an axis.
- [[Caching Between Passes]], read.
- [[Agent Log Index]], given its first entry. The folder `obsidian/00-meta/logs/` did not exist in this checkout and was created.

## Code changed

- `notebooks/sota/AmazonErgo/`, new: one module per mechanism, following `notebooks/sota/MiMoV26Pro/`, with `quantised_whole_model.py`, `validate_quantised_amazon_ergo.py`, the wording file, and five data files read from the checkpoints: the two configurations, the tensor formats of the two checkpoints, and the ranges of the correction biases.
- `notebooks/website/modern/AmazonErgo.ipynb` and `notebooks/website/modern/validate_amazon_ergo.py`, new.
- `notebooks/caching/ComparingDerivedAndReleasedCaches.ipynb` and `notebooks/caching/amazon_ergo/`, new.
- `notebooks/website/output/modern/AmazonErgo/index.html` and `AmazonErgo.html`, written by the notebook.
- `quantization/registries/operator_quantisations.py` and `quantization/processing/quantise_model.py`, extended with `ProjectionQuantisation`, the four options of `BoxPolicy` and the rule of a softmax.
- `CLAUDE.md`, the count of validators beside the website notebooks, eleven to twelve.

## What was learned

- The checkpoints ship no modelling code. The reference is `src/transformers/models/ergo/modeling_ergo.py` of `huggingface/transformers` at the commit `b5345886ab5a`.
- The residual gate of the reference multiplies the hidden state by `sqrt(1 + g) exp(-softplus(rho) / 2)` for the gate `g = sigmoid(rho)`. In the reals that factor is `sqrt(1 - g^2)`. In FP32 the two differ where `g` rounds to one, near a weight of 17.
- The residual gate is two boxes. RGate reads the weight and returns the gate and the factor of every channel, and Mix is the gated sum, computed once per token and per channel. The user asked for a box after the first version wrote the gate out in every sublayer, and then pointed out that the one box of the second version was broadcast over the tokens in its two state operands. `confirm_broadcast_expansion` refuses a Mix holding the sigmoid, because the expansion computes the sigmoid once per token, so the factors are computed in a box of their own, as the MiMo package computes the exponential of its sink outside its core. With the gate as boxes, the whole model at the wrap setting 1200 holds one layer in each row and is half as wide as the first figure.
- A box is confirmed as broadcast over two axes with different readings per operand. `broadcast_block_over_axes(body, (x, m), ((1,), (1,), (0, 1), (0, 1)), name)` reads the two factors at the channel and the two states at the token and the channel, with a body on arrays of no axis.
- The sizes of the expression give 1,105,550,917,632 parameters, which is the count of the tensors of the checkpoint, and Hugging Face reports 16,128 more for the BF16 checkpoint, which is the 63 correction biases of 256 entries. The 55 billion of the model card is reached by counting 8 routed experts per mixture and the output head and leaving out the embedding table, and the card does not define the count.
- The reference holds the hidden state in FP32 and computes each sublayer in BF16. `ErgoLinearWithFP32Output` reads BF16 operands and returns its FP32 accumulator, which the rules of `quantization` could not state, and neither could a normalisation reading and returning FP32 beside BF16 activations. Both are now options of a `BoxPolicy`, and a titled block named in `boxes` takes them as a box does.
- The MXFP4 integration of `transformers` at the pinned commit replaces the experts of `GptOssMLP` alone, and the model card directs a user of `transformers` to the BF16 checkpoint.
- `derive_cached_pass` gives three different sets of caches for one model. From the model as built it gives the caches of the reference. With the rotary box allowed over the cache it caches the keys before their rotation. From the CausalSlide it caches the normalised hidden state in BF16, four times the bytes, and runs the key and value projections at every slot.
- Every mixture of the checkpoint holds at least 127 positive correction biases of 256, so marking the kept experts by the sign of their biased scores agrees with the reference. The biases and the tensor formats were read from the shards by HTTP range requests, with no download of a shard.
- A scalar `ops.Arithmetic` composed after a product of wires does not lift itself over the axes of one factor. `hold(GATES) * over((m,), residual_factor())` is the working form.
- `tutil.type_search` returns equal terms once, so a validator counting two equal weights finds one.
- A validator that compares a list of operator class names does not fail when two wires are exchanged or one elementwise map replaces another. Comparing the `agent_display` listing of a box with a listing written in the validator fails on both.

## Negative results

- The first validator passed on five deliberately wrong models found by the critic: the two factors of the residual gate exchanged, the sigmoid of the router replaced, the bias added before the copy of the scores, the epsilon of the layer normalisations dropped, and the rotary table conjugated. Its checks compared operator class names and `numpy` against `numpy`. The checks now compare listings, and each of the five, and a sixth removing the shared expert, fails at least one check.
- The first expression normalised the outputs of the experts over the slots and the experts before the view named Diagonal, which stated 8 by 8 normalisations the reference does not compute. The view now stands after the down projection, and the gain is a weight read at the chosen experts.
- The first notebook said that a full attention layer reads no position, that a gate weights an output of a fixed size, and that a drafter and a logits processor exist. The first two were false and the last two had no source. All four were removed or corrected.
- The second quantised form rounded at another point than the reference in three places: it scaled the attention scores in FP32, added the shared expert in FP32, and wrote the cast of the hidden state to BF16 three times inside the box of a sublayer. The user asked for a critical pass, and all three were removed. A softmax has a rule of its own with the option `softmax`, a box requires its operands at the option `operands`, and the block of the routed experts ends in the sum under the gates, as `ErgoExperts.forward` does, so the sum is rounded before the shared expert is added.
- The second expression wrote the factor of the hidden state as `sqrt(1 - g^2)`, which equals the form of the reference in the reals alone. The quantised form computes the factor in FP32, where the two differ, so the expression now holds the form of the reference.
- With the cast of the hidden state inside the attention box, the pass derived from the CausalSlide cached the hidden state in FP32, eight times the bytes of the reference's caches. With the cast in front of the box, where the reference writes it, the same derivation caches BF16, four times the bytes. The first number was a consequence of the misplaced cast.

## Verification

- `python3 notebooks/website/modern/validate_amazon_ergo.py`: 38 of 38 checks passed.
- `python3 notebooks/sota/AmazonErgo/validate_quantised_amazon_ergo.py`: 12 of 12 checks passed.
- `python3 validations/run_validations.py` on the changed paths: the result is in the last message of the session.
- Six mutations of the package, run through the critic's `mutate.py` in the scratchpad, each failed at least one check of the first validator.
- Both notebooks were executed under their own modes and saved with inline figures, 18 and 3. The whole model in the reals and quantised, the quantised mixture, the quantised cached pass and a figure of each derivation were looked at as images.
- A critic agent reviewed the first version against the downloaded reference sources and found no mismatch between the expression and the reference.

## Gaps

No item of [[Open Gaps]] was opened, closed or moved. Two limits met here are candidates for it. `ops.Normalize` holds a gain per position of the normalised axes alone. No rule of `quantization` states the rounding of an operand in front of an MXFP4 projection for this model, because the runtime serving it was not read.

## Follow-ups

1. Open the page in a browser and check the selector, the inspection boxes and the legend of each of the four variants.
2. Read the Ergo implementations of SGLang and vLLM, and express the MXFP4 checkpoint.
3. Evaluate the expression numerically against `ErgoForCausalLM` at a small configuration, as `notebooks/sota/KimiK3/evaluate_numerically.py` does for Kimi K3.
4. Read the SDPA and flash attention paths of the reference and state where each kernel rounds.
5. Apply the writing rules to the names inherited from the MiMo package, which the critic listed: single-letter axis names, `term: object` annotations, and tuples in `CachesOfAMode`.

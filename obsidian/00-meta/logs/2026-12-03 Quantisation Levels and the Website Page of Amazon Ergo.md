---
tags: [meta, log]
date: 2026-12-03
author: Claude Fable 5.2, effort low
---

# 2026-12-03 Quantisation Levels and the Website Page of Amazon Ergo

## Task

"can you pull the mit zardini lab website into /Public_Repos? Also, can you update the website code to use multiple quantizations, and then provide these versions of the algorithm? They can be expressed in .py files, make it really easy and modular to choose the quantization level of the model throughout the code so that this is an extendable strategy. Also, add a diagram page for the Ergo model. Don't push anything yet."

## Outcome

The lab website, `mit-zardini-lab/mit-zardini-lab.github.io`, is cloned beside this repository, as `../mit-zardini-lab.github.io`. A model now states the sets of quantisations it runs with as one tuple of `QuantisationLevel`s, and Amazon Ergo states three: BF16, MXFP8 and MXFP4, one for each released checkpoint. Its page carries eight variants, the Decode and the Cached pass each in the reals and at the three levels. The diagram viewer of the website shows one number format button for the reals and one for each level of the model on screen, and the page of Amazon Ergo is added to the website on the branch `amazon-ergo-and-quantisation-levels`. Nothing is committed in either repository and nothing is pushed.

## Features touched

- [[Quantization]], extended with `quantization/processing/quantisation_levels.py` and a section on levels.
- [[Website Notebooks]], extended with the variants of a pass at every level, the identifiers read by the viewer of the website, and the steps that copy a page into the website.
- [[SOTA Model Notebooks]], corrected: the section on Amazon Ergo said that the MXFP4 and MXFP8 checkpoints are not expressed.
- [[Diagram Viewer]], read. The toolbar changed here is the website's own, in `js/diagram-viewer.js` of the website, and tsncd was not changed.
- [[Agent Log Index]], given this entry.

## Code changed

- `quantization/processing/quantisation_levels.py`, new: `QuantisationLevel`, `check_levels`, `level_identified`, `with_weights_held_in`, `quantise_at_level` and `quantise_at_every_level`.
- `notebooks/display/quantisation_level_variants.py`, new: `PassAtEveryLevel` and `variants_of_pass`, which writes the variant in the reals and one variant for each level.
- `notebooks/sota/AmazonErgo/released_quantisation_levels.py`, new: `CHECKPOINTS`, `LEVELS`, `forms_at`, `cast_counts_at`, `operator_roles_at`, `with_explanation_tables_at`, `level_table` and `cast_table`.
- `notebooks/sota/AmazonErgo/assemble_page_variants.py`, rewritten to read `LEVELS`. The identifiers `decode-quantised` and `cached-quantised` became `decode-bf16` and `cached-bf16`.
- `notebooks/sota/AmazonErgo/reference_links.py`: the pins of `Amazon-FMR/Ergo-mxfp8` and of the cookbook of SGLang.
- `notebooks/sota/AmazonErgo/mxfp8_checkpoint_tensor_formats.json` and `released_mxfp8_config.json`, new, read from the checkpoint at the commit `b6194d88041d` on 2026-12-03.
- `notebooks/sota/AmazonErgo/validate_quantised_amazon_ergo.py`: five checks added, 17 in all. `notebooks/website/modern/validate_amazon_ergo.py`: the check of the page variants rewritten for eight variants.
- `notebooks/website/modern/AmazonErgo.ipynb`: a section on the three levels with two tables and two figures, 33 cells.
- In the website: `_plugins/diagrams.rb` (`gather_quantisations` replaces `pair_quantisations`, and `variant_choices` is recorded), `_includes/diagram-viewer.html`, `js/diagram-viewer.js`, `css/diagrams.css`, `_data/diagrams.yml`, `diagrams.html`, and `diagrams/amazon-ergo/` with the page and two preview images.

## What was learned

- The three checkpoints differ in two tensors of each of the 63 layers holding a mixture: the up and the down projection of the routed experts. Every other tensor has one datatype and one shape in all three. The BF16 checkpoint stores the up projection as `[256, 8192, 4096]`, with the axis read by the projection in the middle, and the two block-scaled checkpoints store it as `[256, 4096, 8192]` and `[256, 4096, 4096]`, with that axis last and one scale byte per 32 values of it.
- The configuration of the MXFP8 checkpoint names `activation_scheme: dynamic` and `weight_block_size: [1, 32]`, and that of the MXFP4 checkpoint names `quant_method` alone.
- The cookbook of SGLang states that only the 256 routed experts are quantised in the two block-scaled checkpoints. The main branch of `sgl-project/sglang` held a cookbook page, a configuration snippet and two command files for the model on 2026-12-03, and no modelling code. The cookbook places the code in the container image `lmsysorg/sglang:ergo`.
- The rule `projected` already states both levels. A weight with fewer bits than an activation has its operand rounded to `rounded_operands`, and naming BF16 there leaves the operand as it arrives. No rule was added.
- The viewer of the website already paired variants by their identifiers. Reading the prefix of the variant ending in `-unquantised` generalises the pair to any number of levels with no change to the page format or to tsncd, and the eleven pages already on the website keep their toolbar.
- The viewer counted the choices of its variant selector as the variants less the paired groups, which is wrong for a group of four. The build now records `variant_choices`.

## Negative results

- The kernels running the MXFP8 and the MXFP4 checkpoint were not found in any public repository read, so no level states how they round. The MXFP8 level reads the word `dynamic` of the configuration as the rounding of each operand to MXFP8, and the MXFP4 level leaves the operand in BF16 because its configuration names no scheme. Both readings are inferences from a configuration file.
- The website could not be built here. Its `Gemfile` asks for Ruby 3.3, and the machine holds Ruby 2.6 and no Jekyll. The methods of the build plugin were run under Ruby 2.6 with Jekyll stubbed, and the template was rendered by `python-liquid` in a virtual environment in the scratchpad.
- The code search of GitHub refused further requests after about a dozen searches in a minute.

## Verification

- `validate_quantised_amazon_ergo.py` passes 18 of 18 and `validate_amazon_ergo.py` 41 of 41, counted at the end of the session.
- The notebook was executed under its own modes and saved with 21 inline figures, and the page was written. The figure of the mixture at the MXFP8 level was looked at as an image.
- The recording of variants by `_plugins/diagrams.rb` was run on all twelve exports of the website. The five pages with a quantised pair keep `unquantised` and `quantised`, and Amazon Ergo records four quantisations in two paired groups.
- A headless Chromium drove the rendered viewer through 20 checks: the four buttons of Amazon Ergo, a switch to each level and back to the reals, the cached pass opening at the level on screen, an address naming a level, GLM-5.3 keeping its two buttons, MiMo-V2.6-Pro showing none, the inline viewer switching models, and the dropdown at the width of a phone. All pass. The page of Amazon Ergo was looked at in that browser in the reals and at MXFP4.
- The two preview images were captured from the page at 1440 by 900 pixels.

## Later in the session

The user asked to see the website locally, then asked whether the box named Mix "is really just a gated sum", then asked for it "expanded out ie not an operator box", and asked that the prose shown to users follow the writing guide.

- The website was built by Jekyll 4.3.2 and served at `http://127.0.0.1:4000/`. Homebrew's keg-only `ruby@3.3` was installed. The gems were installed into the scratchpad with `SDKROOT` set to the 26.5 SDK, because the linker refused the 27.0 SDK. macOS refused the code signature of the compiler of `sass-embedded`, so the build used `jekyll-sass-converter` 2.x through a copy of the `Gemfile` kept in the scratchpad. The build closes the first follow-up below for every part except the Sass version.
- `layer_stack.GATED_SUM` and its box Mix were removed. `residual_sublayer` now ends in `mix_over_every_token`, two products and one addition inside the block of the gated residual. The quantised form is unchanged in its casts, 14 from BF16 to FP32 and 17 back. The policy lost its entry for Mix, because the three operations compute in the FP32 of their operands.
- The user then asked for two gated residuals in each row, the residual gate box near the top, and the hidden state from before the sublayer along the bottom. Seven ways of writing the same residual were drawn. The order of the parts of a product and the order of the two products changed nothing in the first column, where the weight and its box always stood below the wires entering the block. Putting the three operations of the mix in a block titled Gated Sum, whose domain reads the gate and the factor before the two states, drew the box at the top and the hidden state along the bottom. `PAGE_WIDTH` is 1500, which holds the two gated residuals of a layer in a row.
- The user asked "Are you sure the quantizations for MXFP8 and MXFP4 are right?". The stored formats of the expert projections are established by the headers, the cookbook of SGLang and the recipe of vLLM. The operand formats are inferences and may be wrong, and `released_quantisation_levels` now says so with the evidence: the evaluation configurations of vLLM pair MXFP4 weights with BF16 and with MXFP8 activations under different kernels, and `dynamic` gives no size for the group of an activation scale. Neither runtime held modelling code for the model on its main branch.
- A scan of the wording file and of the notebook for the constructions rejected by `CLAUDE.md` found three sentences, each a relative clause with its noun as the object, and each was rewritten. The scan matched patterns and is no full reading.
- Both validators pass, 38 of 38 and 17 of 17. The page was copied to the website again with new preview images and looked at in the local site at the BF16 level.

## Two critics

The user asked for a critic of the quantisations and a last check of the architecture. Two agents were given the reference files and the package and none of the conclusions above.

The critic of the architecture found no difference between the expression and `ErgoForCausalLM.forward` for the released configuration. It found that 38 checks passed on models with no residual structure in layers 1 to 63, with no final normalisation, with a bias on a linear map, with another formula under the name of the sigmoid, and with other values in the table of constants. `validate_amazon_ergo.py` now holds 41 checks, and every mutation in the harness of that critic now fails a check or fails to build.

The critic of the quantisations found two errors of substance, and both were confirmed against the sources.

- `transformers` selects SDPA when no attention is asked for (`modeling_utils.py` L1855 to L1856), so the eager attention followed by the BF16 level is not the default. The level is unchanged, and the module, the table and the notebook now say which attention it follows.
- The MXFP4 level left the operand of each expert projection in BF16, by an argument from the silence of a configuration file. The fused kernel of the public DeepGEMM takes FP8 operands with FP4 weights, and both runtimes name DeepGEMM for the routed experts. The MXFP4 level now rounds its operands to MXFP8, as the MXFP8 level does, and the earlier statement that no public kernel could be read was wrong.

Smaller corrections from the same report: the count of boxes named by the policy, a sentence claiming five places of upcasting with a pair of casts each, the statement that the gates are held in FP32, the line at which the scores of the eager attention become FP32, the description of the router, and a garbled sentence naming the commits. The headers of all 65 shards of the BF16 checkpoint were read, where four had been read before, and they agree with the sample. `validate_quantised_amazon_ergo.py` now holds 18 checks, with the bodies of the full attention core and of the dense MLP listed.

Left as they are, and stated in the notebook: the normalisations of the query heads, the key heads and the shared expert read and return BF16 with their FP32 arithmetic inside the operator, the caches of the two block-scaled levels hold BF16 where the settings of vLLM hold FP8 in the full attention layers, and the golden listings of the validators are transcriptions of the output of the pass checked by reading the reference.

## Gaps

No item of [[Open Gaps]] was opened or closed. The website was not built by Jekyll, so the Liquid of `_includes/diagram-viewer.html` was rendered by another implementation of Liquid. No expression was evaluated on numbers.

## Follow-ups

1. Build the website with Ruby 3.3 and Jekyll before the branch is pushed.
2. Read the kernels of `lmsysorg/sglang:ergo` and of vLLM, and correct the operand formats of the two block-scaled levels where they differ.
3. Give GLM-5.3, DeepSeek-V3 and Kimi K3 a tuple of levels where their releases hold several formats.

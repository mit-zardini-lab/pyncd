# Claude Fable 5.2, effort low.
'''Amazon Ergo as a morphism in Br, one module per mechanism of the reference
implementation and one per piece of wiring that joins the mechanisms into a model.

Amazon Frontier Model Research released the model on 2026-12-01 as three checkpoints
of one architecture, in MXFP4, MXFP8 and BF16. The checkpoints ship no modelling code.
The reference implementation is `ErgoForCausalLM` of the Hugging Face `transformers`
library, and `reference_links` pins every link to it.
`notebooks/website/modern/AmazonErgo.ipynb` draws the model part by part in the reading
order of the forward pass, explains each part against the reference, derives the pass
over new tokens, and writes the model and the pass into one interactive page. The
notebook holds the prose and the figures, and
`notebooks/website/modern/validate_amazon_ergo.py` holds the claims it makes.

    block_titles_and_descriptions
                            every block title, block description and inspection-box
                            sentence of this package, held in
                            `block_titles_and_descriptions.json` and loaded into the
                            dataclass `TEXT`, imported as `text`
    reference_links         the pinned links into `modeling_ergo.py` and the files of
                            `transformers` that decide what a sliding window reads and
                            keeps, and into the configuration of the checkpoint
    released_constants      the rotary base, the two epsilons and the routed scaling
                            factor, with the value each has in the reference
    declared_axes           every structural axis and the arrays carried by the wires
    rotary_embedding        the box turning the 128 channels of a query head or a key
                            head of a sliding window layer
    grouped_query_attention the queries and the keys with the RMS normalisation of
                            every head, the values, the views reading the earlier
                            tokens, the attention core and the output projection
    attention_modes         full attention, which holds no rotary embedding, and
                            sliding window attention, each one box
    feed_forward            the up projection, the rectified and squared activation
                            and the down projection, and the dense MLP of layer 0 as
                            one box computed once per token
    mixture_of_experts      the router box, the 256 routed experts each followed by
                            an RMS normalisation with a gain of its own, the shared
                            expert and the combine, as one box computed once per token
    layer_stack             the residual that normalises a sublayer before and after
                            and mixes its output with the hidden state through the
                            residual gate box, the 64 layers, and the count of
                            the layers of a term
    whole_model             the embedding, the layer stack and the output logits, the
                            released sizes, and the lookups by which a figure asks for
                            a part
    slide_causal_reads      the model in the CausalSlide, the form a figure is drawn in
    derive_cached_amazon_ergo
                            the pass over new tokens, derived from the model by
                            `caching/algebra/derive_cached_pass.py`
    operator_explanations   the tables that fill the inspection box over an operator,
                            a weight or a view
    assemble_page_variants  the two forms the interactive page switches between
    router_correction_bias_ranges.json
                            the smallest and the largest correction bias of the router
                            of every mixture and the number of positive ones, read
                            from the checkpoint
'''

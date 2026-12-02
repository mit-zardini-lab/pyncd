# Claude Opus 5.5 (1M context), effort 40.
'''Causal linear attention, the cache derived for it, the running sums the reference
carries between passes, and the passes between the two.

`notebooks/linear_attention/validate_surveying_linear_attention.py` runs the passes
against the model.
`obsidian/08-caching/Caching Linear Attention as a Running Sum.md` states the
mathematics.

    causal_linear_attention   the model of Katharopoulos et al. (2020), its feature
                              map, and the axes of a pass of generation
    fold_the_earlier_tokens   the pass with the slots split at the last earlier token,
                              the pass with the earlier tokens summed first, and the
                              pass carrying the running sums
    count_cache_traffic       the bytes held, loaded and appended by the caches of a
                              pass, and its operations, read off its cache seeds
    run_passes_in_torch       the model, a pass run repeatedly with its caches
                              carried, and the recurrence of the reference, in PyTorch
'''

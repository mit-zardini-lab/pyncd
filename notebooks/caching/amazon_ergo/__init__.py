# Claude Fable 5.2, effort low.
'''The caches of Amazon Ergo as `caching.algebra.derive_cached_pass` derives them,
beside the caches of the reference implementation.

    compare_derived_and_released_caches
                    the caches of three derivations of the pass over new tokens,
                    the caches `ErgoAttention` hands to the `DynamicCache` of
                    `transformers`, the tokens each keeps over a run of passes, and
                    the memory each takes

`notebooks/caching/ComparingDerivedAndReleasedCaches.ipynb` states the comparison and
asserts it.
'''

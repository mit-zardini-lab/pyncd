# linear_attention - the recurrences that linear attention and its successors run over
# the tokens, written in the three forms a model is computed in, and the rewrite that
# turns the pass carrying a cached state into the chunkwise form used in training.
# Written by Claude Opus 5.5 (1M context), effort 40, on 2026-10-08.
#
#   algebra/recurrence_variants          the axes a recurrence reads, the decays and the
#                                        writes it may apply to its state, and the
#                                        published variants as pairs of the two
#   registries/state_decays              per decay, the shape of its operand and the
#                                        multiplication of the state by it
#   registries/state_writes              per write, the operands it reads and the
#                                        update of the decayed state
#   registries/recurrence_wording        the description an inspection box shows over
#                                        each block the builders write
#   registries/reference_recurrences     per published mechanism, its reference code
#                                        pinned to a commit
#   algebra/compose_named_wires          a composition written as operations applied
#                                        to named wires, with runs of steps as blocks
#   algebra/express_recurrent_form       the loop over the tokens carrying the state,
#                                        and the pass over new tokens that starts from
#                                        a cached state and appends the last one
#   algebra/express_parallel_form        the masked form of an additive recurrence, in
#                                        which every token reads every earlier one, and
#                                        the pass over new tokens that reads the cached
#                                        state for the earlier tokens
#   algebra/loop_the_pass_over_chunks    the cache of a pass read as a loop variable,
#                                        and the pass repeated over the chunks of the
#                                        tokens, which is the chunkwise form
#   algebra/state_monoid                 the summary of a run of tokens as a pair of a
#                                        transition and a write, the product of two
#                                        summaries, and its unit
#   algebra/count_operations_of_a_form   the operations on the tensor cores and on the
#                                        scalar units, and the steps in sequence
#   validate_linear_attention            the checks
#
# `obsidian/08-caching/Linear Attention as a Fold over the Tokens.md` states the
# mathematics, and `notebooks/linear_attention/SurveyingLinearAttention.ipynb` applies
# it.

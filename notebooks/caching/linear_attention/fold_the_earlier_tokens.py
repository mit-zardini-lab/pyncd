# Claude Opus 5.5 (1M context), effort 40.
'''The three passes between the derived cache of causal linear attention and the cache
used in practice.

`derive_cached_pass` caches the mapped keys `phi(k)` and the values `v` of every earlier
token, and the mask reads the cached axis `x_old + x_new` at `|x_old| + i_new - i_w`.
Each pass below is written by hand in three steps from that derived pass, and each
computes the model's results at the new tokens.

1. `pass_with_the_slots_split` reads the slots of every new token as the earlier tokens
   followed by the slots among the new tokens. The earlier tokens are read whole for
   every new token, and the new tokens through the causal mask of the pass. The two
   runs of slots are concatenated, and the L1 norm and the weighted sum run over the
   concatenation.
2. `pass_with_the_earlier_tokens_summed_first` contracts the cached keys against the
   cached values over the earlier tokens before the queries meet them, which is
   possible because the weight `phi(q_i) . phi(k_j)` is a contraction over the key
   channels. The normaliser of the earlier tokens is the queries against the sum of the
   cached keys. The two parts are added, numerator to numerator and normaliser to
   normaliser.
3. `pass_carrying_running_sums` loads the two sums over the earlier tokens, `S` and `z`,
   from caches of their own instead of computing them from the keys and the values of
   every earlier token, and appends the sums over every token of the pass. A sum over
   the tokens up to the last earlier one is the prefix sum read at that token, so each
   cache holds one kept token of the prefix sum, and the grab loads the entry appended
   by the last pass.

The first two passes load and append the caches named by `derive_cached_pass`, on the
slots given to those names by `caching.registries.standard_expansions.slot_of_cache`, so
the first two passes and the derived pass read and write one set of caches.
`obsidian/08-caching/Caching Linear Attention as a Running Sum.md` states the
mathematics.
'''
from __future__ import annotations

import advanced_axis_dynamics.data_structure.AxisConcatenation as AxisConcatenation
import advanced_axis_dynamics.data_structure.Operators as aops
import algebra.einops_simplification as einops_simplification
import algebra.operator_expansion as operator_expansion
import caching.registries.standard_expansions as cache_expansions
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.StrideCategory as sc
import data_structure.Term as fd
import para.data_structure.Para as Para

from notebooks.caching.linear_attention.causal_linear_attention import (
    EPSILON, MASK_NAME, R, heads, hidden_channels, kept_token, key_channels,
    mapped_projection, new_slots, new_tokens, old_tokens, output_projection,
    value_channels, value_projection)
from notebooks.classic.shared_mechanisms import contract, read_back_from_every_position
from notebooks.sota.DeepSeekV41Flash.construction_idioms import (
    hold, l1_norm_over, over, route)

KEY_CACHE = 'c_{\\phi}'
VALUE_CACHE = 'c_{W^{V}}'
KEY_VALUE_SUM = 'S'
KEY_SUM = 'z'

HIDDEN_OF_THE_PASS = cat.Array(R, (new_tokens, hidden_channels))
QUERIES = (new_tokens, heads, key_channels)
NEW_KEYS = (new_tokens, heads, key_channels)
NEW_VALUES = (new_tokens, heads, value_channels)
EARLIER_KEYS = (old_tokens, heads, key_channels)
EARLIER_VALUES = (old_tokens, heads, value_channels)
KEY_VALUE_SUM_SHAPE = (heads, key_channels, value_channels)
KEY_SUM_SHAPE = (heads, key_channels)
NUMERATOR = (new_tokens, heads, value_channels)
NORMALISER = (heads, new_tokens)
SPLIT_SLOTS = AxisConcatenation.ConcatenatedAxis(parts=(old_tokens, new_slots))


def array(shape: tuple[cat.Axis, ...]) -> cat.Array:
    return cat.Array(R, shape)


def grab_of_the_cache(name: str, shape: tuple[cat.Axis, ...]) -> Para.CacheGrab:
    return Para.CacheGrab(tape=cache_expansions.slot_of_cache(name), size=array(shape))


def drop_onto_the_cache(name: str, shape: tuple[cat.Axis, ...]) -> Para.CacheDrop:
    return Para.CacheDrop(tape=cache_expansions.slot_of_cache(name), size=array(shape))


def projections_of_the_pass() -> cat.BroadcastedCategory:
    '''The hidden vectors of the new tokens to the mapped queries, the mapped keys and
    the values.'''
    return (route((0, 0, 0), (HIDDEN_OF_THE_PASS,))
            @ (mapped_projection(new_tokens, 'W^{Q}')
               * mapped_projection(new_tokens, 'W^{K}')
               * value_projection(new_tokens)))


def read_back_among_the_new_tokens(carried: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''Slot `i_w` of new token `i_new` reads new token `i_new - i_w`.'''
    return read_back_from_every_position(new_tokens, new_slots, carried, MASK_NAME)


def read_every_earlier_token(carried: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array over the earlier tokens read whole at every new token.'''
    every_earlier_token = sc.StrideMorphism(
        _dom=(new_tokens, old_tokens),
        _cod_stride_shift=((old_tokens, (nm.Integer(0), nm.Integer(1)), nm.Integer(0)),),
        name=fd.DynamicName('old'))
    return ops.View.template(
        reindexing=(every_earlier_token, cat.ProdObject(carried).identity()), name='old')


def keys_and_values_over_the_split_slots() -> cat.BroadcastedCategory:
    '''The earlier and the new mapped keys, then the earlier and the new values, to the
    keys and the values over the new tokens and the slots, the earlier tokens followed
    by the slots among the new tokens.

    The four reads are composed with the two concatenations in one composition, so the
    slot axis returned by each causal read is aligned with the part shared by the two
    concatenations.'''
    key_carried = (heads, key_channels)
    value_carried = (heads, value_channels)
    return ((read_every_earlier_token(key_carried)
             * read_back_among_the_new_tokens(key_carried)
             * read_every_earlier_token(value_carried)
             * read_back_among_the_new_tokens(value_carried))
            @ (concatenated_along_the_split_slots(key_carried)
               * concatenated_along_the_split_slots(value_carried)))


def concatenated_along_the_split_slots(carried: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return aops.ConcatenateAxes.template(
        ((new_tokens, old_tokens, *carried), (new_tokens, new_slots, *carried)),
        base=R, concatenated=SPLIT_SLOTS)


def pass_with_the_slots_split() -> cat.BroadcastedCategory:
    '''The derived pass with the slots of every new token read as every earlier token
    followed by the slots among the new tokens.'''
    split_keys = (new_tokens, SPLIT_SLOTS, heads, key_channels)
    split_values = (new_tokens, SPLIT_SLOTS, heads, value_channels)
    scores = (heads, new_tokens, SPLIT_SLOTS)
    core = (((contract((QUERIES, split_keys), scores)
              @ l1_norm_over(scores, 2, epsilon=EPSILON))
             * hold(array(split_values)))
            @ contract((scores, split_values), NUMERATOR))
    return ((projections_of_the_pass()
             * grab_of_the_cache(KEY_CACHE, EARLIER_KEYS)
             * grab_of_the_cache(VALUE_CACHE, EARLIER_VALUES))
            @ route((0, 3, 1, 4, 2, 1, 2),
                    (array(QUERIES), array(NEW_KEYS), array(NEW_VALUES),
                     array(EARLIER_KEYS), array(EARLIER_VALUES)))
            @ (hold(array(QUERIES))
               * keys_and_values_over_the_split_slots()
               * drop_onto_the_cache(KEY_CACHE, NEW_KEYS)
               * drop_onto_the_cache(VALUE_CACHE, NEW_VALUES))
            @ core
            @ output_projection(new_tokens))


def new_part_of_the_attention() -> cat.BroadcastedCategory:
    '''The mapped queries, keys and values of the new tokens to the numerator and the
    normaliser over the slots among the new tokens.'''
    masked_keys = (new_tokens, new_slots, heads, key_channels)
    masked_values = (new_tokens, new_slots, heads, value_channels)
    scores = (heads, new_tokens, new_slots)
    return ((hold(array(QUERIES))
             * read_back_among_the_new_tokens((heads, key_channels))
             * read_back_among_the_new_tokens((heads, value_channels)))
            @ (contract((QUERIES, masked_keys), scores) * hold(array(masked_values)))
            @ route((0, 1, 0), (array(scores), array(masked_values)))
            @ (contract((scores, masked_values), NUMERATOR)
               * contract((scores,), NORMALISER)))


def sums_over_the_tokens(keys: tuple[cat.Axis, ...], values: tuple[cat.Axis, ...]
                         ) -> cat.BroadcastedCategory:
    '''Mapped keys and values over some tokens to the sum of their outer products,
    `S`, and the sum of the keys, `z`, over those tokens.'''
    return (route((0, 1, 0), (array(keys), array(values)))
            @ (contract((keys, values), KEY_VALUE_SUM_SHAPE)
               * contract((keys,), KEY_SUM_SHAPE)))


def earlier_part_from_the_sums(key_value_sum: tuple[cat.Axis, ...],
                               key_sum: tuple[cat.Axis, ...]) -> cat.BroadcastedCategory:
    '''The mapped queries, `S` and `z` to the numerator `phi(q) . S` and the normaliser
    `phi(q) . z` of the earlier tokens.'''
    return (route((0, 1, 0, 2), (array(QUERIES), array(key_value_sum), array(key_sum)))
            @ (contract((QUERIES, key_value_sum), NUMERATOR)
               * contract((QUERIES, key_sum), NORMALISER)))


def added_parts() -> cat.BroadcastedCategory:
    '''The numerator and the normaliser of the new tokens, then those of the earlier
    tokens, to the whole numerator and the whole normaliser.'''
    return (route((2, 0, 3, 1), (array(NUMERATOR), array(NORMALISER),
                                 array(NUMERATOR), array(NORMALISER)))
            @ (over(NUMERATOR, ops.AdditionOp.template())
               * over(NORMALISER, ops.AdditionOp.template())))


def divided_by_the_normaliser() -> cat.BroadcastedCategory:
    '''The numerator times the reciprocal of the normaliser plus `epsilon`.'''
    reciprocal = einops_simplification.einsum(
        (NORMALISER,), NORMALISER, R,
        operator=operator_expansion.inverse_of_sum(EPSILON))
    return ((hold(array(NUMERATOR)) * reciprocal)
            @ contract((NUMERATOR, NORMALISER), NUMERATOR))


def pass_with_the_earlier_tokens_summed_first() -> cat.BroadcastedCategory:
    '''The pass whose earlier part contracts the cached keys and values over the
    earlier tokens before it meets the queries.'''
    return ((projections_of_the_pass()
             * grab_of_the_cache(KEY_CACHE, EARLIER_KEYS)
             * grab_of_the_cache(VALUE_CACHE, EARLIER_VALUES))
            @ route((0, 1, 2, 0, 3, 4, 1, 2),
                    (array(QUERIES), array(NEW_KEYS), array(NEW_VALUES),
                     array(EARLIER_KEYS), array(EARLIER_VALUES)))
            @ (new_part_of_the_attention()
               * hold(array(QUERIES))
               * sums_over_the_tokens(EARLIER_KEYS, EARLIER_VALUES)
               * drop_onto_the_cache(KEY_CACHE, NEW_KEYS)
               * drop_onto_the_cache(VALUE_CACHE, NEW_VALUES))
            @ (hold(array(NUMERATOR)) * hold(array(NORMALISER))
               * earlier_part_from_the_sums(KEY_VALUE_SUM_SHAPE, KEY_SUM_SHAPE))
            @ added_parts()
            @ divided_by_the_normaliser()
            @ output_projection(new_tokens))


RUNNING_KEY_VALUE_SUM = (kept_token, *KEY_VALUE_SUM_SHAPE)
RUNNING_KEY_SUM = (kept_token, *KEY_SUM_SHAPE)


def added_at_the_kept_token(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array of `shape`, whose first axis is the kept token, plus an array of the
    rest of `shape`, read at the kept token.'''
    lifted = over(shape, ops.AdditionOp.template())
    return lifted.reconstruct(
        input_weaves=(lifted.input_weaves[0],
                      cat.Weave(R, (cat.WeaveMode.TILED,) * (len(shape) - 1))),
        reindexings=(lifted.reindexings[0],
                     cat.Rearrangement(mapping=tuple(range(1, len(shape))), _dom=shape)))


def running_sums_updated() -> cat.BroadcastedCategory:
    '''The mapped keys and the values of the new tokens and the running sums loaded
    at the last earlier token, to the running sums at the last new token.'''
    return ((sums_over_the_tokens(NEW_KEYS, NEW_VALUES)
             * hold(array(RUNNING_KEY_VALUE_SUM)) * hold(array(RUNNING_KEY_SUM)))
            @ route((2, 0, 3, 1), (array(KEY_VALUE_SUM_SHAPE), array(KEY_SUM_SHAPE),
                                   array(RUNNING_KEY_VALUE_SUM), array(RUNNING_KEY_SUM)))
            @ (added_at_the_kept_token(RUNNING_KEY_VALUE_SUM)
               * added_at_the_kept_token(RUNNING_KEY_SUM)))


def pass_carrying_running_sums() -> cat.BroadcastedCategory:
    '''The pass that loads `S` and `z` at the last earlier token, computes the new
    tokens from them and from the causal part among the new tokens, and appends `S`
    and `z` at the last new token.'''
    return ((projections_of_the_pass()
             * grab_of_the_cache(KEY_VALUE_SUM, RUNNING_KEY_VALUE_SUM)
             * grab_of_the_cache(KEY_SUM, RUNNING_KEY_SUM))
            @ route((0, 1, 2, 0, 3, 4, 1, 2, 3, 4),
                    (array(QUERIES), array(NEW_KEYS), array(NEW_VALUES),
                     array(RUNNING_KEY_VALUE_SUM), array(RUNNING_KEY_SUM)))
            @ (new_part_of_the_attention()
               * earlier_part_from_the_sums(RUNNING_KEY_VALUE_SUM, RUNNING_KEY_SUM)
               * running_sums_updated())
            @ (added_parts()
               * drop_onto_the_cache(KEY_VALUE_SUM, RUNNING_KEY_VALUE_SUM)
               * drop_onto_the_cache(KEY_SUM, RUNNING_KEY_SUM))
            @ divided_by_the_normaliser()
            @ output_projection(new_tokens))

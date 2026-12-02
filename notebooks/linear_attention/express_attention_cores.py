# Claude Opus 5.5 (1M context), effort 40.
'''The attention cores `SurveyingLinearAttention.ipynb` sets beside the recurrences of
`linear_attention`: causal softmax attention, and attention over a set of tokens with
no mask, written with the softmax and without it.

Every core reads the queries, the keys and the values of one layer and returns the
output of every head at every token, over the axes of a `RecurrenceAxes`. The causal
core reads the keys and the values back from every position, so slot `i_w` of token
`i_x` reads token `i_x - i_w`, and a slot before the first token reads the universal
unit, which a softmax reads as a weight of zero.

The cores with no mask read the keys and the values over a second axis of tokens, so
that every query meets every key. `scores_first` contracts the queries with the keys
and then the scores with the values, which is the order the formula of attention is
written in. With the softmax between the two contractions no other order exists. With
no softmax `advanced_axis_dynamics.algebra.absorb_linear_maps` can contract the keys
with the values first, which is the linear attention of Katharopoulos et al. (2020).
'''
from __future__ import annotations

import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Operators as ops

from linear_attention.algebra.compose_named_wires import WiredComposition
from linear_attention.algebra.express_parallel_form import (
    read_back_from_every_position, slot_axis_of)
from linear_attention.algebra.recurrence_variants import R, RecurrenceAxes, array

SOFTMAX_COLOUR = '#FCE0E1'
UNMASKED_COLOUR = '#E8DFF0'


def contract(inputs: tuple[tuple[cat.Axis, ...], ...], output: tuple[cat.Axis, ...]
             ) -> cat.Broadcasted:
    return einops_simplification.einsum(inputs, output, R)


def softmax_over_last(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''The softmax of an array of `shape` over its last axis.'''
    weave = cat.Weave(R, (*(cat.WeaveMode.TILED,) * (len(shape) - 1), shape[-1]))
    return cat.Broadcasted(
        operator=ops.SoftMax(), input_weaves=(weave,), output_weaves=(weave,),
        reindexings=(cat.ProdObject(shape[:-1]).identity(),))


def causal_softmax_attention(axes: RecurrenceAxes, slots: cat.Axis) -> cat.Block:
    '''`o[i_x] = sum_w softmax_w(q[i_x] . k[i_x - i_w]) v[i_x - i_w]`, with
    `|slots| = |tokens|`.'''
    keys_back = read_back_from_every_position(axes.tokens, slots, axes.key_shape())
    masked_slots = slot_axis_of(keys_back)
    queries = axes.per_token(axes.key_shape())
    masked_keys = (axes.tokens, masked_slots, *axes.key_shape())
    masked_values = (axes.tokens, masked_slots, *axes.value_shape())
    scores = (axes.heads, axes.tokens, masked_slots)
    wired = (WiredComposition.starting_from(
                 (('q', array(queries)), ('k', array(axes.per_token(axes.key_shape()))),
                  ('v', array(axes.per_token(axes.value_shape())))))
             .then(keys_back, reads=('k',), writes=('k back',))
             .then(read_back_from_every_position(
                       axes.tokens, slots, axes.value_shape()),
                   reads=('v',), writes=('v back',))
             .then(contract((queries, masked_keys), scores), reads=('q', 'k back'),
                   writes=('scores',))
             .then(softmax_over_last(scores), reads=('scores',), writes=('weights',))
             .then(contract((scores, masked_values),
                            axes.per_token(axes.value_shape())),
                   reads=('weights', 'v back'), writes=('o',)))
    return cat.Block.template(
        wired.ending_with(('o',)), title='\\text{Causal Softmax Attention}',
        fill_color=SOFTMAX_COLOUR,
        formula=('o[i_{x}] = \\sum_{i_{w} \\in w} '
                 '\\mathrm{softmax}_{w}\\Big(\\sum_{i_{k} \\in k} q[i_{x}, i_{k}]\\, '
                 'k[i_{x} - i_{w}, i_{k}]\\Big)\\, v[i_{x} - i_{w}]'))


def unmasked_shapes(axes: RecurrenceAxes, key_tokens: cat.Axis
                    ) -> tuple[tuple[cat.Axis, ...], ...]:
    '''The shapes of the queries, the keys, the values and the scores of attention with
    no mask, the keys and the values over `key_tokens`.'''
    return (axes.per_token(axes.key_shape()), (key_tokens, *axes.key_shape()),
            (key_tokens, *axes.value_shape()), (axes.heads, axes.tokens, key_tokens))


def unmasked_attention_scores_first(axes: RecurrenceAxes, key_tokens: cat.Axis
                                    ) -> cat.Morphism:
    '''`o = (q k^T) v` over every pair of a query and a key, with no softmax.'''
    queries, keys, values, scores = unmasked_shapes(axes, key_tokens)
    return ((contract((queries, keys), scores)
             * cat.ProdObject((array(values),)).identity())
            @ contract((scores, values), axes.per_token(axes.value_shape())))


def unmasked_softmax_attention(axes: RecurrenceAxes, key_tokens: cat.Axis
                               ) -> cat.Morphism:
    '''`o = softmax(q k^T) v` over every pair of a query and a key.'''
    queries, keys, values, scores = unmasked_shapes(axes, key_tokens)
    return (((contract((queries, keys), scores) @ softmax_over_last(scores))
             * cat.ProdObject((array(values),)).identity())
            @ contract((scores, values), axes.per_token(axes.value_shape())))

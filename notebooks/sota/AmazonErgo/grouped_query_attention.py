# Claude Fable 5.2, effort low.
'''The grouped-query attention of Amazon Ergo, which every layer runs over a read of
the earlier tokens.

The attention is `ErgoAttention` of the reference. It projects the hidden state of
every token onto 64 query heads, 8 key heads and 8 value heads with one weight,
`qkv_proj`, and cuts the result with `torch.split`. A linear map followed by a cut of
its results is one linear map per part, per `obsidian/06-practice/Representing
Models.md`, so the expression holds `W^{Q}`, `W^{K}` and `W^{V}`.

Every query head and every key head is divided by its root mean square and multiplied
by a learned gain, `q_norm` and `k_norm`, each one RMS normalisation over the 128
channels of a head with one gain per channel that every head shares. A sliding window
layer then turns the normalised heads with the rotary embedding, and a layer that
reads the whole context turns nothing. The values are neither normalised nor turned.
The reference multiplies the queries and the keys of a full attention layer by the
square root of `global_attention_scale` where the configuration sets it. The released
configuration sets it to `null`, so the expression holds no such factor.

A query reads the earlier tokens through one of two views. A full attention layer reads
every token at or before the query, through the view named Back, and a sliding window
layer reads the 512 tokens ending at the query, through the view named Window. Slot
`i_w` of query `i_x` reads token `i_x - i_w`, so slot 0 is the query's own token, and a
slot counting back past the first token reads the universal unit, which
`mark_sparse_domains.mark_sparse_domain` marks as the axis `w|x`. The reference states
the window as the mask of `create_sliding_window_causal_mask`, which keeps key `k` for
query `q` where `q - 512 < k <= q`, 512 keys with the query's own. Both views read the
keys of the 8 key heads and the values of the 8 value heads, and every query head of a
group reads the key-value head of its group.

The core is the same in both modes: the score of every query head against the key of
its group at every slot, the scale `1 / \\sqrt{|a|}`, the softmax over the slots and
the sum of the values under it. It is one box computed once per query, confirmed by
`discovering_broadcasts.discover_broadcast_over_axes`, built once over the distances
and once over the window slots.

    queries(), turned_queries()     STATE[x, m] -> QUERIES[x, h, g, a]
    keys(), turned_keys()           STATE[x, m] -> R[x, h, a]
    values()                        STATE[x, m] -> R[x, h, a]
    READ_BACK, READ_WINDOW          the two views, over the keys and the values
    CORE, WINDOW_CORE               the core over each of the two slot axes
    output_projection()             R[x, h, g, a] -> STATE[x, m]
'''
from __future__ import annotations

import advanced_axis_dynamics.algebra.mark_sparse_domains as mark_sparse_domains
import algebra.discovering_broadcasts as discovering_broadcasts
import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.StrideCategory as sc
import data_structure.Term as fd

from notebooks.sota.DeepSeekV41Flash.construction_idioms import hold, over
from notebooks.sota.AmazonErgo.declared_axes import (
    QUERIES, R, a, g, h, m, r, w, x)
from notebooks.sota.AmazonErgo.reference_links import (
    SLIDING_WINDOW_MASK_REFERENCES, modeling_lines)
from notebooks.sota.AmazonErgo.released_constants import NORM_EPSILON
from notebooks.sota.AmazonErgo.rotary_embedding import (
    ROTATE_CHANNELS, rotate_every_head)
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

QUERY_COLOUR = '#E8DFF0'
KEY_COLOUR = '#DDE8D6'
VALUE_COLOUR = '#F5E6D3'
CORE_COLOUR = '#C5BEDF'
CORE_BOX = 'Core'
WINDOW_CORE_BOX = 'CoreW'
BACK_VIEW_NAME = '\\mathrm{Back}'
WINDOW_VIEW_NAME = '\\mathrm{Window}'
SCORE_SCALE_NAME = 'x / \\sqrt{\\lvert a \\rvert}'

PROJECTION_REFERENCES = (modeling_lines(212, 216), modeling_lines(232, 236))
HEAD_NORM_REFERENCES = (modeling_lines(218, 219), modeling_lines(237, 238))
NORMALISED_HEAD_REFERENCES = (*PROJECTION_REFERENCES, *HEAD_NORM_REFERENCES)
TURN_REFERENCES = (modeling_lines(241, 243),)
VALUE_REFERENCES = (*PROJECTION_REFERENCES, modeling_lines(239))
CORE_REFERENCES = (modeling_lines(157, 166), modeling_lines(169, 191),
                   modeling_lines(205))
OUTPUT_REFERENCES = (modeling_lines(217), modeling_lines(270, 271))


def normalise_every_head[A: cat.Axis](heads: tuple[A, ...]) -> cat.BroadcastedCategory:
    '''The RMS normalisation over the channels of a head, computed once per token and
    per head, with one gain per channel.'''
    return over((x, *heads), ops.Normalize.template((a,), epsilon=NORM_EPSILON))


def normalised_queries() -> cat.BroadcastedCategory:
    return ((x >> ops.Linear.template((m,), (h, g, a), 'W^{Q}'))
            @ normalise_every_head((h, g)))


def normalised_keys() -> cat.BroadcastedCategory:
    return ((x >> ops.Linear.template((m,), (h, a), 'W^{K}'))
            @ normalise_every_head((h,)))


def queries() -> cat.Block:
    '''`STATE[x, m] -> QUERIES[x, h, g, a]`: every query head of a full attention
    layer, projected and normalised.'''
    return cat.Block.template(
        normalised_queries(), title=text.QUERY_TITLE, fill_color=QUERY_COLOUR,
        description=text.QUERY_DESCRIPTION, references=NORMALISED_HEAD_REFERENCES)


def turned_queries() -> cat.Block:
    '''`STATE[x, m] -> QUERIES[x, h, g, a]`: every query head of a sliding window
    layer, projected, normalised and turned at the position of its token.'''
    return cat.Block.template(
        normalised_queries() @ rotate_every_head(ROTATE_CHANNELS, (h, g)),
        title=text.QUERY_TITLE, fill_color=QUERY_COLOUR,
        description=text.TURNED_QUERY_DESCRIPTION,
        references=(*NORMALISED_HEAD_REFERENCES, *TURN_REFERENCES))


def keys() -> cat.Block:
    '''`STATE[x, m] -> R[x, h, a]`: every key head of a full attention layer.'''
    return cat.Block.template(
        normalised_keys(), title=text.KEY_TITLE, fill_color=KEY_COLOUR,
        description=text.KEY_DESCRIPTION, references=NORMALISED_HEAD_REFERENCES)


def turned_keys() -> cat.Block:
    '''`STATE[x, m] -> R[x, h, a]`: every key head of a sliding window layer.'''
    return cat.Block.template(
        normalised_keys() @ rotate_every_head(ROTATE_CHANNELS, (h,)),
        title=text.KEY_TITLE, fill_color=KEY_COLOUR,
        description=text.TURNED_KEY_DESCRIPTION,
        references=(*NORMALISED_HEAD_REFERENCES, *TURN_REFERENCES))


def values() -> cat.Block:
    '''`STATE[x, m] -> R[x, h, a]`: the value of every key-value head.'''
    return cat.Block.template(
        x >> ops.Linear.template((m,), (h, a), 'W^{V}'),
        title=text.VALUE_TITLE, fill_color=VALUE_COLOUR,
        description=text.VALUE_DESCRIPTION, references=VALUE_REFERENCES)


def read_back_view(slots: cat.Axis, name: str) -> sc.StrideMorphism:
    '''The read of token `i_x - i_s` at slot `i_s` of each query `i_x`.'''
    return sc.StrideMorphism(
        _dom=(x, slots),
        _cod_stride_shift=((x, (nm.Integer(1), nm.Integer(-1)), nm.Integer(0)),),
        name=fd.DynamicName(name))


READ_BACK = mark_sparse_domains.mark_sparse_domain(read_back_view(r, BACK_VIEW_NAME))
'''The read of every token at or before each query, with the distance axis marked `r|x`,
live where `i_x - i_r >= 0`.'''

READ_WINDOW = mark_sparse_domains.mark_sparse_domain(
    read_back_view(w, WINDOW_VIEW_NAME))
'''The read of the `|w|` tokens ending at each query, with the slot axis marked `w|x`,
live where `i_x - i_w >= 0`.'''

distances = READ_BACK._dom[1]
window_slots = READ_WINDOW._dom[1]


def read_through[A: cat.Axis](read: sc.StrideMorphism, name: str,
                              rest: tuple[A, ...]) -> cat.Broadcasted:
    '''An array over the tokens read through `read`, times the identity on `rest`.'''
    return ops.View.template(
        reindexing=(read, cat.ProdObject(rest).identity()), name=name)


def scale_scores() -> cat.Broadcasted:
    return ops.Arithmetic.template(
        nm.x / nm.SquareRoot(a.local_size()), name=SCORE_SCALE_NAME)


def attend_over_every_query(slots: cat.Axis, description: str) -> cat.Block:
    '''The softmax of every query head over `slots`, written out over every query: the
    score of the query against the key of its group at every slot, the scale
    `1 / \\sqrt{|a|}`, the softmax over the slots and the sum of the values under it.'''
    selected_keys = (x, slots, h, a)
    selected_values = (x, slots, h, a)
    scores = (x, h, g, slots)
    return cat.Block.template(
        (hold(QUERIES) * hold(cat.Array(R, selected_keys))
         * hold(cat.Array(R, selected_values)))
        @ (einops_simplification.einsum(((x, h, g, a), selected_keys), scores, R)
           * hold(cat.Array(R, selected_values)))
        @ (over(scores, scale_scores()) * hold(cat.Array(R, selected_values)))
        @ (over((x, h, g), ops.SoftMax.template())
           * hold(cat.Array(R, selected_values)))
        @ einops_simplification.einsum((scores, selected_values), (x, h, g, a), R),
        title=text.CORE_TITLE, fill_color=CORE_COLOUR,
        description=description, references=CORE_REFERENCES)


CORE = discovering_broadcasts.discover_broadcast_over_axes(
    attend_over_every_query(distances, text.CORE_DESCRIPTION), (x,), CORE_BOX)
WINDOW_CORE = discovering_broadcasts.discover_broadcast_over_axes(
    attend_over_every_query(window_slots, text.WINDOW_CORE_DESCRIPTION), (x,),
    WINDOW_CORE_BOX)


def output_projection() -> cat.BroadcastedCategory:
    '''`R[x, h, g, a] -> STATE[x, m]`: the outputs of the 64 query heads mapped back
    onto the hidden size.'''
    return x >> ops.Linear.template((h, g, a), (m,), 'W^{O}')


READ_REFERENCES = (modeling_lines(183, 184), modeling_lines(589, 600),
                   *SLIDING_WINDOW_MASK_REFERENCES)
'''The mask added to the scores in the eager attention, the two masks built by the
model, and the lines of `transformers` that decide what the window reads.'''

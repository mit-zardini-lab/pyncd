# Claude Opus 5.5 (1M context), effort 40.
'''Causal linear attention of Katharopoulos et al. (2020), as a morphism in Br.

The reference is `CausalLinearAttention` of the released code, `fast-transformers`,
which maps the queries and the keys through the feature map `elu(x) + 1` and returns,
for every token `i`, the values of the tokens `j <= i` weighted by
`phi(q_i) . phi(k_j)` and divided by the sum of those weights plus `eps = 1e-6`. The
weights are positive, so the division is an L1 norm over the tokens read, and the
model is the causal softmax attention of
`obsidian/08-caching/Deriving Caches by Dragging the New Tokens.md` with the
softmax replaced by an `ops.L1Norm` and the feature map applied to the queries and the
keys. The causal mask is the read `shared_mechanisms.read_back_from_every_position`,
whose slot `i_w` of token `i_x` reads token `i_x - i_w`.

`elu(x) + 1` is `x + 1` for a positive `x` and `e^x` otherwise, which the numerics of
the package spell `ReLU(x) + e^{x - ReLU(x)}`, since `x - ReLU(x)` is the smaller of
`x` and zero. The operator carries the paper's name for the map, `phi`.

The axes of a pass of generation are declared here as well. They are the tokens of the
earlier passes `x_old`, the tokens of the pass `x_new`, the slots of a causal read among
the new tokens, and the kept axis of one earlier token. `fold_the_earlier_tokens` holds
the running sums on the kept axis.

`obsidian/08-caching/Caching Linear Attention as a Running Sum.md` states the
mathematics.
'''
from __future__ import annotations

import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd

from notebooks.classic.shared_mechanisms import contract, read_back_from_every_position
from notebooks.sota.DeepSeekV41Flash.construction_idioms import (
    hold, l1_norm_over, over, route)

R = cat.Reals()
tokens = cat.RawAxis.named('x')
hidden_channels = cat.RawAxis.named('m')
heads = cat.RawAxis.named('h')
key_channels = cat.RawAxis.named('k')
value_channels = cat.RawAxis.named('d')
slots = fd.DynamicName('w').capture(cat.RawAxis(_size=tokens.local_size()))
HIDDEN = cat.Array(R, (tokens, hidden_channels))
EPSILON = nm.FreeNumeric.named('\\varepsilon')
FEATURE_MAP_FORMULA = (nm.RectifiedLinear(nm.x)
                       + nm.E ** (nm.x - nm.RectifiedLinear(nm.x)))
MASK_NAME = 'mask'

old_tokens = cat.RawAxis.named(fd.DynamicName('x', fd.DynamicName('old')))
new_tokens = cat.RawAxis.named(fd.DynamicName('x', fd.DynamicName('new')))
new_slots = fd.DynamicName('w').capture(cat.RawAxis(_size=new_tokens.local_size()))
kept_token = fd.DynamicName('x', fd.DynamicName('kept')).capture(
    cat.RawAxis(_size=nm.Integer(1)))


def feature_map[A: cat.Axis](shape: tuple[A, ...]) -> cat.BroadcastedCategory:
    '''`phi(x) = elu(x) + 1` at every entry of an array of `shape`.'''
    return over(shape, ops.Arithmetic.template(FEATURE_MAP_FORMULA, name='\\phi'))


def mapped_projection[A: cat.Axis](positions: A, name: str) -> cat.BroadcastedCategory:
    '''The projection of the hidden vector of every position to `h` heads of `k`
    channels, followed by the feature map.'''
    return ((positions >> ops.Linear.template((hidden_channels,), (heads, key_channels),
                                              name))
            @ feature_map((positions, heads, key_channels)))


def value_projection[A: cat.Axis](positions: A) -> cat.BroadcastedCategory:
    return positions >> ops.Linear.template(
        (hidden_channels,), (heads, value_channels), 'W^{V}')


def output_projection[A: cat.Axis](positions: A) -> cat.BroadcastedCategory:
    return positions >> ops.Linear.template(
        (heads, value_channels), (hidden_channels,), 'W^{O}')


def causal_linear_attention() -> cat.BroadcastedCategory:
    '''`out_i = sum_{j <= i} (phi(q_i) . phi(k_j)) v_j / (sum_{j <= i} phi(q_i) .
    phi(k_j) + eps)`, followed by the output projection, over the tokens `x`.'''
    queries = (tokens, heads, key_channels)
    masked_keys = (tokens, slots, heads, key_channels)
    masked_values = (tokens, slots, heads, value_channels)
    scores = (heads, tokens, slots)
    core = (((contract((queries, masked_keys), scores)
              @ l1_norm_over(scores, 2, epsilon=EPSILON))
             * hold(cat.Array(R, masked_values)))
            @ contract((scores, masked_values), (tokens, heads, value_channels)))
    return (route((0, 0, 0), (HIDDEN,))
            @ (mapped_projection(tokens, 'W^{Q}')
               * (mapped_projection(tokens, 'W^{K}')
                  @ read_back_from_every_position(
                      tokens, slots, (heads, key_channels), MASK_NAME))
               * (value_projection(tokens)
                  @ read_back_from_every_position(
                      tokens, slots, (heads, value_channels), MASK_NAME)))
            @ core
            @ output_projection(tokens))

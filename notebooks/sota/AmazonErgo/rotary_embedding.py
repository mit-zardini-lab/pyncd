# Claude Fable 5.2, effort low.
'''The rotary embedding of Amazon Ergo, one box that the sliding window layers run.

The reference turns all 128 channels of every query head and every key head of a
sliding window layer, after the RMS normalisation of the head. The layers that read the
whole context turn nothing: `ErgoConfig.convert_rope_params_to_dict` gives
`full_attention` no rotary parameters, and `ErgoModel.forward` hands those layers no
table. `ErgoRotaryEmbedding` holds 64 frequencies at the base `rope_theta` and repeats
each over two adjacent channels with `torch.repeat_interleave`.

`rotate_half` of this model pairs channel `2 i_t` with channel `2 i_t + 1`, the first
as the real part of a complex number and the second as its imaginary part, which is the
order `dst.PairsAsComplex` reads. The box therefore reads the channels of one token as
64 complex numbers, multiplies each by the entry of the table for its token and its
pair, and `dst.Decomplex` writes the pairs back in place:

    y[2 i_t] + i y[2 i_t + 1] = F[i_x, i_t] (v[2 i_t] + i v[2 i_t + 1])

    ROTATE_CHANNELS     R[x, a] -> R[x, a]   at the base beta

The box is written over one vector per token, which is the smallest array that holds
the position axis, and `rotate_every_head` computes it once per head.
'''
from __future__ import annotations

import algebra.einops_simplification as einops_simplification
import algebra.write_index_notation as write_index_notation
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import deepseek.data_structure as dst
import deepseek.registries.standard_expansions as rotary_expansions
from websocket_transfer.auxiliary_information import OperatorRole

from notebooks.display.explain_operators import OperatorExplanation
from notebooks.sota.DeepSeekV41Flash.construction_idioms import boxed, over
from notebooks.sota.AmazonErgo.declared_axes import R, a, t, x
from notebooks.sota.AmazonErgo.reference_links import (
    checkpoint_config_lines, configuration_lines, modeling_lines)
from notebooks.sota.AmazonErgo.released_constants import ROTARY_BASE
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

ROTATION_BOX = 'Rot'
ROTATION_COLOUR = '#E6EEF5'
COMPLEX = dst.Complex(R)
PAIR_SHAPE = (x, t)

TABLE_REFERENCES = (modeling_lines(60, 118), modeling_lines(603, 606),
                    configuration_lines(113, 118), checkpoint_config_lines(34))
ROTATION_REFERENCES = (modeling_lines(121, 126), modeling_lines(129, 154),
                       modeling_lines(241, 243), *TABLE_REFERENCES)


def table_of_turns(
    base: nm.FreeNumeric,
) -> cat.Broadcasted[dst.Complex, cat.Axis, dst.Rotary]:
    '''The factor every pair of channels of every token is multiplied by.'''
    return dst.Rotary.template(x, t, base=base)


def rotate_pairs(base: nm.FreeNumeric) -> cat.BroadcastedCategory:
    '''The channels of every token read as pairs, each pair multiplied by the factor
    of its token, and the pairs written back as channels.'''
    return ((over((x,), dst.PairsAsComplex.template(base=R, channels=a, pairs=t))
             * table_of_turns(base))
            @ einops_simplification.einsum(
                (PAIR_SHAPE, PAIR_SHAPE), PAIR_SHAPE, COMPLEX)
            @ over((x,), dst.Decomplex.template(base=R, pairs=t, channels=a)))


def rotation_formula() -> str:
    '''The turn of pair `i_t` of token `i_x` against the table `F`.'''
    token, pair = write_index_notation.axis_letters((x, t))
    position = write_index_notation.index_of(token)
    index = write_index_notation.index_of(pair)
    factor = write_index_notation.read_at(rotary_expansions.TABLE_SYMBOL, (token, pair))
    real = rf'{position}, 2 {index}'
    imaginary = rf'{position}, 2 {index} + 1'
    return (rf'y[{real}] + \mathrm{{i}}\, y[{imaginary}] '
            rf'= {factor}\, \big(v[{real}] + \mathrm{{i}}\, v[{imaginary}]\big)')


ROTATE_CHANNELS = boxed(cat.Block.template(
    rotate_pairs(ROTARY_BASE), title=text.ROTARY_TITLE, fill_color=ROTATION_COLOUR,
    formula=rotation_formula(), description=text.ROTATION_DESCRIPTION,
    references=ROTATION_REFERENCES), ROTATION_BOX)


def rotate_every_head[A: cat.Axis](box: cat.Broadcasted,
                                   heads: tuple[A, ...]) -> cat.Broadcasted:
    '''`box`, over `[x, a]`, computed once per index of `heads`, on arrays
    `[x, *heads, a]`. `over` prefixes the axes it broadcasts over, which would put
    them ahead of the positions.'''
    tiled = (cat.WeaveMode.TILED,) * len(heads)

    def with_tiled_slots(weave: cat.Weave) -> cat.Weave:
        positions, *channels = weave._shape
        return cat.Weave(weave.datatype, (positions, *tiled, *channels))

    return cat.Broadcasted(
        operator=box.operator,
        input_weaves=tuple(map(with_tiled_slots, box.input_weaves)),
        output_weaves=tuple(map(with_tiled_slots, box.output_weaves)),
        reindexings=tuple(cat.ProdObject(tuple(heads)).identity()
                          for _ in box.input_weaves))


TABLE_ROLES: dict[str, OperatorRole] = {
    dst.table_name(dst.Rotary, None).to_bodies(): OperatorRole(
        role=text.ROTARY_TABLE_ROLE, references=TABLE_REFERENCES),
}

OPERATOR_EXPLANATIONS: dict[type[cat.Operator], OperatorExplanation] = {
    dst.PairsAsComplex: OperatorExplanation(
        title=r'\text{Pairs as Complex Numbers}',
        formula=r'w[i_{t}] = v[2 i_{t}] + \mathrm{i}\, v[2 i_{t} + 1]',
        description=text.PAIRS_AS_COMPLEX_DESCRIPTION,
        references=(modeling_lines(121, 126), modeling_lines(152, 153))),
    dst.Decomplex: OperatorExplanation(
        title=r'\text{Complex Numbers as Pairs}',
        formula=(r'y[2 i_{t}] = \mathrm{Re}\, w[i_{t}], \qquad '
                 r'y[2 i_{t} + 1] = \mathrm{Im}\, w[i_{t}]'),
        description=text.DECOMPLEX_DESCRIPTION,
        references=(modeling_lines(152, 153),)),
}

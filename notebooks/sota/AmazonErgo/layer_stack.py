# Claude Fable 5.2, effort low.
'''The 64 layers of Amazon Ergo, as repetition blocks over the boxed modes.

Every layer is `ErgoDecoderLayer` of the reference: an attention sublayer and a
feed-forward sublayer. Each sublayer normalises its input with an RMS normalisation
and normalises its output with a second one. `ErgoResidualGate` then mixes the
normalised output with the hidden state from before the sublayer. It holds one learned
number per channel, `\\rho`, and returns

    y = g b + \\sqrt{1 + g} e^{-\\mathrm{softplus}(\\rho) / 2} r,    g = \\sigma(\\rho)

for the branch output `b` and the hidden state `r`. The expression writes both
factors as the reference writes them. In the reals `e^{-\\mathrm{softplus}(\\rho)}` is
`1 - g`, so the factor of the hidden state is `\\sqrt{1 - g^{2}}` and the squares of
the two factors of a channel sum to one. In FP32 the two forms differ where `g` rounds
to one, so the expression keeps the form of the reference.

`RGate` is a box. It reads the weight and returns the gate and the factor of every
channel, which depend on no token and are computed once. The mix that follows is
written out as two products and one addition: the output of the sublayer times the
gate, the hidden state times the factor, and their sum. Each product reads its factor
at the channel and its state at the token and the channel. The three operations stand
in a block titled Gated Sum, which a figure draws open. The block reads the
gate and the factor before the two states, and a figure therefore draws the residual
gate box at the top of a gated residual, the sublayer below it, and the hidden state
from before the sublayer along the bottom. The weight of the attention
sublayer is named `\\rho^{A}` and the weight of the feed-forward sublayer
`\\rho^{F}`.

`ErgoConfig.__post_init__` gives layer `i` full attention where `i + 1` is a multiple
of 4 and a sliding window otherwise, and gives layer 0 the dense MLP and every later
layer the mixture of experts:

    layer 0             sliding window, dense MLP
    layers 1 and 2      sliding window, mixture of experts
    layer 3             full attention, mixture of experts
    layers 4 to 63      15 groups of 3 sliding window layers and 1 full attention
                        layer, each with the mixture of experts

The counts add to 1 + 2 + 1 + 15 (3 + 1) = 64, of which 48 are sliding window layers
and 16 full attention layers.

The hidden state is the only wire between the layers, so every repeated block returns
its own domain.
'''
from __future__ import annotations

import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops

from notebooks.sota.DeepSeekV41Flash.construction_idioms import (
    boxed, hold, over, route)
from notebooks.sota.DeepSeekV41Flash.custom_operations import sigmoid, weights
from notebooks.sota.AmazonErgo.attention_modes import FULL, WINDOW
from notebooks.sota.AmazonErgo.declared_axes import R, STATE, m, x
from notebooks.sota.AmazonErgo.feed_forward import DENSE_MLP
from notebooks.sota.AmazonErgo.mixture_of_experts import MIXTURE
from notebooks.sota.AmazonErgo.reference_links import (
    checkpoint_config_lines, configuration_lines, modeling_lines)
from notebooks.sota.AmazonErgo.released_constants import NORM_EPSILON
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

WINDOW_LAYERS_AFTER_THE_FIRST = 2
WINDOW_LAYERS_OF_A_GROUP = 3
GROUPS = 15

RESIDUAL_COLOUR = '#F1F4C1'
GATE_COLOUR = '#E6EEF5'
MIX_COLOUR = '#F7E0EF'
LAYER_COLOUR = '#EFEFF4'
WINDOW_LAYER_COLOUR = '#F3F3F4'
ATTENTION_GATE_NAME = '\\rho^{A}'
FEED_FORWARD_GATE_NAME = '\\rho^{F}'
RESIDUAL_GATE_BOX = 'RGate'
RESIDUAL_FACTOR_NAME = '\\sqrt{1 + \\sigma}\\, e^{-s^{+} / 2}'

GATE_MIX_REFERENCES = (modeling_lines(430, 441),)
LAYER_REFERENCES = (modeling_lines(444, 483),)
PLAN_REFERENCES = (configuration_lines(100, 111), checkpoint_config_lines(8),
                   checkpoint_config_lines(24), checkpoint_config_lines(27),
                   modeling_lines(448), modeling_lines(608, 616))

GATES = cat.Array(R, (m,))
NUMBER = cat.Array(R, ())


def gate_of_every_channel() -> cat.Broadcasted:
    return over((m,), sigmoid())


def factor_of_the_hidden_state() -> cat.Broadcasted:
    '''The factor of the hidden state at every channel, written from the weight as
    the reference writes it: `sqrt(1 + sigmoid(rho)) exp(-softplus(rho) / 2)`.'''
    softplus = nm.Logarithm.template(nm.E, nm.E ** nm.x + nm.Integer(1))
    half = nm.Integer(1) / nm.Integer(2)
    return over((m,), ops.Arithmetic.template(
        nm.SquareRoot(nm.Integer(1) + nm.Sigmoid(nm.x))
        * nm.E ** (nm.Integer(-1) * half * softplus),
        name=RESIDUAL_FACTOR_NAME))


def gate_and_factor() -> cat.Block:
    '''`R[m] -> R[m] * R[m]`: the weight of a residual gate read as the gate of every
    channel and the factor of the hidden state at that channel. Neither depends on a
    token.'''
    return cat.Block.template(
        route((0, 0), (GATES,))
        @ (gate_of_every_channel() * factor_of_the_hidden_state()),
        title=text.RESIDUAL_GATE_TITLE, fill_color=GATE_COLOUR,
        description=text.RESIDUAL_GATE_DESCRIPTION, references=GATE_MIX_REFERENCES)


RESIDUAL_GATE = boxed(gate_and_factor(), RESIDUAL_GATE_BOX)
'''The two factors of a residual gate as one box, computed once for every token. The
weight is its operand, so the gate of the attention sublayer and the gate of the
feed-forward sublayer are one box read with two weights.'''

def mix_over_every_token() -> cat.Block:
    '''`R[m] * R[m] * STATE * STATE -> STATE`: the gate and the factor of every
    channel, the normalised output of a sublayer and the hidden state. The output is
    multiplied by the gate, the hidden state by the factor, and the two are added,
    which is the last line of `ErgoResidualGate.forward`.'''
    scale_every_token = einops_simplification.einsum(((m,), (x, m)), (x, m), R)
    return cat.Block.template(
        route((0, 2, 1, 3), (GATES, GATES, STATE, STATE))
        @ (scale_every_token * scale_every_token)
        @ ops.AdditionOp.template(),
        title=text.GATED_SUM_TITLE, fill_color=MIX_COLOUR,
        description=text.GATED_SUM_DESCRIPTION, references=GATE_MIX_REFERENCES)


def normalise_the_hidden_state() -> cat.BroadcastedCategory:
    return over((x,), ops.Normalize.template((m,), epsilon=NORM_EPSILON))


def residual_sublayer(sublayer: cat.BroadcastedCategory, gate_name: str) -> cat.Block:
    '''`STATE -> STATE`: the hidden state normalised, passed through `sublayer`,
    normalised again, and mixed with the hidden state from before the sublayer. The
    residual gate box reads the weight named `gate_name`, and its two factors
    multiply the normalised output and the hidden state before the two are added.'''
    return cat.Block.template(
        route((0, 0), (STATE,))
        @ ((weights(gate_name, (m,)) @ RESIDUAL_GATE)
           * (normalise_the_hidden_state() @ sublayer @ normalise_the_hidden_state())
           * hold(STATE))
        @ mix_over_every_token(),
        title=text.RESIDUAL_TITLE, fill_color=RESIDUAL_COLOUR,
        description=text.RESIDUAL_DESCRIPTION,
        references=(modeling_lines(449, 454), modeling_lines(466, 483)))


def layer(attention: cat.BroadcastedCategory,
          feed_forward: cat.BroadcastedCategory) -> cat.BroadcastedCategory:
    '''One layer: an attention sublayer and a feed-forward sublayer, each inside the
    gated residual.'''
    return (residual_sublayer(attention, ATTENTION_GATE_NAME)
            @ residual_sublayer(feed_forward, FEED_FORWARD_GATE_NAME))


def window_layers(count: int) -> cat.Block:
    return cat.Block.template(
        layer(WINDOW, MIXTURE), title=text.WINDOW_LAYERS_TITLE, repetition=count,
        fill_color=WINDOW_LAYER_COLOUR, description=text.WINDOW_LAYERS_DESCRIPTION,
        references=LAYER_REFERENCES)


def hybrid_group(window_layer_count: int, repetition: int, title: str,
                 description: str) -> cat.Block:
    '''A run of sliding window layers followed by one full attention layer, repeated
    `repetition` times.'''
    return cat.Block.template(
        window_layers(window_layer_count) @ layer(FULL, MIXTURE),
        title=title, repetition=repetition, fill_color=LAYER_COLOUR,
        description=description, references=PLAN_REFERENCES)


first_layer = cat.Block.template(
    layer(WINDOW, DENSE_MLP), title=text.FIRST_LAYER_TITLE, fill_color=LAYER_COLOUR,
    description=text.FIRST_LAYER_DESCRIPTION, references=PLAN_REFERENCES)

first_group = hybrid_group(
    WINDOW_LAYERS_AFTER_THE_FIRST, 1, text.FIRST_GROUP_TITLE,
    text.FIRST_GROUP_DESCRIPTION)

later_groups = hybrid_group(
    WINDOW_LAYERS_OF_A_GROUP, GROUPS, text.LATER_GROUPS_TITLE,
    text.LATER_GROUPS_DESCRIPTION)

layer_stack = first_layer @ first_group @ later_groups


class RepetitionIsNotAnInteger(ValueError):
    '''A repeated block whose repetition is a symbol, so its runs cannot be counted.'''


def runs_of_blocks_titled(title: str, term: object, repetitions: int = 1) -> int:
    '''How many times a block titled `title` runs in `term`. Each occurrence counts
    once for every iteration of the repeated blocks around it, so a block inside a
    block of repetition 3 inside a block of repetition 15 counts 45 times.'''
    match term:
        case cat.Composed(content=parts) | cat.ProductOfMorphisms(content=parts):
            return sum(runs_of_blocks_titled(title, part, repetitions)
                       for part in parts)
        case cat.Block(body=body, block_tag=block_tag):
            if not isinstance(block_tag.repetition, nm.Integer):
                raise RepetitionIsNotAnInteger(
                    f'the repetition {block_tag.repetition.to_latex()} is no integer')
            aesthetics = block_tag.aesthetics
            titled = aesthetics is not None and aesthetics.title == title
            inside = repetitions * block_tag.repetition._value
            return (inside if titled else 0) + runs_of_blocks_titled(
                title, body, inside)
        case cat.Broadcasted(operator=ops.BlockOperator(block=block)):
            return runs_of_blocks_titled(title, block, repetitions)
        case _:
            return 0


def layer_count(term: cat.Morphism) -> int:
    '''The number of layers `term` runs, read off its blocks: every layer holds one
    attention sublayer, of full attention or of a sliding window.'''
    return (runs_of_blocks_titled(text.FULL_TITLE, term)
            + runs_of_blocks_titled(text.WINDOW_TITLE, term))

# Claude Fable 5.2, effort low.
'''The mixture of experts of Amazon Ergo: 256 routed experts, eight kept per token, and
one shared expert that every token runs.

The mixture is `ErgoMoE` of the reference, and it stands in every layer from 1 to 63.
The router is `ErgoTopkRouter`. It scores every expert with a sigmoid of a linear map
of the hidden state. A correction bias is added to one copy of the scores, and the
eight largest biased scores choose the experts. The unbiased scores are read at the
eight chosen experts, divided by their sum plus `\\varepsilon_{\\mathrm{r}}`, and
multiplied by `\\lambda`, which is `moe_routed_scaling_factor`. The bias therefore
changes which experts run and never scales the output of an expert. The configuration
names the method `sigmoid_topk`.

Everything from `W^{R}` to the eight scaled gates is one box, `Gate`, whose chosen
experts are marked by `[x > 0]` of their biased scores. The reference gathers the
unbiased scores at the chosen experts and tests no sign, so the two agree wherever
every chosen expert has a positive biased score.

Each routed expert is the map of `feed_forward` at the size `moe_intermediate_size`,
followed by an RMS normalisation of its output, `ErgoExpertNorm`, whose gain is one
number per expert and per channel. The weights of the experts produce the expert axis,
and the diagonalisation after the down projection keeps the entries where the slot and
the expert agree. The normalisation divides the output of each chosen expert by its
root mean square over the hidden size, and the gain `\\gamma` multiplies it at its own
expert. One contraction over the eight chosen experts multiplies the normalised outputs
by the gates and sums them. The reference multiplies them at the same place, after the
normalisation, so the size of the output of the down projection does not reach the
sum.

The shared expert is `ErgoSharedExpert`: the same map at the size
`shared_intermediate_size`, followed by an RMS normalisation with one gain per
channel. Its output is added to the sum of the routed experts.

Every operation of the mixture is the same map at every token, so the mixture is one
box computed once per token, confirmed against its body lifted over the tokens.
'''
from __future__ import annotations

import algebra.discovering_broadcasts as discovering_broadcasts
import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import deepseek.data_structure as dst

from notebooks.sota.DeepSeekV41Flash.construction_idioms import (
    boxed, hold, l1_norm_over, over, route)
from notebooks.sota.DeepSeekV41Flash.custom_operations import (
    indicator, sigmoid, weights)
from notebooks.sota.AmazonErgo.declared_axes import (
    R, TOKEN_STATE, e, f, m, s, selected_experts, x)
from notebooks.sota.AmazonErgo.feed_forward import (
    FEED_FORWARD_REFERENCES, rectify_and_square, up_and_down)
from notebooks.sota.AmazonErgo.reference_links import (
    checkpoint_config_lines, modeling_lines)
from notebooks.sota.AmazonErgo.released_constants import (
    NORM_EPSILON, ROUTED_SCALE, ROUTER_EPSILON)
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

GATE_BOX = 'Gate'
MIXTURE_BOX = 'MoE'
GATE_COLOUR = '#F7E0EF'
EXPERTS_COLOUR = '#C1E8F7'
SHARED_COLOUR = '#DFF0D8'
MIXTURE_COLOUR = '#FFE2BB'
ROUTER_BIAS_NAME = '\\mathrm{bias}'
EXPERT_GAIN_NAME = '\\gamma'
DIAGONAL_VIEW_NAME = '\\mathrm{Diagonal}'
ROUTED_SCALE_NAME = '\\lambda x'

ROUTER_REFERENCES = (modeling_lines(390, 405), modeling_lines(368, 387),
                     checkpoint_config_lines(21, 22), checkpoint_config_lines(25, 26))
EXPERT_REFERENCES = (modeling_lines(316, 339), modeling_lines(303, 313),
                     modeling_lines(343, 365), *FEED_FORWARD_REFERENCES,
                     checkpoint_config_lines(17, 18))
SHARED_REFERENCES = (modeling_lines(288, 300), checkpoint_config_lines(35))
MIXTURE_REFERENCES = (modeling_lines(408, 427), modeling_lines(448))


def add_correction_bias() -> cat.BroadcastedCategory:
    '''The correction bias added to a copy of one token's scores. The bias is one
    number per expert, so the addition is broadcast over the experts and both of its
    operands are read at the expert.'''
    scores = cat.Array(R, (e,))
    return ((hold(scores) * weights(ROUTER_BIAS_NAME, (e,)))
            @ over((e,), ops.AdditionOp.template()))


def score_and_choose() -> tuple[cat.BroadcastedCategory, cat.Axis]:
    '''One token's unbiased scores read at the eight experts chosen by the biased
    scores, and the sparse expert axis `k/e` that carries them.'''
    scores = cat.Array(R, (e,))
    choose = dst.TopK.template(
        k=selected_experts, axis=e,
        name=fd.DynamicName('k/e', code_form='selected_experts'))
    chosen_experts = choose.cod()[0].shape()[0]
    return ((ops.Linear.template((m,), (e,), 'W^{R}') @ sigmoid()
             @ route((0, 0), (scores,))
             @ ((add_correction_bias() @ choose @ indicator()) * hold(scores))
             @ dst.Select.template(chosen_experts, e)),
            chosen_experts)


def scale_gates() -> cat.Broadcasted:
    '''Every normalised gate multiplied by the routed scaling factor.'''
    return ops.Arithmetic.template(nm.x * ROUTED_SCALE, name=ROUTED_SCALE_NAME)


def expert_gate() -> tuple[cat.Broadcasted, cat.Axis]:
    '''The router as one named box, from one token's hidden state to the eight gates,
    and the sparse expert axis that carries the gates.'''
    chosen, chosen_experts = score_and_choose()
    return boxed(cat.Block.template(
        chosen @ l1_norm_over((chosen_experts,), 0, epsilon=ROUTER_EPSILON)
        @ over((chosen_experts,), scale_gates()),
        title=text.GATE_TITLE, fill_color=GATE_COLOUR,
        description=text.GATE_DESCRIPTION, references=ROUTER_REFERENCES),
        GATE_BOX), chosen_experts


def normalise_expert_outputs[A: cat.Axis](chosen_experts: A) -> cat.BroadcastedCategory:
    '''The output of every chosen expert divided by its root mean square over the
    hidden size and multiplied by the gain of its expert. The gain is one number per
    expert and per channel, and the product reads it at the chosen experts.'''
    outputs = (chosen_experts, m)
    return (over((chosen_experts,),
                 ops.Normalize.template((m,), gain=False, epsilon=NORM_EPSILON))
            @ (hold(cat.Array(R, outputs)) * weights(EXPERT_GAIN_NAME, outputs))
            @ einops_simplification.einsum((outputs, outputs), outputs, R))


def down_projection[A: cat.Axis](chosen_experts: A) -> cat.BroadcastedCategory:
    '''`W^{D}` produces the expert axis as the up projection does, so its implicit
    weight holds all 256 down projections. The diagonalisation after it keeps the
    entries where the slot and the expert agree, and the normalisation and the gain
    then run over the 8 chosen experts alone.'''
    return (over((chosen_experts,), ops.Linear.template((f,), (e, m), 'W^{D}'))
            @ ops.View.template(
                reindexing=cat.Rearrangement((0, 0, 1), (chosen_experts, m)),
                name=DIAGONAL_VIEW_NAME)
            @ normalise_expert_outputs(chosen_experts))


def routed_experts[A: cat.Axis](chosen_experts: A) -> cat.Block:
    '''`R[k/e] * R[m] -> R[m]`: the eight gates and one token through the eight chosen
    experts, each with its own weights and its own gain, and the sum of their
    normalised outputs under the gates. The block is `ErgoExperts.forward` of the
    reference, which ends in that sum.'''
    return cat.Block.template(
        (hold(cat.Array(R, (chosen_experts,)))
         * (ops.Linear.template((m,), (e, f), 'W^{U}')
            @ rectify_and_square()
            @ down_projection(chosen_experts)))
        @ combine(),
        title=text.EXPERTS_TITLE, fill_color=EXPERTS_COLOUR,
        description=text.ROUTED_EXPERTS_DESCRIPTION, references=EXPERT_REFERENCES)


def shared_expert() -> cat.Block:
    '''The expert every token runs, with its output normalised.'''
    return cat.Block.template(
        up_and_down(s, 'W^{Us}', 'W^{Ds}')
        @ ops.Normalize.template((m,), epsilon=NORM_EPSILON),
        title=text.SHARED_EXPERT_TITLE, fill_color=SHARED_COLOUR,
        description=text.SHARED_EXPERT_DESCRIPTION,
        references=(*SHARED_REFERENCES, *FEED_FORWARD_REFERENCES))


def combine() -> cat.Broadcasted:
    '''The gates against the outputs of the chosen experts: one contraction over the
    eight chosen experts, which is the multiplication and the sum together.'''
    return ops.Einops.template('k, k m -> m')


def mix_one_token() -> cat.Block:
    '''One token through the gate box and the eight experts it chose, with the outputs
    of the experts combined under the gates and the shared expert added.'''
    gate, chosen_experts = expert_gate()
    return cat.Block.template(
        route((0, 0, 0), (TOKEN_STATE,))
        @ (((gate * hold(TOKEN_STATE)) @ routed_experts(chosen_experts))
           * shared_expert())
        @ ops.AdditionOp.template(),
        title=text.MIXTURE_TITLE, fill_color=MIXTURE_COLOUR,
        description=text.MIXTURE_DESCRIPTION, references=MIXTURE_REFERENCES)


MIXTURE_BODY = mix_one_token()
MIXTURE = discovering_broadcasts.broadcast_block_over_axes(
    MIXTURE_BODY, (x,), ((0,),), MIXTURE_BOX)
MIXTURE_CONFIRMATION = discovering_broadcasts.confirm_broadcast_expansion(
    over((x,), MIXTURE_BODY), MIXTURE)

# Claude Fable 5.2, effort low.
'''What an inspection box shows over an operator of Amazon Ergo.

A block of the model carries its own title, description and references. An operator
carries none, and neither does a reindexing, so the four tables here supply them to the
display, as `notebooks/sota/GLM53/operator_explanations.py` does for GLM-5.3.

`OPERATOR_EXPLANATIONS` explains each operator that no rule writes out in primitives:
the top-8 over the experts, the read of the unbiased scores at the kept experts, the
embedding, the reading of pairs as complex numbers and back, and the elementwise maps
whose name hides part of their formula.

`OPERATOR_REFERENCES` gives the reference lines an expanded operator stands for. An RMS
normalisation, a softmax, a division by a sum and a linear map are written out by
`algebra.registries.standard_expansions`, so their boxes draw the expansion and take
their links from this table.

`OPERATOR_ROLES` says what each weight of the model is for, by the text of the weight's
name, with the line of `modeling_ergo.py` that declares it. The table of turns takes
its row from `rotary_embedding.TABLE_ROLES`.

`REINDEXING_EXPLANATIONS` explains the three named views, by the text of the name.

`with_explanation_tables` writes the four tables into the fields of a
`DiagramSettings` that the display reads.
'''
from __future__ import annotations

import dataclasses

import algebra.write_index_notation as write_index_notation
import data_structure.Category as cat
import data_structure.Operators as ops
import data_structure.Term as fd
import deepseek.data_structure as dst
from websocket_transfer.auxiliary_information import OperatorRole

import notebooks.display.notebook_diagrams as notebook_diagrams
from notebooks.display.explain_operators import (
    ExplanationOfOperator, OperatorExplanation, explain_named_arithmetic)
from notebooks.display.explain_reindexings import ReindexingExplanation
from notebooks.sota.DeepSeekV41Flash.custom_operations import indicator, sigmoid
from notebooks.sota.AmazonErgo import (
    feed_forward, grouped_query_attention, layer_stack, mixture_of_experts,
    rotary_embedding)
from notebooks.sota.AmazonErgo.reference_links import (
    RELU_SQUARED_REFERENCES, SLIDING_WINDOW_MASK_REFERENCES, declared_at,
    modeling_lines)
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text


def name_of(node: cat.Broadcasted) -> str:
    '''The text a table keys an operator by: the bodies of its name.'''
    return node.operator.name.to_bodies()


def table_key(name: str) -> str:
    '''The text a table keys a named operator by, from the LaTeX of its name.'''
    return fd.DynamicName.from_str(name).to_bodies()


def explain_top_k(target: cat.Broadcasted) -> OperatorExplanation:
    '''The box over the top-8 over the experts. `s` is the biased scores and `y` the
    values handed out.'''
    operator = target.operator
    scored, = write_index_notation.axis_letters(target.input_weaves[0].target().shape())
    score = write_index_notation.read_at('s', (scored,))
    kept = (rf'{score} \text{{ is among the }} {operator.k.to_latex()} '
            rf'\text{{ largest of }} s')
    return OperatorExplanation(
        title=r'\text{TopK}',
        formula=(rf'{write_index_notation.read_at("y", (scored,))} = {score} '
                 rf'\text{{ where }} {kept}'),
        description=text.TOP_K_EXPERTS_DESCRIPTION,
        references=(modeling_lines(402),))


ARITHMETIC_ROLES: dict[str, str] = {
    grouped_query_attention.SCORE_SCALE_NAME: text.ATTENTION_SCALE_ROLE,
    name_of(sigmoid()): text.SIGMOID_ROLE,
    feed_forward.RELU_SQUARED_NAME: text.RELU_SQUARED_ROLE,
    name_of(indicator()): text.INDICATOR_ROLE,
    mixture_of_experts.ROUTED_SCALE_NAME: text.ROUTED_SCALE_ROLE,
    layer_stack.RESIDUAL_FACTOR_NAME: text.RESIDUAL_FACTOR_ROLE,
}

ARITHMETIC_REFERENCES: dict[str, fd.Prod[cat.CodeReference]] = {
    grouped_query_attention.SCORE_SCALE_NAME: (modeling_lines(182),
                                               modeling_lines(205)),
    name_of(sigmoid()): (modeling_lines(401), modeling_lines(439)),
    feed_forward.RELU_SQUARED_NAME: (modeling_lines(282), modeling_lines(285),
                                     *RELU_SQUARED_REFERENCES),
    name_of(indicator()): (modeling_lines(402, 403),),
    mixture_of_experts.ROUTED_SCALE_NAME: (modeling_lines(404),),
    layer_stack.RESIDUAL_FACTOR_NAME: (modeling_lines(440, 441),),
}


OPERATOR_EXPLANATIONS: dict[type[cat.Operator], ExplanationOfOperator] = {
    dst.TopK: explain_top_k,
    ops.Arithmetic: explain_named_arithmetic(ARITHMETIC_ROLES, ARITHMETIC_REFERENCES),
    dst.Select: OperatorExplanation(
        title=r'\text{Select}',
        formula=(r'\mathrm{Select}(w, p)[j] = w[j]\, p[j] '
                 r'\text{ at each live position } j'),
        description=text.SELECT_DESCRIPTION,
        references=(modeling_lines(403),)),
    ops.Embedding: OperatorExplanation(
        title=r'\text{Embedding}',
        formula=r'E(t) = W[t]',
        description=text.EMBEDDING_DESCRIPTION,
        references=(modeling_lines(551),)),
    **rotary_embedding.OPERATOR_EXPLANATIONS,
}

OPERATOR_REFERENCES: dict[type[cat.Operator], fd.Prod[cat.CodeReference]] = {
    ops.Normalize: (modeling_lines(45, 54), modeling_lines(303, 313)),
    ops.SoftMax: (modeling_lines(186),),
    ops.L1Norm: (modeling_lines(404),),
}

OPERATOR_ROLES: dict[str, OperatorRole] = {
    table_key('W^{Q}'): declared_at(text.QUERY_PROJECTION_ROLE, 212, 216),
    table_key('W^{K}'): declared_at(text.KEY_PROJECTION_ROLE, 212, 216),
    table_key('W^{V}'): declared_at(text.VALUE_PROJECTION_ROLE, 212, 216),
    table_key('W^{O}'): declared_at(text.OUTPUT_PROJECTION_ROLE, 217),
    table_key('W^{R}'): declared_at(text.ROUTER_ROLE, 393),
    table_key(mixture_of_experts.ROUTER_BIAS_NAME): declared_at(
        text.CORRECTION_BIAS_ROLE, 396),
    table_key('W^{U}'): declared_at(text.EXPERT_UP_PROJECTION_ROLE, 321),
    table_key('W^{D}'): declared_at(text.EXPERT_DOWN_PROJECTION_ROLE, 322, 324),
    table_key(mixture_of_experts.EXPERT_GAIN_NAME): declared_at(
        text.EXPERT_GAIN_ROLE, 306),
    table_key('W^{Us}'): declared_at(text.SHARED_UP_PROJECTION_ROLE, 293),
    table_key('W^{Ds}'): declared_at(text.SHARED_DOWN_PROJECTION_ROLE, 294),
    table_key('W^{Ud}'): declared_at(text.DENSE_UP_PROJECTION_ROLE, 280),
    table_key('W^{Dd}'): declared_at(text.DENSE_DOWN_PROJECTION_ROLE, 281),
    table_key(layer_stack.ATTENTION_GATE_NAME): declared_at(
        text.ATTENTION_GATE_ROLE, 453),
    table_key(layer_stack.FEED_FORWARD_GATE_NAME): declared_at(
        text.FEED_FORWARD_GATE_ROLE, 454),
    table_key('W^{L}'): declared_at(text.OUTPUT_HEAD_ROLE, 635),
    **rotary_embedding.TABLE_ROLES,
}

REINDEXING_EXPLANATIONS: dict[str, ReindexingExplanation] = {
    grouped_query_attention.BACK_VIEW_NAME: ReindexingExplanation(
        description=text.BACK_VIEW_DESCRIPTION,
        references=(modeling_lines(183, 184), modeling_lines(598))),
    grouped_query_attention.WINDOW_VIEW_NAME: ReindexingExplanation(
        description=text.WINDOW_VIEW_DESCRIPTION,
        references=(modeling_lines(204), modeling_lines(599),
                    *SLIDING_WINDOW_MASK_REFERENCES)),
    mixture_of_experts.DIAGONAL_VIEW_NAME: ReindexingExplanation(
        description=text.DIAGONAL_VIEW_DESCRIPTION,
        references=(modeling_lines(327, 339), modeling_lines(359, 363))),
}


def with_explanation_tables(
    settings: notebook_diagrams.DiagramSettings,
) -> notebook_diagrams.DiagramSettings:
    '''`settings` with the four tables of this module in the fields the display
    reads.'''
    return dataclasses.replace(
        settings,
        operator_explanations=OPERATOR_EXPLANATIONS,
        operator_references=OPERATOR_REFERENCES,
        operator_roles=OPERATOR_ROLES,
        reindexing_explanations=REINDEXING_EXPLANATIONS)

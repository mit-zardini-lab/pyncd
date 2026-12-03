# Claude Fable 5.2, effort low.
'''Amazon Ergo with a quantisation on every wire and a cast wherever a value changes
quantisation, as `transformers` runs the BF16 checkpoint.

`whole_model.ergo` is written in the reals. A quantisation is the number format a
value is held in, together with the size of that format in bits. Amazon publishes the
model three times. The model card directs a user of `transformers` to
`Amazon-FMR/Ergo-bf16`, and the quantised model here is that checkpoint loaded in the
BF16 named by its configuration and run by `modeling_ergo.py`. `RELEASED_POLICY`
states its quantisations, read from that file and from the headers of the checkpoint,
all pinned in `reference_links`. `quantization.processing.quantise_model` writes them
onto every wire of the expression, putting a `TypeConvert` named `cast` wherever an
operation requires a quantisation not carried by the value.

The reference holds the hidden state in FP32 from the embedding to the final
normalisation. `_keep_in_fp32_modules_strict` keeps the embedding, every RMS
normalisation, the residual gates, the router weight, the gain after every expert and
the correction bias in FP32, and every other weight is loaded in BF16. Each sublayer is
a branch computed in BF16: the layer normalises the FP32 hidden state in FP32, rounds
the result to BF16, runs the attention or the feed-forward map, reads the BF16 output
back into FP32, normalises it in FP32, and mixes it with the FP32 hidden state in the
residual gate.

Eight boxes and two titled blocks depart from the default rules, and `BOX_POLICIES`
names them. `BLOCK_RESULTS` names the quantisation returned by a third titled block. The normalisations around a branch and the final normalisation read and
return FP32. The box of the residual gate returns FP32, and the two products and the sum after it
compute in the FP32 of their operands. The attention and the
feed-forward boxes require their operand in BF16, which is the one cast of the
normalised hidden state in front of a sublayer. The two attention cores compute their
scores and the scale in BF16, take the softmax in FP32, and read the operands of their
products at the quantisation with the fewest bits, which is the cast of the softmax to
BF16 before the product with the values. The dense MLP and the mixture apply their
activation in BF16. The router and the output head read BF16 operands and keep the
FP32 accumulator of the product, which is `ErgoLinearWithFP32Output`. The block of the
routed experts sums the eight weighted outputs in FP32 and returns BF16, and the
shared expert is added in BF16.

The quantised expression follows `eager_attention_forward`, the attention written in
`modeling_ergo.py`, and every cast of it stands where a cast of that code stands.
`transformers` runs that code when a model is loaded with
`attn_implementation="eager"`. With no such argument it runs the SDPA kernel of
PyTorch, which receives the BF16 queries, keys and values and holds no cast to FP32
written in `transformers`. The four casts around the two softmaxes belong to the
eager attention alone.

`released_quantisation_levels` states the MXFP8 and the MXFP4 checkpoint as two more
levels, each this policy with the two projections of the routed experts read in the
format of its checkpoint. `transformers` at the pinned commit runs neither: its MXFP4
integration replaces the experts of `GptOssMLP` alone.
`with_quantised_explanation_tables` writes into the role of each routed expert weight
that `Amazon-FMR/Ergo` holds it in MXFP4.
'''
from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import data_structure.Category as cat
import data_structure.Term as fd
import quantization.algebra.strip_quantisations as strip_quantisations
import quantization.data_structure.Quantization as Quantization
import quantization.processing.quantise_model as quantise_model
from websocket_transfer.auxiliary_information import OperatorRole

import notebooks.display.cast_presentation as cast_presentation
import notebooks.display.notebook_diagrams as notebook_diagrams
import notebooks.sota.AmazonErgo.attention_modes as attention_modes
import notebooks.sota.AmazonErgo.derive_cached_amazon_ergo as derive_cached_amazon_ergo
import notebooks.sota.AmazonErgo.feed_forward as feed_forward
import notebooks.sota.AmazonErgo.grouped_query_attention as grouped_query_attention
import notebooks.sota.AmazonErgo.layer_stack as layer_stack
import notebooks.sota.AmazonErgo.mixture_of_experts as mixture_of_experts
import notebooks.sota.AmazonErgo.operator_explanations as operator_explanations
import notebooks.sota.AmazonErgo.slide_causal_reads as slide_causal_reads
import notebooks.sota.AmazonErgo.whole_model as whole_model
from notebooks.display.explain_operators import ExplanationOfOperator
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text
from notebooks.sota.AmazonErgo.reference_links import (
    bf16_checkpoint_lines, declared_at, documentation_lines, library_lines,
    modeling_lines)

BF16 = Quantization.BF16
FP32 = Quantization.FP32
INT64 = Quantization.INT64
MXFP4 = Quantization.MXFP4

EMBEDDING_NAME = 'E'
ROUTER_WEIGHT_NAME = 'W^{R}'
FP32_WEIGHT_NAMES = (
    EMBEDDING_NAME, layer_stack.ATTENTION_GATE_NAME, layer_stack.FEED_FORWARD_GATE_NAME,
    mixture_of_experts.EXPERT_GAIN_NAME, mixture_of_experts.ROUTER_BIAS_NAME)
RELEASED_WEIGHTS: dict[str, Quantization.Quantified] = {
    operator_explanations.table_key(name): FP32 for name in FP32_WEIGHT_NAMES}
'''The read quantisation of every weight not read in BF16: the embedding, the weights
of the two residual gates, the gain after every routed expert and the correction
bias, which the checkpoint stores in FP32 and `_keep_in_fp32_modules_strict` keeps
there. The gain of every RMS normalisation is FP32 as well. An `ops.Normalize` holds
its gain without a name, so no entry of this mapping states it.'''

MODULE_QUANTISATIONS: dict[str, Quantization.Quantified] = {
    operator_explanations.table_key(ROUTER_WEIGHT_NAME): FP32}
'''The quantisation a module holds a weight in where that differs from the
quantisation the weight is read at. The router weight is BF16 in the checkpoint and
FP32 in the module, and `ErgoLinearWithFP32Output` rounds it to the BF16 of its
operand before the product. Every value of a weight loaded from BF16 is a BF16 value,
so the rounding changes none.'''

WEIGHTS_IN_MXFP4_IN_THE_FIRST_CHECKPOINT = ('W^{U}', 'W^{D}')
'''The two projections of every routed expert, which `Amazon-FMR/Ergo` stores in
MXFP4 and `Amazon-FMR/Ergo-bf16` in BF16.'''

FEWEST_BITS = quantise_model.ContractionQuantisation.FEWEST_BITS
ACCUMULATED_CONTRACTIONS = quantise_model.ContractionQuantisation.ACCUMULATED
ACCUMULATED_PROJECTIONS = quantise_model.ProjectionQuantisation.ACCUMULATED
CARRIED = quantise_model.ArithmeticQuantisation.CARRIED

BRANCH = quantise_model.BoxPolicy(operands=BF16)
'''A sublayer whose caller rounds the normalised hidden state to BF16 in front of the
call, which is the `.to(branch_dtype)` of `ErgoDecoderLayer.forward`.'''
ATTENTION_CORE = quantise_model.BoxPolicy(
    arithmetic=CARRIED, softmax=FP32, contractions=FEWEST_BITS)
'''The eager attention: the scores and their scale in BF16, the softmax in FP32, and
its weights rounded to BF16 for the product with the values.'''

BOX_POLICIES: dict[str, quantise_model.BoxPolicy] = {
    text.RESIDUAL_TITLE: quantise_model.BoxPolicy(normalisations=FP32),
    layer_stack.RESIDUAL_GATE_BOX: quantise_model.BoxPolicy(results=FP32),
    attention_modes.FULL_BOX: BRANCH,
    attention_modes.WINDOW_BOX: BRANCH,
    grouped_query_attention.CORE_BOX: ATTENTION_CORE,
    grouped_query_attention.WINDOW_CORE_BOX: ATTENTION_CORE,
    feed_forward.DENSE_BOX: dataclasses.replace(BRANCH, arithmetic=CARRIED),
    mixture_of_experts.MIXTURE_BOX: dataclasses.replace(
        BRANCH, arithmetic=CARRIED, contractions=ACCUMULATED_CONTRACTIONS),
    mixture_of_experts.GATE_BOX: quantise_model.BoxPolicy(
        projections=ACCUMULATED_PROJECTIONS),
    text.OUTPUT_TITLE: quantise_model.BoxPolicy(
        normalisations=FP32, projections=ACCUMULATED_PROJECTIONS),
}
'''The boxes and the titled blocks departing from the default rules, each for the lines
`POLICY_ROWS` cites. The first and the last entry are titles of blocks, and the others
are names of boxes.'''

BLOCK_RESULTS: dict[str, tuple[Quantization.Quantified]] = {
    text.EXPERTS_TITLE: (BF16,)}
'''The block of the routed experts returns BF16, which is the
`.to(hidden_states.dtype)` closing `ErgoExperts.forward`. Inside the block the sum
under the gates reads its operands at the quantisation with the fewest bits, which
puts the cast closing `ErgoExpertNorm.forward` on the normalised outputs.'''

RELEASED_POLICY = quantise_model.QuantizationPolicy(
    inputs=BF16,
    activations=BF16,
    scalars=FP32,
    results=FP32,
    weights=RELEASED_WEIGHTS,
    weights_by_default=BF16,
    boxes=BOX_POLICIES,
    block_results=BLOCK_RESULTS,
    integers=INT64)

QUANTISED = quantise_model.quantise_model(whole_model.ergo, RELEASED_POLICY)

ergo_quantised = QUANTISED.morphism

WEIGHT_QUANTISATIONS: Mapping[str, Quantization.Quantified] = (
    QUANTISED.weight_quantisations)

ergo_quantised_slid = quantise_model.quantise_model(
    slide_causal_reads.ergo_slid, RELEASED_POLICY).morphism
'''The model in the CausalSlide with the quantisations of the policy, which is the form
a figure of the quantised model is drawn in.'''

cached_ergo_quantised = quantise_model.quantise_model(
    derive_cached_amazon_ergo.cached_ergo, RELEASED_POLICY).morphism
'''The pass over new tokens with the quantisations of the policy. A cache holds its
entries at the quantisation they arrive with, which is the BF16 of the keys and the
values.'''

ergo_without_quantisations = strip_quantisations.strip_quantisations(ergo_quantised)
'''The quantised model with every quantisation taken back off it, which is the
arithmetic of `whole_model.ergo` with no format on any wire and no conversion
anywhere.'''

ATTENTION_FOLLOWED = 'eager_attention_forward'
'''The attention of the reference that the quantised expression follows.
`transformers` selects SDPA when no implementation is asked for, and the reference
also declares support for flash attention. Those kernels round where their own code
says and were not read.'''


def released_assigned_sizes(term: cat.Morphism = ergo_quantised) -> dict[str, int]:
    '''The released size of every symbol of a quantised form of the model.'''
    return whole_model.released_assigned_sizes(term)


POLICY_TABLE_HEADER: tuple[str, str] = (
    '| quantisation | what it applies to | lines |', '|---|---|---|')


def linked(*references: cat.CodeReference) -> str:
    '''The markdown links of `references`, separated by commas.'''
    return ', '.join(reference.label if reference.url is None
                     else f'[{reference.label}]({reference.url})'
                     for reference in references)


POLICY_ROWS: tuple[tuple[Quantization.Quantified, str, str], ...] = (
    (FP32,
     'the hidden state, from the embedding to the final normalisation. The embedding '
     'is declared and kept in FP32, and every layer returns the FP32 written by its '
     'second residual gate',
     linked(modeling_lines(551), modeling_lines(502, 516), modeling_lines(464, 483),
            documentation_lines(35))),
    (FP32,
     'the four RMS normalisations of a layer and the final normalisation, each of '
     'which reads FP32, computes in FP32 with its FP32 gain and returns FP32',
     linked(modeling_lines(51, 54), modeling_lines(467), modeling_lines(475),
            modeling_lines(479), modeling_lines(481), modeling_lines(618))),
    (BF16,
     'every branch: the normalised hidden state rounded in front of the attention and '
     'of the feed-forward map, every projection of the attention, of the dense MLP, '
     'of the shared expert and of the routed experts, and the output of every '
     'sublayer. The configuration of the checkpoint names `bfloat16`',
     linked(modeling_lines(464), modeling_lines(467), modeling_lines(479),
            bf16_checkpoint_lines('config.json', 35),
            bf16_checkpoint_lines('README.md', 40))),
    (BF16,
     'the queries and the keys after their normalisation, which computes in FP32 '
     'with an FP32 gain and returns the BF16 given to it',
     linked(modeling_lines(51, 54), modeling_lines(237, 238))),
    (FP32,
     'the rotation of the queries and the keys of a sliding window layer. The table '
     'of turns is computed in FP64 and cast to the FP32 of the hidden state, the '
     'queries and the keys are read into FP32, and the turned heads are rounded back '
     'to BF16',
     linked(modeling_lines(112, 118), modeling_lines(147, 154),
            modeling_lines(603, 606))),
    (BF16,
     'the scores of the eager attention, their scale, and the product of the weights '
     'with the values. The mask added to the scores is FP32, so the scores are FP32 '
     'from that addition, the softmax is taken in FP32, and its weights are rounded '
     'to BF16',
     linked(modeling_lines(182, 188), library_lines('modeling_utils.py', 1855, 1856))),
    (BF16,
     'the activation of the dense MLP, of the shared expert and of every routed '
     'expert, which rectifies and squares a BF16 tensor',
     linked(modeling_lines(285), modeling_lines(299), modeling_lines(337))),
    (FP32,
     'the router from its scores to the scaled gates. The linear map rounds the '
     'weight to the BF16 of the hidden state and accumulates in FP32, and the eight '
     'gates are rounded to BF16 at the end. The reference reads the rounded gates '
     'back into FP32, which changes no value, and the expression keeps them in BF16',
     linked(modeling_lines(368, 387), modeling_lines(399, 405))),
    (FP32,
     'the normalisation after every routed expert and its gain, whose result is '
     'rounded to BF16, and the sum of the eight weighted outputs, which multiplies '
     'BF16 outputs by gates held in FP32 and is rounded to BF16 before the output '
     'of the shared expert is added',
     linked(modeling_lines(309, 313), modeling_lines(360, 365),
            modeling_lines(425, 426))),
    (BF16,
     'the normalisation after the shared expert, which returns the BF16 given to it',
     linked(modeling_lines(296, 300))),
    (FP32,
     'the residual gate, from the sigmoid of its FP32 weight to the mixed hidden '
     'state',
     linked(modeling_lines(435, 441))),
    (FP32,
     'the logits. The output head rounds the normalised hidden state to the BF16 of '
     'its weight and accumulates in FP32. The documentation of the model says that '
     'the head is in FP32, and the code and the checkpoint hold its weight in BF16',
     linked(modeling_lines(368, 387), modeling_lines(635), modeling_lines(684),
            documentation_lines(35),
            bf16_checkpoint_lines('model-00001-of-00065.safetensors'))),
    (INT64,
     'the token identifiers and the positions picked by the top-8 of the router',
     linked(modeling_lines(402), modeling_lines(567))),
)

MXFP4_ROWS: tuple[tuple[Quantization.Quantified, str, str], ...] = (
    (MXFP4,
     'the two projections of every routed expert in the checkpoint '
     '`Amazon-FMR/Ergo`, which `released_quantisation_levels` states as a level of '
     'its own. `transformers` does not run that checkpoint: its MXFP4 integration '
     'replaces the experts of `GptOssMLP` alone',
     linked(library_lines('integrations/mxfp4.py', 499, 525),
            library_lines('quantizers/quantizer_mxfp4.py', 161, 174))),
)


def policy_table() -> str:
    '''The markdown table of the policy, one row per quantisation and site, for a
    notebook cell.'''
    rows = tuple(
        f'| {Quantization.describe_quantisation(quantisation)} | {applies_to} | {line} |'
        for quantisation, applies_to, line in (*POLICY_ROWS, *MXFP4_ROWS))
    return '\n'.join((*POLICY_TABLE_HEADER, *rows))


WEIGHT_TABLE_HEADER: tuple[str, str] = (
    '| weight | read quantisation | quantisation in the module |', '|---|---|---|')


def module_quantisation(name: str) -> str:
    return ('the same' if name not in MODULE_QUANTISATIONS
            else Quantization.describe_quantisation(MODULE_QUANTISATIONS[name]))


def weight_table() -> str:
    '''The markdown table of the quantisation of every weight of the quantised model.
    A weight has no wire, so the figure cannot label it, and the table and the
    inspection box over the weight say the quantisation.'''
    rows = tuple(
        f'| ${name}$ | {Quantization.describe_quantisation(quantisation)} | '
        f'{module_quantisation(name)} |'
        for name, quantisation in sorted(WEIGHT_QUANTISATIONS.items()))
    return '\n'.join((*WEIGHT_TABLE_HEADER, *rows))


def cast_counts(term: cat.Morphism = ergo_quantised) -> Mapping[tuple[str, str], int]:
    '''How many casts of `term` read each pair of formats, counted as written
    operations.'''
    return quantise_model.cast_counts(term)


CAST_TABLE_HEADER: tuple[str, str] = (
    '| read | written | casts written |', '|---|---|---|')


def cast_table() -> str:
    '''The markdown table of `cast_counts`, for a notebook cell.'''
    rows = tuple(f'| {read} | {written} | {count} |'
                 for (read, written), count in cast_counts().items())
    return '\n'.join((*CAST_TABLE_HEADER, *rows))


QUANTISED_OPERATOR_EXPLANATIONS: dict[type[cat.Operator], ExplanationOfOperator] = {
    **operator_explanations.OPERATOR_EXPLANATIONS,
    Quantization.TypeConvert: cast_presentation.cast_explanation,
}

EMBEDDING_TABLE_ROLES: dict[str, OperatorRole] = {
    operator_explanations.table_key(EMBEDDING_NAME): declared_at(
        text.EMBEDDING_TABLE_ROLE, 551)}
'''The role of the embedding table, which `operator_explanations` explains through the
box over the lookup and gives no role, so that the quantisation of the table has a
sentence to be written into.'''


def role_with_its_quantisation(
    name: str, role: OperatorRole, quantisation: Quantization.Quantified,
) -> OperatorRole:
    '''`role` followed by the quantisation the weight is read at, the quantisation
    the module holds it in where that is another, and the MXFP4 of the first
    checkpoint for the two projections of the routed experts.'''
    sentences = [role.role, text.WEIGHT_QUANTISATION_SENTENCE.format(
        quantisation=Quantization.describe_quantisation(quantisation))]
    if name in MODULE_QUANTISATIONS:
        sentences.append(text.FILE_QUANTISATION_SENTENCE.format(
            quantisation=Quantization.describe_quantisation(
                MODULE_QUANTISATIONS[name])))
    if name in map(operator_explanations.table_key,
                   WEIGHTS_IN_MXFP4_IN_THE_FIRST_CHECKPOINT):
        sentences.append(text.MXFP4_FILE_SENTENCE)
    return dataclasses.replace(role, role=' '.join(sentences))


def quantised_operator_roles() -> dict[str, OperatorRole]:
    '''The roles of `operator_explanations` and of the embedding table, with the
    quantisation of each weight written into the sentence shown by the inspection box
    over that weight.'''
    roles = {**operator_explanations.OPERATOR_ROLES, **EMBEDDING_TABLE_ROLES}
    return {
        name: (role_with_its_quantisation(name, role, WEIGHT_QUANTISATIONS[name])
               if name in WEIGHT_QUANTISATIONS else role)
        for name, role in roles.items()}


def with_quantised_explanation_tables(
    settings: notebook_diagrams.DiagramSettings,
) -> notebook_diagrams.DiagramSettings:
    '''`settings` with the tables of `operator_explanations`, the row of a cast, and
    the roles carrying the quantisation of each weight.'''
    return dataclasses.replace(
        operator_explanations.with_explanation_tables(settings),
        operator_explanations=QUANTISED_OPERATOR_EXPLANATIONS,
        operator_roles=quantised_operator_roles())


def unquantised_weaves(model: cat.Morphism = ergo_quantised) -> fd.Prod[cat.Weave]:
    '''Every wire of `model` holding a number and carrying no quantisation, which is
    none.'''
    return quantise_model.unquantised_weaves(model)


def operators_without_a_rule() -> fd.Prod[type[cat.Operator]]:
    '''Every operator class of the model given no rule by the registry, which is
    none.'''
    return quantise_model.leaves_without_a_rule(whole_model.ergo)


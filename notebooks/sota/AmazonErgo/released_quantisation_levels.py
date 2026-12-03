# Claude Fable 5.2, effort low.
'''The three quantisation levels of Amazon Ergo, one for each released checkpoint, and
the model quantised under each.

Amazon publishes the model three times: `Amazon-FMR/Ergo-bf16`, `Amazon-FMR/Ergo-mxfp8`
and `Amazon-FMR/Ergo`, which holds MXFP4. `CHECKPOINTS` states them in that order, and
`LEVELS` is the tuple of their `QuantisationLevel`s, which every later step reads. A
module asks for a form of the model with `forms_at(level.identifier)` and never names
a format itself, so a fourth checkpoint is one more entry of `CHECKPOINTS`.

The three checkpoints differ in two tensors of each of the 63 layers holding a
mixture of experts: the up projection and the down projection of the 256 routed
experts. The cookbook of SGLang says that every other tensor stays in its native
format, and the headers of the three checkpoints agree, which
`validate_quantised_amazon_ergo.py` checks from the three files of tensor formats
beside this module. The BF16 level is `quantised_whole_model.RELEASED_POLICY`, the
checkpoint as `modeling_ergo.py` of `transformers` runs it. The other two levels are
that policy with the two projections read in the format of their checkpoint, written
by `quantisation_levels.with_weights_held_in`.

The MXFP8 checkpoint stores each projection as E4M3 values with one scale byte for
every 32 values along the input of the projection, and its configuration names the
activation scheme `dynamic` and the weight block `[1, 32]`. The MXFP4 checkpoint
stores two E2M1 values in a byte with the same scales, and its configuration names
the method alone. The headers of all 65 shards of each checkpoint give those formats,
and the cookbook of SGLang and the recipe of vLLM both state them, the recipe as
"MXFP4 routed experts (1x32, UE8M0), everything else BF16, FP32 embedding and LM
head".

Both block-scaled levels round the operand of each projection to MXFP8, so a cast
from BF16 to MXFP8 stands in front of each. The operand format is read from DeepGEMM,
which the cookbook of SGLang names as its default kernel for the routed experts and
the recipe of vLLM uses in every setting on Blackwell hardware. The fused kernel of
its public repository takes FP8 operands with FP8 or FP4 weights, each as a pair of
values and scales, and writes BF16.

Three parts of the two levels remain assumptions. The public DeepGEMM holds no kernel
for the activation and the per-expert normalisation of this model, and each runtime
builds its own, which was not read. The group of operand values sharing a scale is
taken as 32, the default of the public kernel. Each projection returns BF16 here, and
the fused kernel may hand the result of the up projection to the down projection in
E4M3 with no BF16 value between them. Other kernels named by the runtimes for some
hardware may read BF16 operands.

Every quantisation outside the two projections and their operands is the one
`transformers` computes for the BF16 checkpoint, and `transformers` at the pinned
commit runs neither of the other two checkpoints. The runtimes serving them round
elsewhere as well: the recipe of vLLM holds the cache of the full attention layers
in FP8 in most of its settings and runs the output head in FP32. The two block-scaled
levels are therefore the stored formats of their checkpoints, with the operand
rounding of DeepGEMM, on the arithmetic of the reference, and no runtime was checked
against them.
'''
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from dataclasses import dataclass

import data_structure.Category as cat
import quantization.data_structure.Quantization as Quantization
import quantization.processing.quantisation_levels as quantisation_levels
import quantization.processing.quantise_model as quantise_model
from websocket_transfer.auxiliary_information import OperatorRole

import notebooks.display.notebook_diagrams as notebook_diagrams
import notebooks.sota.AmazonErgo.derive_cached_amazon_ergo as derive_cached_amazon_ergo
import notebooks.sota.AmazonErgo.operator_explanations as operator_explanations
import notebooks.sota.AmazonErgo.quantised_whole_model as quantised_whole_model
import notebooks.sota.AmazonErgo.reference_links as reference_links
import notebooks.sota.AmazonErgo.slide_causal_reads as slide_causal_reads
import notebooks.sota.AmazonErgo.whole_model as whole_model
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

BF16 = Quantization.BF16
MXFP8 = Quantization.MXFP8
MXFP4 = Quantization.MXFP4

EXPERT_PROJECTION_NAMES: tuple[str, str] = ('W^{U}', 'W^{D}')
'''The up projection and the down projection of the routed experts, the two weights
the three checkpoints store in three formats.'''
EXPERT_PROJECTION_KEYS: tuple[str, ...] = tuple(
    map(operator_explanations.table_key, EXPERT_PROJECTION_NAMES))


@dataclass(frozen=True)
class ReleasedCheckpoint:
    '''One released checkpoint and the level it is drawn at. `expert_weights` is the
    format of the two projections of the routed experts, and `expert_operands` the
    format the operand of each is read at. `tensor_formats_file` names the file
    beside this module recording the datatype of every tensor of the checkpoint, and
    `configuration` links the lines of its `config.json` naming its quantisation.'''
    level: quantisation_levels.QuantisationLevel
    repository: str
    expert_weights: Quantization.Quantified
    expert_operands: Quantization.Quantified
    tensor_formats_file: str
    configuration: cat.CodeReference


def level_with_expert_projections_in(
    identifier: str, title: str, source: str,
    weights: Quantization.Quantified, operands: Quantization.Quantified,
) -> quantisation_levels.QuantisationLevel:
    '''The level of a checkpoint storing the two projections of the routed experts
    in `weights`, with the operand of each read at `operands`.'''
    return quantisation_levels.QuantisationLevel(
        identifier=identifier, title=title, source=source,
        policy=quantisation_levels.with_weights_held_in(
            quantised_whole_model.RELEASED_POLICY,
            {key: weights for key in EXPERT_PROJECTION_KEYS},
            rounded_operands=operands))


BF16_CHECKPOINT = ReleasedCheckpoint(
    level=quantisation_levels.QuantisationLevel(
        identifier='bf16', title='BF16',
        source='transformers runs the checkpoint Amazon-FMR/Ergo-bf16',
        policy=quantised_whole_model.RELEASED_POLICY),
    repository=reference_links.BF16_CHECKPOINT_REPOSITORY,
    expert_weights=BF16, expert_operands=BF16,
    tensor_formats_file='bf16_checkpoint_tensor_formats.json',
    configuration=reference_links.bf16_checkpoint_lines('config.json', 35))

MXFP8_CHECKPOINT = ReleasedCheckpoint(
    level=level_with_expert_projections_in(
        'mxfp8', 'MXFP8',
        'the checkpoint Amazon-FMR/Ergo-mxfp8 stores the routed experts, on the '
        'arithmetic of the reference',
        weights=MXFP8, operands=MXFP8),
    repository=reference_links.MXFP8_CHECKPOINT_REPOSITORY,
    expert_weights=MXFP8, expert_operands=MXFP8,
    tensor_formats_file='mxfp8_checkpoint_tensor_formats.json',
    configuration=reference_links.mxfp8_checkpoint_lines('config.json', 30, 37))

MXFP4_CHECKPOINT = ReleasedCheckpoint(
    level=level_with_expert_projections_in(
        'mxfp4', 'MXFP4',
        'the checkpoint Amazon-FMR/Ergo stores the routed experts, on the arithmetic '
        'of the reference',
        weights=MXFP4, operands=MXFP8),
    repository=reference_links.CHECKPOINT_REPOSITORY,
    expert_weights=MXFP4, expert_operands=MXFP8,
    tensor_formats_file='checkpoint_tensor_formats.json',
    configuration=reference_links.checkpoint_lines('config.json', 30, 32))

CHECKPOINTS: tuple[ReleasedCheckpoint, ...] = (
    BF16_CHECKPOINT, MXFP8_CHECKPOINT, MXFP4_CHECKPOINT)
LEVELS: tuple[quantisation_levels.QuantisationLevel, ...] = tuple(
    checkpoint.level for checkpoint in CHECKPOINTS)
quantisation_levels.check_levels(LEVELS)


def checkpoint_at(identifier: str) -> ReleasedCheckpoint:
    level = quantisation_levels.level_identified(LEVELS, identifier)
    return CHECKPOINTS[LEVELS.index(level)]


@dataclass(frozen=True)
class QuantisedForms:
    '''The three forms of the model at one level: the model as built with the
    quantisations of its weights, the model in the CausalSlide, which a figure draws,
    and the pass over new tokens.'''
    whole: quantise_model.QuantisedModel
    slid: cat.Morphism
    cached: cat.Morphism


@functools.cache
def forms_at(identifier: str) -> QuantisedForms:
    '''The forms of the model at the level identified by `identifier`. The forms of
    the BF16 level are the terms of `quantised_whole_model`.'''
    level = quantisation_levels.level_identified(LEVELS, identifier)
    if level is BF16_CHECKPOINT.level:
        return QuantisedForms(
            whole=quantised_whole_model.QUANTISED,
            slid=quantised_whole_model.ergo_quantised_slid,
            cached=quantised_whole_model.cached_ergo_quantised)
    return QuantisedForms(
        whole=quantisation_levels.quantise_at_level(whole_model.ergo, level),
        slid=quantisation_levels.quantise_at_level(
            slide_causal_reads.ergo_slid, level).morphism,
        cached=quantisation_levels.quantise_at_level(
            derive_cached_amazon_ergo.cached_ergo, level).morphism)


def cast_counts_at(identifier: str) -> Mapping[tuple[str, str], int]:
    '''How many casts of the model at a level read each pair of formats, counted as
    written operations.'''
    return quantise_model.cast_counts(forms_at(identifier).whole.morphism)


def role_at(
    checkpoint: ReleasedCheckpoint, name: str, role: OperatorRole,
    quantisation: Quantization.Quantified,
) -> OperatorRole:
    '''`role` followed by the quantisation of the weight at the level of
    `checkpoint`. A projection of the routed experts stored by the checkpoint in a
    block-scaled format names the checkpoint. Every other weight carries the sentence
    of the BF16 level, because the three checkpoints store it in one format.'''
    if checkpoint is BF16_CHECKPOINT or name not in EXPERT_PROJECTION_KEYS:
        return quantised_whole_model.role_with_its_quantisation(
            name, role, quantisation)
    return dataclasses.replace(role, role=' '.join((
        role.role, text.CHECKPOINT_WEIGHT_SENTENCE.format(
            repository=checkpoint.repository,
            quantisation=Quantization.describe_quantisation(quantisation)))))


def operator_roles_at(identifier: str) -> dict[str, OperatorRole]:
    '''The roles of `operator_explanations` and of the embedding table, with the
    quantisation of each weight at a level written into the sentence shown by the
    inspection box over that weight.'''
    checkpoint = checkpoint_at(identifier)
    quantisations = forms_at(identifier).whole.weight_quantisations
    roles = {**operator_explanations.OPERATOR_ROLES,
             **quantised_whole_model.EMBEDDING_TABLE_ROLES}
    return {name: (role_at(checkpoint, name, role, quantisations[name])
                   if name in quantisations else role)
            for name, role in roles.items()}


def with_explanation_tables_at(
    settings: notebook_diagrams.DiagramSettings, identifier: str,
) -> notebook_diagrams.DiagramSettings:
    '''`settings` with the tables of `operator_explanations`, the row of a cast, and
    the roles carrying the quantisation of each weight at a level.'''
    return dataclasses.replace(
        quantised_whole_model.with_quantised_explanation_tables(settings),
        operator_roles=operator_roles_at(identifier))


LEVEL_TABLE_HEADER: tuple[str, str] = (
    '| level | checkpoint | projections of the routed experts | operand of each '
    'projection | read from |',
    '|---|---|---|---|---|')

DEEPGEMM_OPERANDS = 'the FP8 operands of the fused kernel of ' + (
    quantised_whole_model.linked(reference_links.deepgemm_lines('README.md', 116, 131)))

OPERAND_SOURCES: dict[str, str] = {
    BF16_CHECKPOINT.level.identifier: quantised_whole_model.linked(
        reference_links.modeling_lines(337), reference_links.modeling_lines(479)),
    MXFP8_CHECKPOINT.level.identifier: (
        DEEPGEMM_OPERANDS + ', and the activation scheme `dynamic` of '
        + quantised_whole_model.linked(MXFP8_CHECKPOINT.configuration)),
    MXFP4_CHECKPOINT.level.identifier: DEEPGEMM_OPERANDS,
}
'''The place each level reads the format of the operand of an expert projection
from.'''


def level_table() -> str:
    '''The markdown table of the three levels, one row for each, for a notebook
    cell.'''
    rows = tuple(
        f'| {checkpoint.level.title} | `{checkpoint.repository}` | '
        f'{Quantization.describe_quantisation(checkpoint.expert_weights)} | '
        f'{Quantization.format_name(checkpoint.expert_operands)}, '
        f'{OPERAND_SOURCES[checkpoint.level.identifier]} | '
        f'{quantised_whole_model.linked(checkpoint.configuration, reference_links.sglang_cookbook_lines(195))} |'  # noqa: E501
        for checkpoint in CHECKPOINTS)
    return '\n'.join((*LEVEL_TABLE_HEADER, *rows))


CAST_TABLE_HEADER: tuple[str, ...] = (
    '| read | written | ' + ' | '.join(level.title for level in LEVELS) + ' |',
    '|---|---|' + '---|' * len(LEVELS))


def cast_table() -> str:
    '''The markdown table of the casts written by the model at each level, one row
    for each pair of formats, for a notebook cell.'''
    counts = {level.identifier: cast_counts_at(level.identifier) for level in LEVELS}
    pairs = sorted({pair for by_pair in counts.values() for pair in by_pair})
    rows = tuple(
        f'| {read} | {written} | '
        + ' | '.join(str(counts[level.identifier].get((read, written), 0))
                     for level in LEVELS) + ' |'
        for read, written in pairs)
    return '\n'.join((*CAST_TABLE_HEADER, *rows))

# Claude Opus 5.5 (1M context), effort 40.
'''The forms, the counts and the bytes that `SurveyingLinearAttention.ipynb` draws and
tabulates and that `validate_surveying_linear_attention.py` checks, computed once here
so that the notebook and its validator read the same numbers.

The counts use the delta attention sizes of Kimi K3, 96 heads of 128 key channels and
128 value channels, read from `notebooks/sota/KimiK3/whole_model.RELEASED_SIZES`. The
bytes of one layer of Kimi K3 follow the widths vLLM holds them in: the state in FP32,
the inputs of the short convolutions and the latent in BF16. Standard multi-head
attention with the same 96 heads of 128 keeps a key and a value per head and token in
BF16, and is the reference every table compares against.
'''
from __future__ import annotations

import enum
import functools
from collections.abc import Sequence
from dataclasses import dataclass

import advanced_axis_dynamics.algebra.absorb_linear_maps as absorb_linear_maps
import caching.algebra.absorb_into_the_queries as absorb_into_the_queries
import data_structure.Category as cat
import data_structure.Operators as ops
import term_utilities.term_utilities as tutil
import torch

import linear_attention.algebra.count_operations_of_a_form as count_operations_of_a_form
import linear_attention.algebra.express_parallel_form as express_parallel_form
import linear_attention.algebra.express_recurrent_form as express_recurrent_form
import linear_attention.algebra.loop_the_pass_over_chunks as loop_the_pass_over_chunks
from linear_attention.algebra.recurrence_variants import (
    GATED_LINEAR_ATTENTION, RecurrenceVariant, StateWrite)

import notebooks.linear_attention.express_attention_cores as express_attention_cores
import notebooks.linear_attention.run_recurrences_in_torch as run_recurrences_in_torch
import notebooks.sota.KimiK3.whole_model as kimi_whole_model
from notebooks.linear_attention.declared_axes import (
    AXES, PASS_AXES, chunked_tokens, chunks, heads, kept_token, key_channels,
    key_tokens, new_slots, new_tokens, slots, value_channels)

KIMI_K3_SIZES = kimi_whole_model.RELEASED_SIZES
HEAD_SIZES = {'h': KIMI_K3_SIZES['j'], 'k': KIMI_K3_SIZES['d'],
              'd': KIMI_K3_SIZES['z']}
CHUNK_LENGTH = 64
BOX_NAMES = {
    '\\text{Cumulative Log-Decay}': 'Decays',
    '\\text{Earlier Tokens through the State}': 'Earlier',
    '\\text{State after the Pass}': 'Update',
    '\\text{Every Token Reads the Earlier Tokens}': 'Within',
}
'''The name of the box each titled block of `express_parallel_form` is drawn as.'''
BF16_BYTES = 2
FP32_BYTES = 4
SOFTMAX_ATTENTION = 'causal softmax attention'
ONE_TOKEN_AT_A_TIME = 'one token at a time'
EVERY_TOKEN_AT_ONCE = 'every token at once'
CHUNKS_WITH_THE_DECAY_BETWEEN_TOKENS = 'chunks of 64, decay between tokens'
CHUNKS_WITH_THE_DECAY_SPLIT = 'chunks of 64, decay split'


def sizes_at(token_count: int) -> dict[str, int]:
    return {**HEAD_SIZES, 'x': token_count}


@functools.cache
def softmax_core() -> cat.Block:
    return express_attention_cores.causal_softmax_attention(AXES, slots)


@functools.cache
def unmasked_scores_first() -> cat.Morphism:
    return express_attention_cores.unmasked_attention_scores_first(AXES, key_tokens)


@functools.cache
def unmasked_softmax() -> cat.Morphism:
    return express_attention_cores.unmasked_softmax_attention(AXES, key_tokens)


def sums_keys_with_values_first(term: object) -> bool:
    '''Whether a contraction of `term` returns one key-by-value matrix per head.'''
    return any(tuple(node.cod()[0].shape()) == (heads, key_channels, value_channels)
               for node in tutil.type_search(cat.Broadcasted, term)
               if isinstance(node.operator, ops.Einops))


def reordered_at(term: cat.Morphism, token_count: int) -> cat.Morphism:
    '''`term` in the order `absorb_linear_maps` chooses at `token_count` tokens.'''
    return absorb_linear_maps.absorb_linear_maps(
        term, absorb_into_the_queries.bindings_by_name(term, sizes_at(token_count)))


@functools.cache
def first_token_count_summing_keys_first() -> int:
    '''The fewest tokens at which `absorb_linear_maps` sums the keys with the values
    before the queries meet them.'''
    return next(count for count in range(2, 1025)
                if sums_keys_with_values_first(reordered_at(unmasked_scores_first(),
                                                            count)))


@functools.cache
def keys_and_values_first() -> cat.Morphism:
    return reordered_at(unmasked_scores_first(), 4096)


class UnmaskedForm(enum.Enum):
    SOFTMAX = 'softmax attention'
    SCORES_FIRST = 'no softmax, scores first'
    KEYS_AND_VALUES_FIRST = 'no softmax, keys and values first'


def unmasked_operations(token_count: int) -> dict[UnmaskedForm, int]:
    '''The operations of attention with no mask over `token_count` tokens in each of
    its forms.'''
    sizes = sizes_at(token_count)
    return {
        UnmaskedForm.SOFTMAX: count_operations_of_a_form.cost_of_a_form(
            unmasked_softmax(), sizes).total_operations(),
        UnmaskedForm.SCORES_FIRST: count_operations_of_a_form.cost_of_a_form(
            unmasked_scores_first(), sizes).total_operations(),
        UnmaskedForm.KEYS_AND_VALUES_FIRST: count_operations_of_a_form.cost_of_a_form(
            keys_and_values_first(), sizes).total_operations()}


@dataclass(frozen=True)
class LayerBytes:
    '''The bytes one layer of Kimi K3 keeps between passes: a layer of standard
    multi-head attention with its 96 heads of 128 and a layer of latent attention per
    token, and a layer of delta attention whatever the number of tokens.'''
    multi_head_per_token: int
    latent_per_token: int
    delta_layer: int

    def latent_keeps_more_from(self) -> int:
        return self.delta_layer // self.latent_per_token + 1

    def multi_head_keeps_more_from(self) -> int:
        return self.delta_layer // self.multi_head_per_token + 1


def kimi_k3_layer_bytes() -> LayerBytes:
    sizes = KIMI_K3_SIZES
    state = FP32_BYTES * sizes['j'] * sizes['d'] * sizes['z']
    convolutions = BF16_BYTES * 3 * sizes['j'] * sizes['d'] * (sizes['w'] - 1)
    return LayerBytes(
        multi_head_per_token=BF16_BYTES * 2 * sizes['h'] * sizes['n'],
        latent_per_token=BF16_BYTES * (sizes['c'] + sizes['p']),
        delta_layer=state + convolutions)


class KimiK3Layout(enum.Enum):
    '''The layers of Kimi K3 as released, and three layouts of the same 93 layers.'''
    AS_RELEASED = 'Kimi K3 as released'
    EVERY_LAYER_MULTI_HEAD = 'every layer multi-head attention'
    EVERY_LAYER_LATENT = 'every layer latent attention'
    EVERY_LAYER_DELTA = 'every layer delta attention'


KIMI_K3_LATENT_LAYERS = 24
KIMI_K3_DELTA_LAYERS = 69
KIMI_K3_LAYERS = KIMI_K3_LATENT_LAYERS + KIMI_K3_DELTA_LAYERS


def bytes_kept_by_kimi_k3(layout: KimiK3Layout, token_count: int) -> int:
    layer = kimi_k3_layer_bytes()
    match layout:
        case KimiK3Layout.AS_RELEASED:
            return (KIMI_K3_LATENT_LAYERS * layer.latent_per_token * token_count
                    + KIMI_K3_DELTA_LAYERS * layer.delta_layer)
        case KimiK3Layout.EVERY_LAYER_MULTI_HEAD:
            return KIMI_K3_LAYERS * layer.multi_head_per_token * token_count
        case KimiK3Layout.EVERY_LAYER_LATENT:
            return KIMI_K3_LAYERS * layer.latent_per_token * token_count
    return KIMI_K3_LAYERS * layer.delta_layer


@functools.cache
def gated_linear_attention_forms() -> dict[str, cat.Morphism]:
    '''One layer of gated linear attention in each form the cost table compares.'''
    split = express_parallel_form.DecayInTheScores.SPLIT_INTO_FACTORS
    return {
        ONE_TOKEN_AT_A_TIME: express_recurrent_form.recurrent_form(
            GATED_LINEAR_ATTENTION, AXES),
        EVERY_TOKEN_AT_ONCE: express_parallel_form.parallel_form(
            GATED_LINEAR_ATTENTION, AXES, slots),
        CHUNKS_WITH_THE_DECAY_BETWEEN_TOKENS: chunkwise_of_the_parallel_pass(
            GATED_LINEAR_ATTENTION, express_parallel_form.DecayInTheScores
            .BETWEEN_THE_TOKENS),
        CHUNKS_WITH_THE_DECAY_SPLIT: chunkwise_of_the_parallel_pass(
            GATED_LINEAR_ATTENTION, split)}


def chunkwise_of_the_parallel_pass(
    variant: RecurrenceVariant,
    decay_in_the_scores: express_parallel_form.DecayInTheScores,
) -> cat.Block:
    return loop_the_pass_over_chunks.chunkwise_form(
        express_parallel_form.parallel_pass_carrying_the_state(
            variant, PASS_AXES, new_slots, kept_token, decay_in_the_scores),
        new_tokens, chunks, chunked_tokens,
        f'\\text{{{variant.name}, Chunk by Chunk}}')


def chunkwise_of_the_recurrent_pass(variant: RecurrenceVariant) -> cat.Block:
    return loop_the_pass_over_chunks.chunkwise_form(
        express_recurrent_form.recurrent_pass_carrying_the_state(
            variant, PASS_AXES, kept_token),
        new_tokens, chunks, chunked_tokens,
        f'\\text{{{variant.name}, Chunk by Chunk}}')


def form_costs(token_count: int) -> dict[str, count_operations_of_a_form.FormCost]:
    '''The operations and the steps in sequence of causal softmax attention and of one
    layer of gated linear attention in each form, at `token_count` tokens.'''
    sizes = {**sizes_at(token_count), 'c': token_count // CHUNK_LENGTH,
             'xnew': CHUNK_LENGTH}
    costs = {SOFTMAX_ATTENTION: count_operations_of_a_form.cost_of_a_form(
        softmax_core(), sizes)}
    for label, form in gated_linear_attention_forms().items():
        costs[label] = count_operations_of_a_form.cost_of_a_form(form, sizes)
    return costs


RECALL_PAIR_COUNTS = (4, 8, 16, 32, 64, 128, 256, 512)
RECALL_KEY_WIDTH = 64


type RecallErrorsByWrite = dict[
    StateWrite, tuple[run_recurrences_in_torch.RecallErrors, ...]]


@functools.cache
def recall_errors() -> RecallErrorsByWrite:
    '''The errors of the recall experiment for both writes, one draw per count.'''
    return {write: tuple(run_recurrences_in_torch.recall_errors(
                write, count, RECALL_KEY_WIDTH, RECALL_KEY_WIDTH,
                torch.Generator().manual_seed(count))
            for count in RECALL_PAIR_COUNTS)
            for write in (StateWrite.ADDITIVE, StateWrite.DELTA)}


def context_lengths() -> Sequence[int]:
    return [2 ** power for power in range(10, 21)]

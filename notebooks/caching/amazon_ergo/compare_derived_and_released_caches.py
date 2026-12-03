# Claude Fable 5.2, effort low.
'''The caches derived for Amazon Ergo beside the caches of its reference
implementation.

`caching.algebra.derive_cached_pass` carries the read of the new tokens back through a
model and puts a `Caching` on every array read at an earlier token. The arrays it
caches depend on the form of the model it is given and on the operators it may compute
over the cache, and `DERIVATIONS` holds three:

    AS_BUILT            the model with its causal reads on the keys and the values,
                        and no operator computed over the cache
    ROTATED_AT_THE_READ the same model, with the rotary box computed over the cache
    CAUSAL_SLIDE        the model with every causal read moved back to the copy of
                        the normalised hidden state

The reference is `ErgoAttention.forward` of `transformers`, which hands its keys and
its values to `cache.update`, and the cache layers of `cache_utils.py`.
`RELEASED_CACHES` states what each layer type stores, written by hand from the lines
each entry cites, with its sizes read from the configuration of the checkpoint.

`tokens_read_through_the_released_cache` and `tokens_read_through_the_derived_cache`
follow a run of passes token by token. The first restates the slicing of
`DynamicSlidingWindowLayer.update` and the mask of the window. The second restates the
axis `K + x` of a `Caching` and the view named Window, with the number of kept tokens
and the number of window slots read from the derived pass. Neither evaluates a tensor.
'''
from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import advanced_axis_dynamics.data_structure.AffineGuards as AffineGuards
import caching.algebra.cache_contents as cache_contents
import caching.algebra.derive_cached_pass as derive_cached_pass
import caching.data_structure.Caching as Caching
import data_structure.Category as cat
import data_structure.Operators as ops
import data_structure.Term as fd
import quantization.data_structure.Quantization as Quantization
import quantization.processing.quantise_model as quantise_model
import quantization.registries.operator_quantisations as operator_quantisations

import notebooks.sota.AmazonErgo.attention_modes as attention_modes
import notebooks.sota.AmazonErgo.derive_cached_amazon_ergo as derive_cached_amazon_ergo
import notebooks.sota.AmazonErgo.quantised_whole_model as quantised_whole_model
import notebooks.sota.AmazonErgo.rotary_embedding as rotary_embedding
import notebooks.sota.AmazonErgo.slide_causal_reads as slide_causal_reads
import notebooks.sota.AmazonErgo.whole_model as whole_model
from notebooks.sota.AmazonErgo.declared_axes import x
from notebooks.sota.AmazonErgo.reference_links import library_lines, modeling_lines

RELEASED_CONFIG: dict[str, object] = json.loads(
    (pathlib.Path(__file__).resolve().parents[2]
     / 'sota/AmazonErgo/released_bf16_config.json').read_text(encoding='utf-8'))
'''The `config.json` of `Amazon-FMR/Ergo-bf16` at the commit `173c7520f36a`.'''

BITS_IN_A_BYTE = 8


class ClaimDoesNotHold(AssertionError):
    '''A claim of the notebook that the comparison does not meet.'''


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise ClaimDoesNotHold(claim)


class AttentionMode(Enum):
    '''The two layer types of the reference, each with the box of the expression that
    states it.'''
    SLIDING = 'sliding_attention'
    FULL = 'full_attention'

    def box(self) -> str:
        return {AttentionMode.SLIDING: attention_modes.WINDOW_BOX,
                AttentionMode.FULL: attention_modes.FULL_BOX}[self]


class CachedArray(Enum):
    KEYS = 'keys'
    VALUES = 'values'
    HIDDEN_STATE = 'normalised hidden state'


class Derivation(Enum):
    AS_BUILT = 'as built'
    ROTATED_AT_THE_READ = 'rotation computed over the cache'
    CAUSAL_SLIDE = 'CausalSlide'


@dataclass(frozen=True)
class CacheOfALayer:
    '''One array a layer keeps between passes: the mode of the layer, the array, the
    last operation applied to it before it is stored, the number of values stored for
    one token, the number of earlier tokens kept, `None` for every one, and the number
    of bits holding one value.'''
    mode: AttentionMode
    array: CachedArray
    stored_after: str
    values_per_token: int
    earlier_tokens_kept: int | None
    bits_per_value: int

    def bytes_per_token(self) -> int:
        return self.values_per_token * self.bits_per_value // BITS_IN_A_BYTE


def layers_of(mode: AttentionMode) -> int:
    '''The number of layers of `mode` in the released plan, in which layer `i` attends
    fully where `i + 1` is a multiple of `global_attention_every_n_layers`.'''
    every = RELEASED_CONFIG['global_attention_every_n_layers']
    full = sum(1 for layer in range(RELEASED_CONFIG['num_hidden_layers'])
               if (layer + 1) % every == 0)
    return full if mode is AttentionMode.FULL else (
        RELEASED_CONFIG['num_hidden_layers'] - full)


RELEASED_KEY_STEPS = {AttentionMode.SLIDING: 'Rot', AttentionMode.FULL: 'RMSNorm'}
'''The last step `ErgoAttention.forward` applies to its keys before `cache.update`:
the rotary embedding in a sliding window layer, and `k_norm` in a full attention
layer, which is handed no table of turns. The steps are named as the expression names
their operators.'''

RELEASED_VALUE_STEP = 'W^{V}'
'''The values are the rows of `qkv_proj` cut by `split`, with no step after.'''


def released_caches() -> tuple[CacheOfALayer, ...]:
    '''What the reference stores for each layer type. `ErgoAttention.forward` hands
    `cache.update` the keys and the values over `num_key_value_heads` heads of
    `head_dim` channels, in the BF16 of the branch. A `DynamicLayer` concatenates
    them onto every token it holds, and a `DynamicSlidingWindowLayer` keeps the last
    `sliding_window - 1` tokens.'''
    per_token = (RELEASED_CONFIG['num_key_value_heads'] * RELEASED_CONFIG['head_dim'])
    window = RELEASED_CONFIG['local_attention_window']
    bits = operator_quantisations.bits(Quantization.BF16)
    kept = {AttentionMode.SLIDING: window - 1, AttentionMode.FULL: None}
    return tuple(
        CacheOfALayer(mode=mode, array=array, stored_after=step,
                      values_per_token=per_token, earlier_tokens_kept=kept[mode],
                      bits_per_value=bits)
        for mode in AttentionMode
        for array, step in ((CachedArray.KEYS, RELEASED_KEY_STEPS[mode]),
                            (CachedArray.VALUES, RELEASED_VALUE_STEP)))


RELEASED_CACHE_REFERENCES: tuple[cat.CodeReference, ...] = (
    modeling_lines(232, 243), modeling_lines(251, 252),
    library_lines('cache_utils.py', 104, 166), library_lines('cache_utils.py', 196, 247),
    library_lines('cache_utils.py', 1527), library_lines('masking_utils.py', 90, 99))
'''The projection, the normalisation and the rotation of the keys, the call of
`cache.update`, the cache layer keeping every token, the cache layer of a sliding
window, the line giving that layer to `sliding_attention`, and the window laid over
the causal mask.'''


def derived_passes() -> dict[Derivation, derive_cached_pass.CachedPass]:
    '''The pass over new tokens under each of the three derivations.'''
    earlier, new = (derive_cached_amazon_ergo.OLD_TOKENS,
                    derive_cached_amazon_ergo.NEW_TOKENS)
    return {
        Derivation.AS_BUILT: derive_cached_amazon_ergo.DERIVED,
        Derivation.ROTATED_AT_THE_READ: derive_cached_pass.derive_cached_pass(
            whole_model.ergo, x, earlier, new,
            frozenset({rotary_embedding.ROTATE_CHANNELS.operator})),
        Derivation.CAUSAL_SLIDE: derive_cached_pass.derive_cached_pass(
            slide_causal_reads.ergo_slid, x, earlier, new, frozenset()),
    }


DERIVED_PASSES = derived_passes()


CACHE_NAME_PREFIX = 'c_{'
CACHE_NAME_SUFFIX = '}'


class CacheFollowsAnUnknownOperation(ValueError):
    '''A derived cache whose operand no rule of `array_cached_after` names.'''


def name_of_the_operation_before(cache: cache_contents.CacheNode) -> str:
    '''The name a derived cache carries after `c_`, which is the name of the operator
    whose result it stores, or a number for a cache standing after a copy.'''
    return cache_contents.cache_name(cache).removeprefix(CACHE_NAME_PREFIX).removesuffix(
        CACHE_NAME_SUFFIX)


HIDDEN_STATE_STEP = '\\text{copy}'
'''What a table prints for a cache standing after the copy of the normalised hidden
state, which the derivation names with a number.'''


def step_stored_after(cache: cache_contents.CacheNode) -> str:
    operation = name_of_the_operation_before(cache)
    return HIDDEN_STATE_STEP if operation.isdigit() else operation


def array_cached_after(operation: str) -> CachedArray:
    '''The array a derived cache holds, from the operation its name carries.'''
    if operation in RELEASED_KEY_STEPS.values():
        return CachedArray.KEYS
    if operation == RELEASED_VALUE_STEP:
        return CachedArray.VALUES
    if operation.isdigit():
        return CachedArray.HIDDEN_STATE
    raise CacheFollowsAnUnknownOperation(f'a cache follows {operation}')


def bits_of(cache: cache_contents.CacheNode) -> int:
    '''The bits holding one value of a cache of a quantised pass.'''
    return operator_quantisations.bits(
        Quantization.quantisation_of(cache.cod()[0].datatype))


def earlier_tokens_kept(cache: cache_contents.CacheNode,
                        derived: derive_cached_pass.CachedPass,
                        sizes: dict[str, int]) -> int | None:
    '''The number of earlier tokens `cache` keeps, or `None` where its cached axis is
    every earlier token followed by the new ones.'''
    cached_axis = cache.cod()[0].shape()[Caching.tokens_position(cache)]
    if cached_axis == derived.cached_tokens:
        return None
    return cache_contents.size_of(cached_axis.parts[0].local_size(), sizes)


def derived_caches(derivation: Derivation) -> tuple[CacheOfALayer, ...]:
    '''The caches one layer of each mode runs under `derivation`, read from the derived
    pass with the quantisations of `quantised_whole_model.RELEASED_POLICY` written
    onto it. Every layer of a mode runs the same caches, which
    `derive_cached_amazon_ergo.caches_by_mode` checks for the derivation as built.'''
    derived = DERIVED_PASSES[derivation]
    quantised = quantise_model.quantise_model(
        derived.expression, quantised_whole_model.RELEASED_POLICY).morphism
    sizes = whole_model.released_assigned_sizes(quantised)
    by_box = dict(cache_contents.caches_by_outermost_box(quantised))
    return tuple(
        CacheOfALayer(
            mode=mode,
            array=array_cached_after(name_of_the_operation_before(cache)),
            stored_after=step_stored_after(cache),
            values_per_token=cache_contents.entries_per_token(cache, sizes),
            earlier_tokens_kept=earlier_tokens_kept(cache, derived, sizes),
            bits_per_value=bits_of(cache))
        for mode in AttentionMode for cache in by_box[mode.box()])


def differences_from_the_reference(derivation: Derivation) -> tuple[str, ...]:
    '''One sentence for every cache of the reference that `derivation` does not hold
    as the reference holds it, and for every cache of `derivation` the reference does
    not hold.'''
    released, derived = set(released_caches()), set(derived_caches(derivation))
    return (
        *(f'the reference stores the {cache.array.value} of a {cache.mode.value} layer '
          f'after {cache.stored_after}, {cache.values_per_token} values per token at '
          f'{cache.bits_per_value} bits, and the derivation does not'
          for cache in sorted(released - derived, key=repr)),
        *(f'the derivation stores the {cache.array.value} of a {cache.mode.value} '
          f'layer after {cache.stored_after}, {cache.values_per_token} values per '
          f'token at {cache.bits_per_value} bits, and the reference does not'
          for cache in sorted(derived - released, key=repr)))


def operators_run_over_the_cache(derivation: Derivation) -> tuple[str, ...]:
    '''The operators a pass under `derivation` computes at every cached token, which a
    pass of the reference computes at the new tokens alone.'''
    return tuple(sorted(
        operator.name.to_bodies() if getattr(operator, 'name', None) is not None
        else type(operator).__name__
        for operator in DERIVED_PASSES[derivation].computed_over_the_cache))


def projections_run_at_every_slot(derivation: Derivation) -> tuple[str, ...]:
    '''The projections of a sliding window layer that read an array over the slots of
    the window under `derivation`. A pass computes such a projection once for every
    new query and every slot, where the reference computes it once for every new
    token.'''
    body = whole_model.part_named(
        attention_modes.WINDOW_BOX, DERIVED_PASSES[derivation].expression
    ).operator.block
    return tuple(sorted(
        node.operator.name.to_bodies()
        for node in _operations_outside_boxes(body)
        if isinstance(node.operator, ops.Linear)
        and any(isinstance(axis, AffineGuards.AffineSparseAxis)
                for array in node.dom() for axis in array.shape())))


def _operations_outside_boxes(term: object) -> tuple[cat.Broadcasted, ...]:
    match term:
        case cat.Broadcasted():
            return (term,)
        case cat.Composed(content=parts) | cat.ProductOfMorphisms(content=parts):
            return tuple(node for part in parts
                         for node in _operations_outside_boxes(part))
        case cat.Block(body=body):
            return _operations_outside_boxes(body)
    return ()


# ==========================================================================
# The memory of the caches.
# ==========================================================================
def bytes_held(caches: Sequence[CacheOfALayer], context_tokens: int) -> int:
    '''The bytes the caches of every layer hold once `context_tokens` tokens have been
    read, with each cache of a mode counted once per layer of that mode.'''
    return sum(
        layers_of(cache.mode) * cache.bytes_per_token()
        * (context_tokens if cache.earlier_tokens_kept is None
           else min(context_tokens, cache.earlier_tokens_kept))
        for cache in caches)


# ==========================================================================
# The tokens a query reads through a cache, pass by pass.
# ==========================================================================
def tokens_read_through_the_released_cache(
    pass_lengths: Sequence[int], window: int,
) -> list[frozenset[int]]:
    '''The tokens each query of a sliding window layer reads, in the order of the
    queries, over passes of `pass_lengths` new tokens. Each pass concatenates its
    tokens onto the tokens the layer holds, the attention reads the concatenation
    under the mask `q - window < k <= q`, and the layer then keeps the last
    `window - 1` tokens of the concatenation, as `DynamicSlidingWindowLayer.update`
    does.'''
    held: list[int] = []
    read: list[frozenset[int]] = []
    first_new_token = 0
    for length in pass_lengths:
        new = list(range(first_new_token, first_new_token + length))
        returned = held + new
        read.extend(frozenset(key for key in returned if query - window < key <= query)
                    for query in new)
        held = returned[len(returned) - min(len(returned), window - 1):]
        first_new_token += length
    return read


def tokens_read_through_the_derived_cache(
    pass_lengths: Sequence[int], kept: int, window_slots: int,
) -> list[frozenset[int]]:
    '''The tokens each query reads through a `Caching` on the axis `K + x` with
    `|K| = kept`, over the same passes. Position `i_K` of the kept part is the token
    `|K| - i_K` places before the first new token and holds nothing where that token
    stands before the start of the sequence. Token `i_x` of the pass stands at
    position `|K| + i_x`, and the view named Window reads position
    `|K| + i_x - i_w` for every slot `i_w`.'''
    read: list[frozenset[int]] = []
    first_new_token = 0
    for length in pass_lengths:
        tokens_at_positions = [
            token if token >= 0 else None
            for token in range(first_new_token - kept, first_new_token + length)]
        for new_index in range(length):
            positions = (kept + new_index - slot for slot in range(window_slots))
            read.append(frozenset(
                tokens_at_positions[position] for position in positions
                if position >= 0 and tokens_at_positions[position] is not None))
        first_new_token += length
    return read


def kept_tokens_of_the_derived_window() -> int:
    '''`|K|` of the pass derived from the model as built, at the released sizes.'''
    derived = DERIVED_PASSES[Derivation.AS_BUILT]
    kept, = derived.kept_tokens
    return cache_contents.size_of(
        kept.parts[0].local_size(), whole_model.released_assigned_sizes())


def window_slots_of_the_model() -> int:
    return whole_model.released_assigned_sizes()['w']


# ==========================================================================
# Tables for a notebook cell.
# ==========================================================================
def kept_in_words(kept: int | None) -> str:
    return 'every one' if kept is None else f'the last {kept}'


CACHE_TABLE_HEADER: tuple[str, str] = (
    '| layer type | array | stored after | values per token | quantisation | '
    'earlier tokens kept |', '|---|---|---|---|---|---|')


def cache_table(caches: Sequence[CacheOfALayer]) -> str:
    '''The markdown table of `caches`, one row per array of a layer type.'''
    return '\n'.join((*CACHE_TABLE_HEADER, *(
        f'| {cache.mode.value} | {cache.array.value} | ${cache.stored_after}$ | '
        f'{cache.values_per_token:,} | {cache.bits_per_value} bits | '
        f'{kept_in_words(cache.earlier_tokens_kept)} |' for cache in caches)))


MEMORY_TABLE_HEADER: tuple[str, str] = (
    '| caches | bytes per token of one sliding window layer | bytes per token of one '
    'full attention layer | gigabytes at {context:,} tokens | computed at earlier '
    'tokens in every pass |', '|---|---|---|---|---|')


def bytes_per_token_of_a_layer(caches: Sequence[CacheOfALayer],
                               mode: AttentionMode) -> int:
    return sum(cache.bytes_per_token() for cache in caches if cache.mode is mode)


def memory_table(context_tokens: int) -> str:
    '''The markdown table of the memory of the reference's caches and of each
    derivation's, at `context_tokens` tokens of context.'''
    rows: list[tuple[str, tuple[CacheOfALayer, ...], tuple[str, ...]]] = [
        ('the reference', released_caches(), ())]
    rows.extend(
        (f'derived, {derivation.value}', derived_caches(derivation),
         (*operators_run_over_the_cache(derivation),
          *projections_run_at_every_slot(derivation)))
        for derivation in Derivation)
    header, rule = MEMORY_TABLE_HEADER
    return '\n'.join((header.format(context=context_tokens), rule, *(
        f'| {name} | {bytes_per_token_of_a_layer(caches, AttentionMode.SLIDING):,} | '
        f'{bytes_per_token_of_a_layer(caches, AttentionMode.FULL):,} | '
        f'{bytes_held(caches, context_tokens) / 2 ** 30:.1f} | '
        f'{", ".join(f"${name}$" for name in again) or "nothing"} |'
        for name, caches, again in rows)))


def linked_references(references: fd.Prod[cat.CodeReference]) -> str:
    return ', '.join(f'[{reference.label}]({reference.url})' for reference in references)

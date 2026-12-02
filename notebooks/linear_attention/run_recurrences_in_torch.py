# Claude Opus 5.5 (1M context), effort 40.
'''The operands, the evaluations and the reference computations that
`SurveyingLinearAttention.ipynb` compares the morphisms of `linear_attention` against.

`random_operands` draws operands at small sizes in `torch.float64`. The keys of a
recurrence with a delta write are divided by their length, as Gated DeltaNet and Kimi
Delta Attention divide them, the strengths lie between zero and one, and the log-decays
lie between minus one and zero. `evaluate` and `run_in_passes` evaluate a morphism with
`notebooks/caching/mamba/evaluate_numerically.py`, carrying the caches from pass to
pass.

`recurrence_one_token_at_a_time` is the recurrence written directly in PyTorch, with no
morphism, in the order of `naive_recurrent_gla`, `naive_recurrent_gated_delta_rule` and
`naive_recurrent_kda` of `fla`: decay the state, write, read.

`delta_rule_over_chunks` computes a delta rule chunk by chunk through the UT transform,
the form `chunk_gated_delta_rule` and `chunk_kda` of `fla` compute in. Within a chunk
of `C` tokens starting from the state `S_0`, with `gamma_t` the decay from the start of
the chunk through token `t`, the corrections `u_t` the delta rule writes solve a lower
triangular system,

    u_t + beta_t sum_{j<t} ((k_t * gamma_t) . (k_j / gamma_j)) u_j
        = beta_t (v_t - S_0^T (k_t * gamma_t))

so `U = T diag(beta) (V - (K * Gamma) S_0)` with `T` the inverse of a unit lower
triangular matrix. The output and the state after the chunk follow from `U` by products
of matrices. `chunk_transition` writes the state after the chunk as `P S_0 + W`, where
`P` is the diagonal of the decay over the chunk minus a matrix of rank at most `C`.

`recall_errors` measures how well a state that has been written a number of key-value
pairs returns the value of each key, for the additive write and for the delta write.
'''
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

import data_structure.Category as cat
import linear_attention.algebra.loop_the_pass_over_chunks as loop_the_pass_over_chunks
from linear_attention.algebra.recurrence_variants import (
    RecurrenceAxes, RecurrenceVariant, StateDecay, StateWrite)

import notebooks.caching.mamba.evaluate_numerically as evaluate_numerically

DTYPE = torch.float64
Tensors = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class RecurrenceOperands:
    '''The operands of a recurrence over the tokens, each with the tokens first except a
    log-decay that is the same at every token.'''
    queries: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    strengths: torch.Tensor | None
    log_decays: torch.Tensor | None

    def in_order(self) -> Tensors:
        return tuple(operand for operand in (
            self.queries, self.keys, self.values, self.strengths, self.log_decays)
            if operand is not None)

    def tokens(self, start: int, stop: int) -> RecurrenceOperands:
        '''The operands of the tokens `start` to `stop - 1`.'''
        decays_per_token = self.log_decays is not None and self.log_decays.dim() > 1
        return RecurrenceOperands(
            queries=self.queries[start:stop], keys=self.keys[start:stop],
            values=self.values[start:stop],
            strengths=None if self.strengths is None else self.strengths[start:stop],
            log_decays=(self.log_decays[start:stop] if decays_per_token
                        else self.log_decays))

    def log_decays_per_key_channel(self) -> torch.Tensor:
        '''The log-decay of every token, head and key channel, zero where the
        recurrence has no decay.'''
        tokens, heads, key_width = self.keys.shape
        if self.log_decays is None:
            return torch.zeros(tokens, heads, key_width, dtype=DTYPE)
        match self.log_decays.dim():
            case 1:
                return self.log_decays.expand(tokens, key_width, heads).transpose(1, 2)
            case 2:
                return self.log_decays[:, :, None].expand(tokens, heads, key_width)
        return self.log_decays


def size_named(axis: cat.Axis, sizes: Mapping[str, int]) -> int:
    return sizes[axis.uid._name.to_bodies()]


def random_operands(variant: RecurrenceVariant, axes: RecurrenceAxes,
                    sizes: Mapping[str, int], generator: torch.Generator
                    ) -> RecurrenceOperands:
    tokens, heads, key_width, value_width = (
        size_named(axis, sizes) for axis in
        (axes.tokens, axes.heads, axes.key_channels, axes.value_channels))

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=DTYPE)

    keys = normal(tokens, heads, key_width)
    is_delta = variant.write is StateWrite.DELTA
    if is_delta:
        keys = torch.nn.functional.normalize(keys, dim=-1)
    log_decay_shapes = {
        StateDecay.CONSTANT_PER_HEAD: (heads,),
        StateDecay.PER_HEAD: (tokens, heads),
        StateDecay.PER_KEY_CHANNEL: (tokens, heads, key_width)}
    log_decays = (None if variant.decay is StateDecay.NONE else
                  -torch.rand(*log_decay_shapes[variant.decay], generator=generator,
                              dtype=DTYPE))
    return RecurrenceOperands(
        queries=normal(tokens, heads, key_width), keys=keys,
        values=normal(tokens, heads, value_width),
        strengths=(torch.sigmoid(normal(tokens, heads)) if is_delta else None),
        log_decays=log_decays)


def evaluate(morphism: cat.Morphism, operands: Tensors, sizes: Mapping[str, int]
             ) -> Tensors:
    return evaluate_numerically.evaluate_a_pass(
        morphism, operands, {}, sizes, evaluate_numerically.CachesBetweenPasses())


@dataclass(frozen=True)
class PassesRun:
    '''The outputs of every pass joined along the tokens, and the caches after the
    last pass.'''
    output: torch.Tensor
    caches: evaluate_numerically.CachesBetweenPasses


def run_in_passes(pass_over_new_tokens: cat.Morphism, operands: RecurrenceOperands,
                  pass_lengths: Sequence[int], sizes: Mapping[str, int],
                  new_tokens_name: str) -> PassesRun:
    '''`pass_over_new_tokens` run once per entry of `pass_lengths`, over that many of
    the tokens of `operands` in order, with the caches carried between the passes.'''
    caches = evaluate_numerically.CachesBetweenPasses()
    outputs: list[torch.Tensor] = []
    start = 0
    for length in pass_lengths:
        output, = evaluate_numerically.evaluate_a_pass(
            pass_over_new_tokens, operands.tokens(start, start + length).in_order(), {},
            {**sizes, new_tokens_name: length}, caches)
        outputs.append(output)
        start += length
    return PassesRun(output=torch.cat(outputs), caches=caches)


def recurrence_one_token_at_a_time(variant: RecurrenceVariant,
                                   operands: RecurrenceOperands) -> torch.Tensor:
    '''The output of every token, from the state decayed, written and read one token at
    a time.'''
    tokens, heads, key_width = operands.keys.shape
    value_width = operands.values.shape[-1]
    decays = operands.log_decays_per_key_channel().exp()
    state = torch.zeros(heads, key_width, value_width, dtype=DTYPE)
    outputs = []
    for token in range(tokens):
        state = decays[token][:, :, None] * state
        key = operands.keys[token]
        value = operands.values[token]
        if variant.write is StateWrite.DELTA:
            prediction = torch.einsum('hk,hkd->hd', key, state)
            correction = operands.strengths[token][:, None] * (value - prediction)
            state = state + key[:, :, None] * correction[:, None, :]
        else:
            state = state + key[:, :, None] * value[:, None, :]
        outputs.append(torch.einsum('hk,hkd->hd', operands.queries[token], state))
    return torch.stack(outputs)


@dataclass(frozen=True)
class ChunkOfOneHead:
    '''The quantities of one chunk of one head that the UT transform computes: the
    decay from the start of the chunk through each token, the matrix `T`, and the
    products `W = T diag(beta) (K * Gamma)` and `U' = T diag(beta) V`.'''
    decay_through: torch.Tensor
    inverse: torch.Tensor
    key_weights: torch.Tensor
    value_corrections: torch.Tensor


def ut_transform(keys: torch.Tensor, values: torch.Tensor, strengths: torch.Tensor,
                 log_decays: torch.Tensor) -> ChunkOfOneHead:
    '''The UT transform of one chunk of one head. `keys` and `log_decays` are over the
    tokens of the chunk and the key channels, `values` over the tokens and the value
    channels, and `strengths` over the tokens.'''
    decay_through = log_decays.cumsum(0).exp()
    decayed_keys = keys * decay_through
    undecayed_keys = keys / decay_through
    lower = torch.tril(strengths[:, None] * (decayed_keys @ undecayed_keys.T),
                       diagonal=-1)
    inverse = torch.linalg.inv(torch.eye(len(keys), dtype=DTYPE) + lower)
    return ChunkOfOneHead(
        decay_through=decay_through, inverse=inverse,
        key_weights=inverse @ (strengths[:, None] * decayed_keys),
        value_corrections=inverse @ (strengths[:, None] * values))


def delta_rule_over_chunks(operands: RecurrenceOperands, chunk_size: int
                           ) -> torch.Tensor:
    '''The output of every token of a delta rule, computed chunk by chunk through the
    UT transform, with the state carried from chunk to chunk.'''
    tokens, heads, key_width = operands.keys.shape
    value_width = operands.values.shape[-1]
    log_decays = operands.log_decays_per_key_channel()
    output = torch.zeros(tokens, heads, value_width, dtype=DTYPE)
    for head in range(heads):
        state = torch.zeros(key_width, value_width, dtype=DTYPE)
        for start in range(0, tokens, chunk_size):
            span = slice(start, min(start + chunk_size, tokens))
            keys = operands.keys[span, head]
            queries = operands.queries[span, head]
            chunk = ut_transform(keys, operands.values[span, head],
                                 operands.strengths[span, head], log_decays[span, head])
            corrections = chunk.value_corrections - chunk.key_weights @ state
            decayed_queries = queries * chunk.decay_through
            undecayed_keys = keys / chunk.decay_through
            within = torch.tril(decayed_queries @ undecayed_keys.T)
            output[span, head] = decayed_queries @ state + within @ corrections
            decay_of_the_chunk = chunk.decay_through[-1]
            keys_to_the_end = keys * (decay_of_the_chunk / chunk.decay_through)
            state = (decay_of_the_chunk[:, None] * state
                     + keys_to_the_end.T @ corrections)
    return output


@dataclass(frozen=True)
class ChunkTransition:
    '''The state after a chunk as `transition @ S_0 + write`, for one head.'''
    transition: torch.Tensor
    write: torch.Tensor


def chunk_transition(keys: torch.Tensor, values: torch.Tensor, strengths: torch.Tensor,
                     log_decays: torch.Tensor) -> ChunkTransition:
    '''The transition and the write of one chunk of one head through the UT transform:
    the diagonal of the decay over the chunk minus a matrix of rank at most the length
    of the chunk, and the write from the zero state.'''
    chunk = ut_transform(keys, values, strengths, log_decays)
    decay_of_the_chunk = chunk.decay_through[-1]
    keys_to_the_end = keys * (decay_of_the_chunk / chunk.decay_through)
    return ChunkTransition(
        transition=(torch.diag(decay_of_the_chunk)
                    - keys_to_the_end.T @ chunk.key_weights),
        write=keys_to_the_end.T @ chunk.value_corrections)


def transition_token_by_token(keys: torch.Tensor, strengths: torch.Tensor,
                              log_decays: torch.Tensor) -> torch.Tensor:
    '''The product of the transitions `(I - beta_t k_t k_t^T) diag(alpha_t)` of the
    tokens of a chunk of one head, the latest on the left.'''
    key_width = keys.shape[-1]
    transition = torch.eye(key_width, dtype=DTYPE)
    for key, strength, log_decay in zip(keys, strengths, log_decays):
        step = ((torch.eye(key_width, dtype=DTYPE) - strength * torch.outer(key, key))
                @ torch.diag(log_decay.exp()))
        transition = step @ transition
    return transition


@dataclass(frozen=True)
class RecallErrors:
    '''The mean over the pairs of the length of the difference between the value a
    state returns for a key and the value written with it, divided by the length of
    the value, for the oldest quarter of the pairs, the newest quarter, and all.'''
    pair_count: int
    oldest_quarter: float
    newest_quarter: float
    every_pair: float


def recall_errors(write: StateWrite, pair_count: int, key_width: int, value_width: int,
                  generator: torch.Generator) -> RecallErrors:
    '''Write `pair_count` pairs of a random key of length one and a random value into a
    state, by `write` at strength one and with no decay, and read every key back.'''
    keys = torch.nn.functional.normalize(
        torch.randn(pair_count, key_width, generator=generator, dtype=DTYPE), dim=-1)
    values = torch.randn(pair_count, value_width, generator=generator, dtype=DTYPE)
    state = torch.zeros(key_width, value_width, dtype=DTYPE)
    for key, value in zip(keys, values):
        written = value - state.T @ key if write is StateWrite.DELTA else value
        state = state + torch.outer(key, written)
    errors = (keys @ state - values).norm(dim=-1) / values.norm(dim=-1)
    quarter = max(1, pair_count // 4)
    return RecallErrors(
        pair_count=pair_count, oldest_quarter=errors[:quarter].mean().item(),
        newest_quarter=errors[-quarter:].mean().item(), every_pair=errors.mean().item())


def entries_of(shape: Sequence[int]) -> int:
    return math.prod(shape)


def state_entries_of_a_pass(pass_over_new_tokens: cat.Morphism,
                            sizes: Mapping[str, int]) -> int:
    '''The entries of every state a pass loads from its caches.'''
    return sum(
        entries_of([size_named(axis, sizes) for axis in grab.size.shape()])
        for grab in loop_the_pass_over_chunks.cache_seeds_of(pass_over_new_tokens))

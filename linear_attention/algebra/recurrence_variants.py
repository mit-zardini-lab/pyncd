# Claude Opus 5.5 (1M context), effort 40.
'''The recurrences of linear attention as pairs of a decay and a write.

Every head of every model here carries a state `S`, a matrix with one row per key
channel and one column per value channel. At token `t` the state is first multiplied
by a decay, then updated by a write, and the query reads the updated state:

    S'  = decay_t(S_{t-1})
    S_t = write_t(S')
    o_t = sum_k q_t[k] S_t[k, :]

The decays differ in how many numbers they carry. `NONE` leaves the state alone, as
the linear attention of Katharopoulos et al. (2020) and DeltaNet do. `CONSTANT_PER_HEAD`
multiplies every head by a fixed number below one, as retention and lightning attention
do. `PER_HEAD` multiplies every head by a number computed from the token, as Mamba-2
and Gated DeltaNet do, and `PER_KEY_CHANNEL` multiplies every row of the state by its
own number computed from the token, as gated linear attention and Kimi Delta Attention
do. Every decay is supplied as its logarithm, the log-decay `g`, because the parallel
form sums log-decays over runs of tokens, and the loop takes `e^{g}`.

The writes are `ADDITIVE`, which adds the outer product of the key and the value, and
`DELTA`, which adds the outer product of the key and the difference between the value
and the value the decayed state already holds at the key, scaled by a strength `beta`
per head. The second is the delta rule of Schlag et al. (2021).

A recurrence reads its operands in the order queries, keys, values, strengths and
log-decays, each present only where its write or its decay reads it.

`obsidian/08-caching/Linear Attention as a Fold over the Tokens.md` states the
mathematics.
'''
from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass

import data_structure.Category as cat

R = cat.Reals()


class StateDecay(enum.Enum):
    NONE = 'none'
    CONSTANT_PER_HEAD = 'constant per head'
    PER_HEAD = 'per head'
    PER_KEY_CHANNEL = 'per key channel'


class StateWrite(enum.Enum):
    ADDITIVE = 'additive'
    DELTA = 'delta'


@dataclass(frozen=True)
class RecurrenceVariant:
    '''One decay and one write, under the name of the mechanism that combines them.'''
    name: str
    decay: StateDecay
    write: StateWrite


LINEAR_ATTENTION = RecurrenceVariant(
    name='Linear attention', decay=StateDecay.NONE, write=StateWrite.ADDITIVE)
RETENTION = RecurrenceVariant(
    name='Retention', decay=StateDecay.CONSTANT_PER_HEAD, write=StateWrite.ADDITIVE)
MAMBA_2 = RecurrenceVariant(
    name='Mamba-2', decay=StateDecay.PER_HEAD, write=StateWrite.ADDITIVE)
GATED_LINEAR_ATTENTION = RecurrenceVariant(
    name='Gated linear attention', decay=StateDecay.PER_KEY_CHANNEL,
    write=StateWrite.ADDITIVE)
DELTANET = RecurrenceVariant(
    name='DeltaNet', decay=StateDecay.NONE, write=StateWrite.DELTA)
GATED_DELTANET = RecurrenceVariant(
    name='Gated DeltaNet', decay=StateDecay.PER_HEAD, write=StateWrite.DELTA)
KIMI_DELTA_ATTENTION = RecurrenceVariant(
    name='Kimi Delta Attention', decay=StateDecay.PER_KEY_CHANNEL,
    write=StateWrite.DELTA)

PUBLISHED_VARIANTS: tuple[RecurrenceVariant, ...] = (
    LINEAR_ATTENTION, RETENTION, MAMBA_2, GATED_LINEAR_ATTENTION, DELTANET,
    GATED_DELTANET, KIMI_DELTA_ATTENTION)


@dataclass(frozen=True)
class RecurrenceAxes:
    '''The axes a recurrence over the tokens reads. The key channels index the rows of
    the state and the value channels its columns.'''
    tokens: cat.Axis
    heads: cat.Axis
    key_channels: cat.Axis
    value_channels: cat.Axis

    def over_other_tokens(self, tokens: cat.Axis) -> RecurrenceAxes:
        return dataclasses.replace(self, tokens=tokens)

    def key_shape(self) -> tuple[cat.Axis, ...]:
        return (self.heads, self.key_channels)

    def value_shape(self) -> tuple[cat.Axis, ...]:
        return (self.heads, self.value_channels)

    def state_shape(self) -> tuple[cat.Axis, ...]:
        return (self.heads, self.key_channels, self.value_channels)

    def per_token(self, shape: tuple[cat.Axis, ...]) -> tuple[cat.Axis, ...]:
        return (self.tokens, *shape)


def array(shape: tuple[cat.Axis, ...]) -> cat.Array:
    return cat.Array(R, shape)

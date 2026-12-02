# Claude Opus 5.5 (1M context), effort 40.
'''The operand each decay of a recurrence reads, and the multiplication of the state by
it.

A decay is supplied as its logarithm `g`. A rule states the shape of `g` at one token
and whether `g` differs from token to token, and builds the morphism from `g` and the
state to the decayed state `e^{g} S`. `StateDecay.NONE` has no rule, because it reads
no operand and leaves the state as it is. A new kind of decay is supported by
registering its rule here, and the builders of `linear_attention.algebra` read it.
'''
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops

from linear_attention.algebra.recurrence_variants import (
    R, RecurrenceAxes, StateDecay, array)

EXPONENTIAL_NAME = 'e^{x}'


@dataclass(frozen=True)
class DecayRule:
    '''The shape of the log-decay a decay reads at one token, and whether the
    log-decay is read per token or is the same at every token.'''
    shape_at_a_token: Callable[[RecurrenceAxes], tuple[cat.Axis, ...]]
    is_read_per_token: bool


RULES: dict[StateDecay, DecayRule] = {}


class DecayHasNoRule(KeyError):
    '''A decay with no registered rule, which reads no operand.'''


def register(decay: StateDecay) -> Callable[[Callable[[], DecayRule]],
                                            Callable[[], DecayRule]]:
    def decorate(rule: Callable[[], DecayRule]) -> Callable[[], DecayRule]:
        RULES[decay] = rule()
        return rule
    return decorate


def rule_for(decay: StateDecay) -> DecayRule:
    if decay not in RULES:
        raise DecayHasNoRule(f'{decay} has no decay rule and reads no operand')
    return RULES[decay]


def reads_a_log_decay(decay: StateDecay) -> bool:
    return decay in RULES


def log_decay_shape(decay: StateDecay, axes: RecurrenceAxes) -> tuple[cat.Axis, ...]:
    '''The shape of the log-decay over every token, or over no token where the decay
    is the same at every token.'''
    rule = rule_for(decay)
    at_a_token = rule.shape_at_a_token(axes)
    return axes.per_token(at_a_token) if rule.is_read_per_token else at_a_token


def exponential_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return ops.Arithmetic.template(
        nm.E ** nm.x, base=array(shape), name=EXPONENTIAL_NAME)


def decay_the_state(decay: StateDecay, axes: RecurrenceAxes) -> cat.BroadcastedCategory:
    '''The log-decay of one token and the state to the state multiplied by `e^{g}`,
    row by row where the decay has one number per key channel.'''
    at_a_token = rule_for(decay).shape_at_a_token(axes)
    state = axes.state_shape()
    return ((exponential_over(at_a_token) * cat.ProdObject((array(state),)).identity())
            @ einops_simplification.einsum((at_a_token, state), state, R))


@register(StateDecay.CONSTANT_PER_HEAD)
def one_fixed_number_per_head() -> DecayRule:
    return DecayRule(shape_at_a_token=lambda axes: (axes.heads,),
                     is_read_per_token=False)


@register(StateDecay.PER_HEAD)
def one_number_per_head_and_token() -> DecayRule:
    return DecayRule(shape_at_a_token=lambda axes: (axes.heads,),
                     is_read_per_token=True)


@register(StateDecay.PER_KEY_CHANNEL)
def one_number_per_key_channel_and_token() -> DecayRule:
    return DecayRule(shape_at_a_token=RecurrenceAxes.key_shape, is_read_per_token=True)

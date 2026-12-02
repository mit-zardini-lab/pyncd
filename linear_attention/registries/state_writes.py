# Claude Opus 5.5 (1M context), effort 40.
'''The update each write of a recurrence makes to the decayed state.

A rule states the shape of the strength the write reads at one token, if it reads one,
and builds the morphism from the key and the value of the token, the strength, and the
decayed state to the updated state. The operands stand in that order. A new kind of
write is supported by registering its rule here.

`ADDITIVE` adds the outer product of the key and the value. `DELTA` reads the value the
decayed state holds at the key, `S'^T k`, and adds the outer product of the key and the
difference between the value and that prediction, scaled by the strength `beta` of the
head. With a key of length one and `beta = 1` the delta write replaces the value stored
at the key, where the additive write adds to it.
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
    R, RecurrenceAxes, StateWrite, array)

NEGATE_NAME = '-x'


@dataclass(frozen=True)
class WriteRule:
    '''The shape of the strength the write reads at one token, `None` for a write
    that reads none, and the update of the decayed state.'''
    strength_at_a_token: Callable[[RecurrenceAxes], tuple[cat.Axis, ...] | None]
    update: Callable[[RecurrenceAxes], cat.BroadcastedCategory]


RULES: dict[StateWrite, WriteRule] = {}


def register(write: StateWrite) -> Callable[[Callable[[], WriteRule]],
                                           Callable[[], WriteRule]]:
    def decorate(rule: Callable[[], WriteRule]) -> Callable[[], WriteRule]:
        RULES[write] = rule()
        return rule
    return decorate


def rule_for(write: StateWrite) -> WriteRule:
    return RULES[write]


def hold(shape: tuple[cat.Axis, ...]) -> cat.Morphism:
    return cat.ProdObject((array(shape),)).identity()


def add_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum((shape, shape), shape, R, ops.AdditionOp())


def outer_product_of_key_and_value(axes: RecurrenceAxes) -> cat.Broadcasted:
    return einops_simplification.einsum(
        (axes.key_shape(), axes.value_shape()), axes.state_shape(), R)


def additive_update(axes: RecurrenceAxes) -> cat.BroadcastedCategory:
    '''`S = S' + k v^T`.'''
    state = axes.state_shape()
    return ((outer_product_of_key_and_value(axes) * hold(state)) @ add_over(state))


def delta_update(axes: RecurrenceAxes) -> cat.BroadcastedCategory:
    '''`S = S' + beta k (v - S'^T k)^T`. The operands after the route stand in the
    order key, decayed state, key, value, strength, decayed state.'''
    keys = array(axes.key_shape())
    values = array(axes.value_shape())
    strengths = array((axes.heads,))
    state = array(axes.state_shape())
    predict_the_value = einops_simplification.einsum(
        (axes.key_shape(), axes.state_shape()), axes.value_shape(), R)
    negate = ops.Arithmetic.template(
        nm.Integer(-1) * nm.x, base=values, name=NEGATE_NAME)
    scaled_outer_product = einops_simplification.einsum(
        ((axes.heads,), axes.key_shape(), axes.value_shape()), axes.state_shape(), R)
    return (
        cat.Rearrangement((0, 3, 0, 1, 2, 3), (keys, values, strengths, state))
        @ ((predict_the_value @ negate) * hold(axes.key_shape())
           * hold(axes.value_shape()) * hold((axes.heads,)) * hold(axes.state_shape()))
        @ cat.Rearrangement((3, 1, 2, 0, 4), (values, keys, values, strengths, state))
        @ (hold((axes.heads,)) * hold(axes.key_shape()) * add_over(axes.value_shape())
           * hold(axes.state_shape()))
        @ (scaled_outer_product * hold(axes.state_shape()))
        @ add_over(axes.state_shape()))


@register(StateWrite.ADDITIVE)
def add_the_outer_product() -> WriteRule:
    return WriteRule(strength_at_a_token=lambda axes: None, update=additive_update)


@register(StateWrite.DELTA)
def correct_the_value_at_the_key() -> WriteRule:
    return WriteRule(strength_at_a_token=lambda axes: (axes.heads,),
                     update=delta_update)

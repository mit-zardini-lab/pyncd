# Claude Opus 5.5 (1M context), effort 40.
'''The summary of a run of tokens of an additive recurrence, and the product that
combines the summaries of two runs.

A run of tokens changes the state it starts from by an affine map. For a decay with
one number per head or per key channel the map multiplies the state by a transition
`T` and adds a write `W`:

    S_after = T S_before + W,    T = e^{G},    W = sum_j e^{G - L[j]} k[j] v[j]^T

with `L` the cumulative log-decay from the first token of the run and `G` its value at
the last. Running the earlier run `u` and then the later run `v` is the affine map

    (T_v, W_v) . (T_u, W_u) = (T_v T_u, T_v W_u + W_v)

which is the summary of the run `u` followed by `v`. The product is associative and
its unit is `(1, 0)`, the summary of no token, so the summaries form a monoid and the
summary of a sequence is the product of the summaries of its chunks in their order.
The product is not commutative where there is a decay, because the earlier write is
decayed by the later transition and not the other way round. With no decay there is
no transition, the product is the sum of the writes, and the order is free.

In the terms of `obsidian/08-caching/Linear Attention as a Fold over the Tokens.md`,
the summaries of an additive recurrence with no decay combine in any order, and with a
decay they combine in their order alone. The note states what each property licenses.
'''
from __future__ import annotations

import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops

import linear_attention.registries.state_decays as state_decays
from linear_attention.registries.recurrence_wording import TEXT as text
from linear_attention.algebra.compose_named_wires import WiredComposition
from linear_attention.algebra.express_parallel_form import (
    NEGATE_NAME, add, check_the_write_is_additive, contract, decay_shape_at_a_token,
    elementwise, with_cumulative_log_decay)
from linear_attention.algebra.recurrence_variants import (
    R, RecurrenceAxes, RecurrenceVariant, array)
from linear_attention.algebra.express_recurrent_form import operands

MONOID_COLOUR = '#FCE4D6'


def has_a_transition(variant: RecurrenceVariant) -> bool:
    return state_decays.reads_a_log_decay(variant.decay)


def summary_shapes(variant: RecurrenceVariant, axes: RecurrenceAxes
                   ) -> tuple[tuple[cat.Axis, ...], ...]:
    '''The shapes of the transition and the write, or of the write alone for a
    recurrence with no decay.'''
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        return (axes.state_shape(),)
    return (at_a_token, axes.state_shape())


def summary_of_the_tokens(variant: RecurrenceVariant, axes: RecurrenceAxes,
                          slots: cat.Axis) -> cat.Block:
    '''The keys, the values and the log-decays of the tokens of `axes` to the
    transition and the write of the run, with `|slots| = |tokens|`.'''
    check_the_write_is_additive(variant)
    keys = axes.per_token(axes.key_shape())
    values = axes.per_token(axes.value_shape())
    named = tuple((name, operand) for name, operand
                  in zip(('q', 'k', 'v', 'g'), operands(variant, axes)) if name != 'q')
    wired = WiredComposition.starting_from(named)
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        wired = wired.then(contract((keys, values), axes.state_shape()),
                           reads=('k', 'v'), writes=('W',))
        names: tuple[str, ...] = ('W',)
    else:
        over_tokens = axes.per_token(at_a_token)
        wired = (with_cumulative_log_decay(wired, variant, axes, slots)
                 .then(contract((over_tokens,), at_a_token), reads=('g',),
                       writes=('G',))
                 .then(elementwise(nm.Integer(-1) * nm.x, over_tokens, NEGATE_NAME),
                       reads=('L',), writes=('-L',))
                 .then(add((at_a_token, over_tokens), over_tokens), reads=('G', '-L'),
                       writes=('G - L',), keeping=('G',))
                 .then(state_decays.exponential_over(over_tokens), reads=('G - L',),
                       writes=('decay to the end',))
                 .then(contract((keys, over_tokens), keys),
                       reads=('k', 'decay to the end'),
                       writes=('k decayed to the end',))
                 .then(contract((keys, values), axes.state_shape()),
                       reads=('k decayed to the end', 'v'), writes=('W',))
                 .then(state_decays.exponential_over(at_a_token), reads=('G',),
                       writes=('T',)))
        names = ('T', 'W')
    return cat.Block.template(
        wired.ending_with(names),
        title=f'\\text{{Summary of a Run of {variant.name}}}', fill_color=MONOID_COLOUR,
        description=text.SUMMARY_DESCRIPTION.format(variant=variant.name),
        formula=('T = e^{G}, \\quad W = \\sum_{i_{x} \\in x} e^{G - L[i_{x}]}\\, '
                 'k[i_{x}]\\, v[i_{x}]^{\\top}'))


def combined_summaries(variant: RecurrenceVariant, axes: RecurrenceAxes) -> cat.Block:
    '''The summary of an earlier run followed by the summary of a later run, to the
    summary of the two runs in that order: `(T_v T_u, T_v W_u + W_v)`.'''
    check_the_write_is_additive(variant)
    state = axes.state_shape()
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        wired = (WiredComposition.starting_from(
                     (('W earlier', array(state)), ('W later', array(state))))
                 .then(add((state, state), state), reads=('W earlier', 'W later'),
                       writes=('W',)))
        names: tuple[str, ...] = ('W',)
    else:
        wired = (WiredComposition.starting_from(
                     (('T earlier', array(at_a_token)), ('W earlier', array(state)),
                      ('T later', array(at_a_token)), ('W later', array(state))))
                 .then(contract((at_a_token, at_a_token), at_a_token),
                       reads=('T later', 'T earlier'), writes=('T',),
                       keeping=('T later',))
                 .then(contract((at_a_token, state), state),
                       reads=('T later', 'W earlier'), writes=('W earlier decayed',))
                 .then(add((state, state), state),
                       reads=('W earlier decayed', 'W later'), writes=('W',)))
        names = ('T', 'W')
    return cat.Block.template(
        wired.ending_with(names),
        title='\\text{Product of Two Summaries}', fill_color=MONOID_COLOUR,
        description=text.PRODUCT_DESCRIPTION,
        formula=('(T_{v}, W_{v}) \\cdot (T_{u}, W_{u}) = (T_{v} T_{u},\\ T_{v} W_{u} '
                 '+ W_{v})'))


def unit_summary(variant: RecurrenceVariant, axes: RecurrenceAxes) -> cat.Morphism:
    '''The summary of no token: the transition one and the write zero.'''
    check_the_write_is_additive(variant)
    write = constant_over(axes.state_shape(), nm.Integer(0))
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        return write
    return constant_over(at_a_token, nm.Integer(1)) * write


def constant_over(shape: tuple[cat.Axis, ...], value: nm.Numeric) -> cat.Broadcasted:
    return cat.Broadcasted(
        operator=ops.ConstantOp(value=value),
        input_weaves=(),
        output_weaves=(cat.Weave(R, (cat.WeaveMode.TILED,) * len(shape)),),
        reindexings=(), backup_degree=cat.ProdObject(shape))


def apply_the_summary(variant: RecurrenceVariant, axes: RecurrenceAxes) -> cat.Block:
    '''The summary of a run and the state before it, to the state after it.'''
    check_the_write_is_additive(variant)
    state = axes.state_shape()
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        wired = (WiredComposition.starting_from(
                     (('W', array(state)), ('S', array(state))))
                 .then(add((state, state), state), reads=('S', 'W'),
                       writes=('S after',)))
    else:
        wired = (WiredComposition.starting_from(
                     (('T', array(at_a_token)), ('W', array(state)),
                      ('S', array(state))))
                 .then(contract((at_a_token, state), state), reads=('T', 'S'),
                       writes=('S decayed',))
                 .then(add((state, state), state), reads=('S decayed', 'W'),
                       writes=('S after',)))
    return cat.Block.template(
        wired.ending_with(('S after',)),
        title='\\text{A Summary Applied to a State}', fill_color=MONOID_COLOUR,
        description=text.APPLY_DESCRIPTION,
        formula='S_{\\mathrm{after}} = T S_{\\mathrm{before}} + W')

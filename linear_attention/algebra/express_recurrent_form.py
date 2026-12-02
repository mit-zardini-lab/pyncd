# Claude Opus 5.5 (1M context), effort 40.
'''The recurrence of a linear attention as a loop over the tokens.

The loop is a `cat.Block` repeated once per token, whose counter is the name its tag
carries, as `notebooks/caching/mamba/selective_scan.py` writes the selective scan of
Mamba and `notebooks/sota/KimiK3/delta_rule_scan.py` the scan of Kimi Delta Attention.
The state `S` is a loop variable. A `Para.StreamGrab` of its slot reads the state the
iteration starts from and a `Para.StreamDrop` writes the state the next iteration starts
from. The output over every token is a second loop variable, to which each iteration
adds its result written at its own token by an `aops.CovariantView`, which holds the
universal unit at every other token.

The operands are computed before the loop and enter it on wires over every token.
Iteration `i_x` reads its token through a view whose row selects position `i_x`. A
log-decay that is the same at every token is read whole by every iteration.

`recurrent_form` starts the state at zero, which is the state after no token.
`recurrent_pass_carrying_the_state` is the pass of generation over the new tokens. It
loads the state after the last earlier token from a cache kept over one token, runs the
loop over the new tokens from it, and appends the state after the last new token, as
`obsidian/08-caching/Carrying the State of a Scan Between Passes.md` states for Mamba.
'''
from __future__ import annotations

from dataclasses import dataclass

import advanced_axis_dynamics.data_structure.Operators as aops
import algebra.einops_simplification as einops_simplification
import caching.registries.standard_expansions as cache_expansions
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.StrideCategory as sc
import data_structure.Term as fd
import para.data_structure.Para as Para

import linear_attention.registries.reference_recurrences as reference_recurrences
import linear_attention.registries.state_decays as state_decays
import linear_attention.registries.state_writes as state_writes
from linear_attention.registries.recurrence_wording import TEXT as text
from linear_attention.algebra.recurrence_variants import (
    R, RecurrenceAxes, RecurrenceVariant, array)

SCAN_COLOUR = '#DBDFEF'
LOOP_COLOUR = '#F1F4C1'
PASS_COLOUR = '#E2EFD9'
STATE_SLOT = fd.DynamicName('S').capture(Para.TapeSlot())
OUTPUT_SLOT = fd.DynamicName('O').capture(Para.TapeSlot())
STATE_CACHE = 'c_{S}'
READ_OUT_FORMULA = 'o_{t} = S_{t}^{\\top} q_{t}'


def hold(shape: tuple[cat.Axis, ...]) -> cat.Morphism:
    return cat.ProdObject((array(shape),)).identity()


def row_at(tokens: cat.Axis, position: nm.Numeric) -> sc.StrideMorphism:
    '''The row with no domain axis that selects `position` of `tokens`.'''
    return sc.StrideMorphism(
        _dom=(), _cod_stride_shift=((tokens, (), position),),
        name=fd.DynamicName(position.to_latex()))


def read_at(tokens: cat.Axis, position: nm.Numeric,
            rest: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array `[tokens, *rest]` read at `position` of `tokens`.'''
    return ops.View.template(
        reindexing=(row_at(tokens, position), cat.ProdObject(rest).identity()),
        name=position.to_latex())


def write_at(tokens: cat.Axis, position: nm.Numeric,
             rest: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array `[*rest]` written at `position` of `tokens`, holding the universal
    unit at every other position.'''
    tiled = (cat.WeaveMode.TILED,) * len(rest)
    return cat.Broadcasted(
        operator=aops.CovariantView(reindexing=row_at(tokens, position),
                                    name=fd.DynamicName(position.to_latex())),
        input_weaves=(cat.Weave(R, tiled),),
        output_weaves=(cat.Weave(R, (tokens, *tiled)),),
        reindexings=(cat.ProdObject(rest).identity(),))


def zeros_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''The array of zeros over `shape`, the value of a sum over no token.'''
    return cat.Broadcasted(
        operator=ops.ConstantOp(value=nm.Integer(0)),
        input_weaves=(),
        output_weaves=(cat.Weave(R, (cat.WeaveMode.TILED,) * len(shape)),),
        reindexings=(), backup_degree=cat.ProdObject(shape))


def add_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum((shape, shape), shape, R, ops.AdditionOp())


@dataclass(frozen=True)
class TokenOperands:
    '''The shapes of the query, the key, the value, the strength and the log-decay a
    recurrence reads at one token, the last two `None` where it reads none, and whether
    the log-decay differs from token to token.'''
    query: tuple[cat.Axis, ...]
    key: tuple[cat.Axis, ...]
    value: tuple[cat.Axis, ...]
    strength: tuple[cat.Axis, ...] | None
    log_decay: tuple[cat.Axis, ...] | None
    log_decay_is_read_per_token: bool

    @classmethod
    def of(cls, variant: RecurrenceVariant, axes: RecurrenceAxes) -> TokenOperands:
        reads_a_log_decay = state_decays.reads_a_log_decay(variant.decay)
        rule = state_decays.rule_for(variant.decay) if reads_a_log_decay else None
        return cls(
            query=axes.key_shape(), key=axes.key_shape(), value=axes.value_shape(),
            strength=state_writes.rule_for(variant.write).strength_at_a_token(axes),
            log_decay=rule.shape_at_a_token(axes) if rule is not None else None,
            log_decay_is_read_per_token=rule is not None and rule.is_read_per_token)

    def write_operands(self) -> tuple[tuple[cat.Axis, ...], ...]:
        '''The key, the value and the strength, which the write reads.'''
        return tuple(shape for shape in (self.key, self.value, self.strength)
                     if shape is not None)

    def in_order(self) -> tuple[tuple[cat.Axis, ...], ...]:
        return (self.query, *self.write_operands(),
                *(() if self.log_decay is None else (self.log_decay,)))

    def is_read_per_token(self) -> tuple[bool, ...]:
        return (*(True for _ in self.write_operands()), True,
                *(() if self.log_decay is None
                  else (self.log_decay_is_read_per_token,)))


def operand_shapes(variant: RecurrenceVariant, axes: RecurrenceAxes
                   ) -> tuple[tuple[cat.Axis, ...], ...]:
    '''The shapes of the operands of the recurrence over the tokens of `axes`, in the
    order queries, keys, values, strengths and log-decays.'''
    at_a_token = TokenOperands.of(variant, axes)
    return tuple(axes.per_token(shape) if per_token else shape
                 for shape, per_token in zip(at_a_token.in_order(),
                                             at_a_token.is_read_per_token()))


def operands(variant: RecurrenceVariant, axes: RecurrenceAxes) -> tuple[cat.Array, ...]:
    return tuple(array(shape) for shape in operand_shapes(variant, axes))


def product_of(morphisms: list[cat.Morphism]) -> cat.Morphism:
    product = morphisms[0]
    for morphism in morphisms[1:]:
        product = product * morphism
    return product


def read_this_token(variant: RecurrenceVariant, axes: RecurrenceAxes,
                    counter: nm.Numeric) -> cat.BroadcastedCategory:
    '''Every operand read at token `counter`, and a log-decay that is the same at every
    token read whole.'''
    at_a_token = TokenOperands.of(variant, axes)
    return product_of([
        read_at(axes.tokens, counter, shape) if per_token else hold(shape)
        for shape, per_token in zip(at_a_token.in_order(),
                                    at_a_token.is_read_per_token())])


def update_the_state(variant: RecurrenceVariant, axes: RecurrenceAxes
                     ) -> cat.BroadcastedCategory:
    '''The key, the value, the strength and the log-decay of one token and the state,
    in that order, to the state after the token.'''
    write = state_writes.rule_for(variant.write).update(axes)
    if not state_decays.reads_a_log_decay(variant.decay):
        return write
    held = product_of([hold(shape)
                       for shape in TokenOperands.of(variant, axes).write_operands()])
    return (held * state_decays.decay_the_state(variant.decay, axes)) @ write


def read_the_state(axes: RecurrenceAxes) -> cat.Broadcasted:
    '''The query of a token and the state to `S^T q`.'''
    return einops_simplification.einsum(
        (axes.key_shape(), axes.state_shape()), axes.value_shape(), R)


def next_state_and_output(variant: RecurrenceVariant, axes: RecurrenceAxes,
                          counter: nm.Numeric) -> cat.BroadcastedCategory:
    '''The operands of the token `counter`, the state the iteration starts from and the
    output so far, to the next state and the output with `o_t` written at `counter`.'''
    queries = axes.key_shape()
    state = axes.state_shape()
    output = axes.per_token(axes.value_shape())
    return (
        (read_this_token(variant, axes, counter)
         * Para.StreamGrab(tape=STATE_SLOT, size=array(state))
         * Para.StreamGrab(tape=OUTPUT_SLOT, size=array(output)))
        @ (hold(queries) * update_the_state(variant, axes) * hold(output))
        @ cat.Rearrangement((1, 0, 1, 2), (array(queries), array(state), array(output)))
        @ (hold(state) * read_the_state(axes) * hold(output))
        @ (hold(state) * write_at(axes.tokens, counter, axes.value_shape())
           * hold(output))
        @ (hold(state) * add_over(output)))


def one_token_of_the_loop(variant: RecurrenceVariant, axes: RecurrenceAxes,
                          counter: nm.Numeric) -> cat.BroadcastedCategory:
    '''The body of the loop: the next state and the next output dropped for the next
    iteration, and both handed out, the state first.'''
    state = array(axes.state_shape())
    output = array(axes.per_token(axes.value_shape()))
    return (next_state_and_output(variant, axes, counter)
            @ (cat.Rearrangement((0, 0), (state,))
               * cat.Rearrangement((0, 0), (output,)))
            @ (Para.StreamDrop(tape=STATE_SLOT, size=state) * hold(axes.state_shape())
               * Para.StreamDrop(tape=OUTPUT_SLOT, size=output)
               * hold(axes.per_token(axes.value_shape()))))


def counter_named(tokens: cat.Axis) -> str:
    name = tokens.uid._name
    return f'i_{{{name.to_latex() if name is not None else "t"}}}'


def repeated_over_the_tokens(variant: RecurrenceVariant, axes: RecurrenceAxes
                             ) -> cat.Block:
    counter_name = counter_named(axes.tokens)
    counter = nm.FreeNumeric.named(counter_name)
    return cat.Block.template(
        one_token_of_the_loop(variant, axes, counter),
        title=f'\\text{{One Token of {variant.name}}}', fill_color=LOOP_COLOUR,
        repetition=axes.tokens.local_size(), index_name=counter_name,
        formula=READ_OUT_FORMULA,
        description=text.ONE_TOKEN_DESCRIPTION.format(variant=variant.name),
        references=reference_recurrences.references_of(variant))


def start_the_output(axes: RecurrenceAxes) -> cat.BroadcastedCategory:
    output = axes.per_token(axes.value_shape())
    return zeros_over(output) @ Para.Drop(tape=OUTPUT_SLOT, size=array(output))


def drop_the_starting_state(axes: RecurrenceAxes) -> Para.Drop:
    return Para.Drop(tape=STATE_SLOT, size=array(axes.state_shape()))


def hand_out_the_output(axes: RecurrenceAxes) -> cat.BroadcastedCategory:
    '''The state and the output the loop hands out, to the output alone.'''
    return cat.Rearrangement(
        (1,), (array(axes.state_shape()), array(axes.per_token(axes.value_shape()))))


def recurrent_form(variant: RecurrenceVariant, axes: RecurrenceAxes) -> cat.Block:
    '''The recurrence over `axes.tokens`, from the zero state: the queries, the keys,
    the values, the strengths and the log-decays to the output of every token.'''
    starting = ((zeros_over(axes.state_shape()) @ drop_the_starting_state(axes))
                * start_the_output(axes))
    return cat.Block.template(
        (starting * cat.ProdObject(operands(variant, axes)).identity())
        @ repeated_over_the_tokens(variant, axes)
        @ hand_out_the_output(axes),
        title=f'\\text{{{variant.name}, One Token at a Time}}', fill_color=SCAN_COLOUR,
        formula=READ_OUT_FORMULA,
        description=text.RECURRENT_FORM_DESCRIPTION.format(variant=variant.name),
        references=reference_recurrences.references_of(variant))


def kept_state_shape(axes: RecurrenceAxes,
                     kept_token: cat.Axis) -> tuple[cat.Axis, ...]:
    return (kept_token, *axes.state_shape())


def load_the_state(axes: RecurrenceAxes,
                   kept_token: cat.Axis) -> cat.BroadcastedCategory:
    '''The state after the last earlier token, loaded from its cache over one kept
    token and read at that token.'''
    kept = kept_state_shape(axes, kept_token)
    return (Para.CacheGrab(tape=cache_expansions.slot_of_cache(STATE_CACHE),
                           size=array(kept))
            @ read_at(kept_token, nm.Integer(0), axes.state_shape()))


def append_the_state(axes: RecurrenceAxes, kept_token: cat.Axis
                     ) -> cat.BroadcastedCategory:
    '''The state after the last new token, written at the kept token and appended to
    its cache.'''
    kept = kept_state_shape(axes, kept_token)
    return (write_at(kept_token, nm.Integer(0), axes.state_shape())
            @ Para.CacheDrop(tape=cache_expansions.slot_of_cache(STATE_CACHE),
                             size=array(kept)))


def recurrent_pass_carrying_the_state(
    variant: RecurrenceVariant, axes: RecurrenceAxes, kept_token: cat.Axis,
) -> cat.Block:
    '''The pass over the tokens of `axes`, which are the new tokens of a pass of
    generation: the loop started from the state loaded from the cache, and the state
    after the last new token appended to it.'''
    output = axes.per_token(axes.value_shape())
    starting = ((load_the_state(axes, kept_token) @ drop_the_starting_state(axes))
                * start_the_output(axes))
    return cat.Block.template(
        (starting * cat.ProdObject(operands(variant, axes)).identity())
        @ repeated_over_the_tokens(variant, axes)
        @ (append_the_state(axes, kept_token) * hold(output)),
        title=f'\\text{{{variant.name}, a Pass Carrying the State}}',
        fill_color=PASS_COLOUR, formula=READ_OUT_FORMULA,
        description=text.RECURRENT_PASS_DESCRIPTION.format(variant=variant.name),
        references=reference_recurrences.references_of(variant))

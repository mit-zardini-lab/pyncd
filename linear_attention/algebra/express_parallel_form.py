# Claude Opus 5.5 (1M context), effort 40.
'''The parallel form of an additive recurrence, in which every token reads every
earlier token, and the pass over new tokens that reads the earlier tokens from the
cached state.

Unrolling an additive recurrence gives the output of token `i` as a sum over the tokens
`j <= i`,

    o[i] = sum_j (sum_c q[i, c] e^{L[i, c] - L[j, c]} k[j, c]) v[j]

where `L[i] = g[0] + ... + g[i]` is the cumulative log-decay and the decay of the
tokens strictly after `j` up to `i` is `e^{L[i] - L[j]}`. For a decay with one number
per head the exponent has no key channel and multiplies the score, which is the masked
attention of the state space duality of Mamba-2. For a decay with one number per key
channel it multiplies inside the product over the key channels, as gated linear
attention does. With no decay it is `1`, and the form is the causal linear attention of
Katharopoulos et al. (2020) without its normaliser. A log-decay that is the same at
every token, as retention's, is repeated over the tokens before the cumulative sum.

The sum over `j <= i` is a read back from every position: slot `i_w` of token `i_x`
reads token `i_x - i_w`, and a slot before the first token reads the universal unit,
which every sum here reads as zero. The cumulative log-decay is the same read of `g`
summed over the slots.

`parallel_pass_carrying_the_state` computes the new tokens of a pass of generation. The
new tokens read one another through the parallel form, and they read the earlier tokens
through the state after the last earlier token, loaded from its cache:

    o[i]   = sum_c q[i, c] e^{L[i, c]} S_in[c, :] + (the parallel form over the pass)
    S_out  = e^{G} S_in + sum_j e^{G - L[j]} k[j] v[j]^T,   G = L[last new token]

`L` is cumulated from the first new token. The pass appends `S_out` to the cache, so
the next pass reads the state after its own last token. The same pass, repeated over
the chunks of a sequence with its cache read as a loop variable, is the chunkwise form
that `linear_attention.algebra.loop_the_pass_over_chunks` writes.
'''
from __future__ import annotations

import enum

import advanced_axis_dynamics.algebra.mark_sparse_domains as mark_sparse_domains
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
from linear_attention.algebra.compose_named_wires import NamedWire, WiredComposition
from linear_attention.registries.recurrence_wording import TEXT as text
from linear_attention.algebra.express_recurrent_form import STATE_CACHE, operands
from linear_attention.algebra.recurrence_variants import (
    R, RecurrenceAxes, RecurrenceVariant, StateWrite, array)

MASK_NAME = 'mask'
NEGATE_NAME = '-x'
PARALLEL_COLOUR = '#C5BEDF'
PASS_COLOUR = '#E2EFD9'
CUMULATIVE_COLOUR = '#FFE2BB'
MASKED_COLOUR = '#E8DFF0'
EARLIER_COLOUR = '#C1E8F7'
STATE_COLOUR = '#FCE4D6'


class WriteHasNoParallelForm(ValueError):
    '''A recurrence whose write is not additive, which this form does not unroll.'''


def read_back_from_every_position(tokens: cat.Axis, slots: cat.Axis,
                                  carried: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array `[tokens, *carried]` read at `i_x - i_w` for every slot `i_w`, which
    returns `[tokens, slots|tokens, *carried]`.'''
    back = sc.StrideMorphism(
        _dom=(tokens, slots),
        _cod_stride_shift=((tokens, (nm.Integer(1), nm.Integer(-1)), nm.Integer(0)),),
        name=fd.DynamicName(MASK_NAME))
    return mark_sparse_domains.guarded_view(
        reindexing=(back, cat.ProdObject(carried).identity()), name=MASK_NAME)


def decay_shape_at_a_token(variant: RecurrenceVariant, axes: RecurrenceAxes
                           ) -> tuple[cat.Axis, ...] | None:
    if not state_decays.reads_a_log_decay(variant.decay):
        return None
    return state_decays.rule_for(variant.decay).shape_at_a_token(axes)


def check_the_write_is_additive(variant: RecurrenceVariant) -> None:
    if variant.write is not StateWrite.ADDITIVE:
        raise WriteHasNoParallelForm(
            f'{variant.name} writes with {variant.write}, and only an additive write '
            'is unrolled into the parallel form here')


def contract(inputs: tuple[tuple[cat.Axis, ...], ...], output: tuple[cat.Axis, ...]
             ) -> cat.Broadcasted:
    return einops_simplification.einsum(inputs, output, R)


def add(inputs: tuple[tuple[cat.Axis, ...], ...], output: tuple[cat.Axis, ...]
        ) -> cat.Broadcasted:
    return einops_simplification.einsum(inputs, output, R, ops.AdditionOp())


def elementwise(formula: nm.Numeric, shape: tuple[cat.Axis, ...], name: str
                ) -> cat.Broadcasted:
    return ops.Arithmetic.template(formula, base=array(shape), name=name)


def slot_axis_of(read_back: cat.Broadcasted) -> cat.Axis:
    '''The slot axis a read back from every position hands out, marked with the
    affine form that says which slots hold a token.'''
    return tuple(read_back.cod()[0].shape())[1]


def with_cumulative_log_decay(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    slots: cat.Axis,
) -> WiredComposition:
    '''`wired` with the cumulative log-decay `L` over the tokens beside its wire `g`,
    `L[i] = g[0] + ... + g[i]`. A log-decay that is the same at every token is
    repeated over the tokens first, and `g` is then the repeated one.'''
    at_a_token = decay_shape_at_a_token(variant, axes)
    over_tokens = axes.per_token(at_a_token)
    if not state_decays.rule_for(variant.decay).is_read_per_token:
        wired = wired.then(einops_simplification.einsum((at_a_token,), over_tokens, R),
                           reads=('g',), writes=('g',))
    read_back = read_back_from_every_position(axes.tokens, slots, at_a_token)
    masked = (axes.tokens, slot_axis_of(read_back), *at_a_token)
    return (wired.then(read_back, reads=('g',), writes=('g back',), keeping=('g',))
            .then(contract((masked,), over_tokens), reads=('g back',), writes=('L',)))


class DecayInTheScores(enum.Enum):
    '''Where the decay between a query token `t` and an earlier key token `j` enters
    the masked attention. `BETWEEN_THE_TOKENS` computes `e^{L_t - L_j}` for every pair
    of tokens and multiplies it inside the product over the key channels.
    `SPLIT_INTO_FACTORS` multiplies the query by `e^{L_t}` and the key by `e^{-L_j}`
    before the product, so the scores are a product of two matrices. `e^{-L_j}` grows
    without bound along a run of tokens, so the split is made over a chunk of a few
    tokens, as gated linear attention makes it.'''
    BETWEEN_THE_TOKENS = 'between the tokens'
    SPLIT_INTO_FACTORS = 'split into factors'


def with_decayed_scores_between_the_tokens(
    wired: WiredComposition, axes: RecurrenceAxes, at_a_token: tuple[cat.Axis, ...],
    slots: cat.Axis, masked_slots: cat.Axis,
) -> WiredComposition:
    queries = axes.per_token(axes.key_shape())
    masked_keys = (axes.tokens, masked_slots, *axes.key_shape())
    scores = (axes.heads, axes.tokens, masked_slots)
    over_tokens = axes.per_token(at_a_token)
    masked_decay = (axes.tokens, masked_slots, *at_a_token)
    return (wired
            .then(read_back_from_every_position(axes.tokens, slots, axes.key_shape()),
                  reads=('k',), writes=('k back',))
            .then(read_back_from_every_position(axes.tokens, slots, at_a_token),
                  reads=('L',), writes=('L back',), keeping=('L',))
            .then(elementwise(nm.Integer(-1) * nm.x, masked_decay, NEGATE_NAME),
                  reads=('L back',), writes=('-L back',))
            .then(add((over_tokens, masked_decay), masked_decay),
                  reads=('L', '-L back'), writes=('L difference',))
            .then(state_decays.exponential_over(masked_decay),
                  reads=('L difference',), writes=('decay between',))
            .then(contract((queries, masked_keys, masked_decay), scores),
                  reads=('q', 'k back', 'decay between'), writes=('scores',)))


def with_decayed_scores_split_into_factors(
    wired: WiredComposition, axes: RecurrenceAxes, at_a_token: tuple[cat.Axis, ...],
    slots: cat.Axis, masked_slots: cat.Axis,
) -> WiredComposition:
    queries = axes.per_token(axes.key_shape())
    masked_keys = (axes.tokens, masked_slots, *axes.key_shape())
    scores = (axes.heads, axes.tokens, masked_slots)
    over_tokens = axes.per_token(at_a_token)
    return (wired
            .then(state_decays.exponential_over(over_tokens), reads=('L',),
                  writes=('e^L',), keeping=('L',))
            .then(contract((queries, over_tokens), queries), reads=('q', 'e^L'),
                  writes=('q decayed',))
            .then(elementwise(nm.Integer(-1) * nm.x, over_tokens, NEGATE_NAME),
                  reads=('L',), writes=('-L',))
            .then(state_decays.exponential_over(over_tokens), reads=('-L',),
                  writes=('e^-L',))
            .then(contract((queries, over_tokens), queries), reads=('k', 'e^-L'),
                  writes=('k undecayed',))
            .then(read_back_from_every_position(axes.tokens, slots, axes.key_shape()),
                  reads=('k undecayed',), writes=('k back',))
            .then(contract((queries, masked_keys), scores),
                  reads=('q decayed', 'k back'), writes=('scores',)))


def masked_attention(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    slots: cat.Axis, output: str, decay_in_the_scores: DecayInTheScores,
) -> WiredComposition:
    '''`wired` holding the queries `q`, the keys `k`, the values `v` and, for a
    variant with a decay, the cumulative log-decay `L`, followed by the masked
    attention of the parallel form, which writes `output` and consumes `q`, `k`, `v`
    and `L`.'''
    values_back = read_back_from_every_position(axes.tokens, slots, axes.value_shape())
    masked_slots = slot_axis_of(values_back)
    masked_values = (axes.tokens, masked_slots, *axes.value_shape())
    scores = (axes.heads, axes.tokens, masked_slots)
    wired = wired.then(values_back, reads=('v',), writes=('v back',))
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        wired = (wired
                 .then(read_back_from_every_position(
                           axes.tokens, slots, axes.key_shape()),
                       reads=('k',), writes=('k back',))
                 .then(contract((axes.per_token(axes.key_shape()),
                                 (axes.tokens, masked_slots, *axes.key_shape())),
                                scores),
                       reads=('q', 'k back'), writes=('scores',)))
    elif decay_in_the_scores is DecayInTheScores.SPLIT_INTO_FACTORS:
        wired = with_decayed_scores_split_into_factors(
            wired, axes, at_a_token, slots, masked_slots)
    else:
        wired = with_decayed_scores_between_the_tokens(
            wired, axes, at_a_token, slots, masked_slots)
    return wired.then(
        contract((scores, masked_values), axes.per_token(axes.value_shape())),
        reads=('scores', 'v back'), writes=(output,))


def with_cumulative_log_decay_in_a_block(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    slots: cat.Axis,
) -> WiredComposition:
    '''`with_cumulative_log_decay` as one block, and `wired` unchanged for a
    variant with no decay.'''
    if decay_shape_at_a_token(variant, axes) is None:
        return wired
    return wired.then_in_a_block(
        lambda inner: with_cumulative_log_decay(inner, variant, axes, slots),
        reads=('g',), writes=('g', 'L'), title='\\text{Cumulative Log-Decay}',
        fill_color=CUMULATIVE_COLOUR, description=text.CUMULATIVE_LOG_DECAY_DESCRIPTION)


def with_masked_attention_in_a_block(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    slots: cat.Axis, output: str, decay_in_the_scores: DecayInTheScores,
) -> WiredComposition:
    decays = ('L',) if decay_shape_at_a_token(variant, axes) is not None else ()
    return wired.then_in_a_block(
        lambda inner: masked_attention(
            inner, variant, axes, slots, output, decay_in_the_scores),
        reads=('q', 'k', 'v', *decays), writes=(output,),
        title='\\text{Every Token Reads the Earlier Tokens}', fill_color=MASKED_COLOUR,
        description=text.MASKED_ATTENTION_DESCRIPTION)


def named_operands(variant: RecurrenceVariant, axes: RecurrenceAxes
                   ) -> tuple[NamedWire, ...]:
    names = ('q', 'k', 'v', 'g')
    return tuple(zip(names, operands(variant, axes)))


def parallel_form(
    variant: RecurrenceVariant, axes: RecurrenceAxes, slots: cat.Axis,
    decay_in_the_scores: DecayInTheScores = DecayInTheScores.BETWEEN_THE_TOKENS,
) -> cat.Block:
    '''The output of every token of `axes.tokens` as the masked attention over the
    earlier tokens, with `|slots| = |tokens|`.'''
    check_the_write_is_additive(variant)
    wired = WiredComposition.starting_from(named_operands(variant, axes))
    wired = with_cumulative_log_decay_in_a_block(wired, variant, axes, slots)
    wired = with_masked_attention_in_a_block(
        wired, variant, axes, slots, 'o', decay_in_the_scores)
    return cat.Block.template(
        wired.ending_with(('o',)),
        title=f'\\text{{{variant.name}, Every Token at Once}}',
        fill_color=PARALLEL_COLOUR,
        description=text.PARALLEL_FORM_DESCRIPTION.format(variant=variant.name),
        references=reference_recurrences.references_of(variant),
        formula=('o[i_{x}] = \\sum_{i_{w} \\in w} \\Big(\\sum_{i_{k} \\in k} '
                 'q[i_{x}, i_{k}]\\, e^{L[i_{x}, i_{k}] - L[i_{x} - i_{w}, '
                 'i_{k}]}\\, k[i_{x} - i_{w}, i_{k}]\\Big)\\, v[i_{x} - i_{w}]'))


def kept_state_shape(
    axes: RecurrenceAxes, kept_token: cat.Axis,
) -> tuple[cat.Axis, ...]:
    return (kept_token, *axes.state_shape())


def add_at_the_kept_token(axes: RecurrenceAxes, kept_token: cat.Axis
                          ) -> cat.Broadcasted:
    '''The state over the kept token plus a state over no token, which is added at the
    one kept token.'''
    kept = kept_state_shape(axes, kept_token)
    return add((kept, axes.state_shape()), kept)


def earlier_tokens_through_the_state(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    kept_token: cat.Axis,
) -> WiredComposition:
    '''`wired` followed by the output the queries read from the loaded state `S in`,
    written `o earlier`, which keeps `q` and `S in`.'''
    queries = axes.per_token(axes.key_shape())
    kept = kept_state_shape(axes, kept_token)
    output = axes.per_token(axes.value_shape())
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        return wired.then(contract((queries, kept), output), reads=('q', 'S in'),
                          writes=('o earlier',), keeping=('q', 'S in'))
    over_tokens = axes.per_token(at_a_token)
    return (wired
            .then(state_decays.exponential_over(over_tokens), reads=('L',),
                  writes=('decay since the start',), keeping=('L',))
            .then(contract((queries, over_tokens), queries),
                  reads=('q', 'decay since the start'),
                  writes=('q decayed since the start',), keeping=('q',))
            .then(contract((queries, kept), output),
                  reads=('q decayed since the start', 'S in'), writes=('o earlier',),
                  keeping=('S in',)))


def state_after_the_pass(
    wired: WiredComposition, variant: RecurrenceVariant, axes: RecurrenceAxes,
    kept_token: cat.Axis,
) -> WiredComposition:
    '''`wired` followed by the state after the last new token, written `S out`, which
    keeps `k` and `v`.'''
    keys = axes.per_token(axes.key_shape())
    values = axes.per_token(axes.value_shape())
    kept = kept_state_shape(axes, kept_token)
    at_a_token = decay_shape_at_a_token(variant, axes)
    if at_a_token is None:
        return (wired
                .then(contract((keys, values), axes.state_shape()), reads=('k', 'v'),
                      writes=('written',), keeping=('k', 'v'))
                .then(add_at_the_kept_token(axes, kept_token),
                      reads=('S in', 'written'), writes=('S out',)))
    over_tokens = axes.per_token(at_a_token)
    return (wired
            .then(contract((over_tokens,), at_a_token), reads=('g',), writes=('G',))
            .then(elementwise(nm.Integer(-1) * nm.x, over_tokens, NEGATE_NAME),
                  reads=('L',), writes=('-L',), keeping=('L',))
            .then(add((at_a_token, over_tokens), over_tokens), reads=('G', '-L'),
                  writes=('G - L',), keeping=('G',))
            .then(state_decays.exponential_over(over_tokens), reads=('G - L',),
                  writes=('decay to the end',))
            .then(contract((keys, over_tokens), keys), reads=('k', 'decay to the end'),
                  writes=('k decayed to the end',), keeping=('k',))
            .then(contract((keys, values), axes.state_shape()),
                  reads=('k decayed to the end', 'v'), writes=('written',),
                  keeping=('v',))
            .then(state_decays.exponential_over(at_a_token), reads=('G',),
                  writes=('decay of the pass',))
            .then(contract((at_a_token, kept), kept),
                  reads=('decay of the pass', 'S in'), writes=('S in decayed',))
            .then(add_at_the_kept_token(axes, kept_token),
                  reads=('S in decayed', 'written'), writes=('S out',)))


def parallel_pass_carrying_the_state(
    variant: RecurrenceVariant, axes: RecurrenceAxes, slots: cat.Axis,
    kept_token: cat.Axis,
    decay_in_the_scores: DecayInTheScores = DecayInTheScores.BETWEEN_THE_TOKENS,
) -> cat.Block:
    '''The pass over the tokens of `axes`, which are the new tokens of a pass, with
    `|slots| = |tokens|`: the earlier tokens read through the state loaded from its
    cache, the new tokens through the parallel form, and the state after the last new
    token appended to the cache.'''
    check_the_write_is_additive(variant)
    kept = array(kept_state_shape(axes, kept_token))
    wired = WiredComposition.starting_from(named_operands(variant, axes))
    wired = wired.then(
        Para.CacheGrab(tape=cache_expansions.slot_of_cache(STATE_CACHE), size=kept),
        reads=(), writes=('S in',))
    wired = with_cumulative_log_decay_in_a_block(wired, variant, axes, slots)
    has_a_decay = decay_shape_at_a_token(variant, axes) is not None
    decays = ('L',) if has_a_decay else ()
    wired = wired.then_in_a_block(
        lambda inner: earlier_tokens_through_the_state(
            inner, variant, axes, kept_token),
        reads=('q', *decays, 'S in'), writes=('o earlier',),
        title='\\text{Earlier Tokens through the State}', fill_color=EARLIER_COLOUR,
        keeping=('q', *decays, 'S in'), description=text.EARLIER_TOKENS_DESCRIPTION)
    wired = wired.then_in_a_block(
        lambda inner: state_after_the_pass(inner, variant, axes, kept_token),
        reads=('k', 'v', *(('g', 'L') if has_a_decay else ()), 'S in'),
        writes=('S out',), title='\\text{State after the Pass}',
        fill_color=STATE_COLOUR, keeping=('k', 'v', *decays),
        description=text.STATE_AFTER_THE_PASS_DESCRIPTION)
    wired = wired.then(
        Para.CacheDrop(tape=cache_expansions.slot_of_cache(STATE_CACHE), size=kept),
        reads=('S out',), writes=())
    wired = with_masked_attention_in_a_block(
        wired, variant, axes, slots, 'o within', decay_in_the_scores)
    output = axes.per_token(axes.value_shape())
    wired = wired.then(add((output, output), output), reads=('o earlier', 'o within'),
                       writes=('o',))
    return cat.Block.template(
        wired.ending_with(('o',)),
        title=f'\\text{{{variant.name}, a Pass Reading the Cached State}}',
        fill_color=PASS_COLOUR,
        description=text.PARALLEL_PASS_DESCRIPTION.format(variant=variant.name),
        references=reference_recurrences.references_of(variant),
        formula=('o[i_{x}] = \\sum_{i_{k} \\in k} q[i_{x}, i_{k}]\\, e^{L[i_{x}, '
                 'i_{k}]}\\, S_{\\mathrm{in}}[i_{k}] + \\sum_{i_{w} \\in w} '
                 '\\Big(\\sum_{i_{k} \\in k} q[i_{x}, i_{k}]\\, e^{L[i_{x}, i_{k}] - '
                 'L[i_{x} - i_{w}, i_{k}]}\\, k[i_{x} - i_{w}, i_{k}]\\Big)\\, '
                 'v[i_{x} - i_{w}]'))

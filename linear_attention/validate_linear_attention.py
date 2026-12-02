# Claude Opus 5.5 (1M context), effort 40.
'''Check the forms of the recurrences of `linear_attention`, the passes carrying the
state, the chunkwise rewrite, the monoid of summaries and the count of operations.

    python linear_attention/validate_linear_attention.py

The script prints one line per check and exits non-zero on a failure, in the shape of
`caching/validate_caching.py`. Every morphism is evaluated on numbers by
`notebooks/caching/mamba/evaluate_numerically.py` and compared with the recurrence
written directly in PyTorch in `notebooks/linear_attention/run_recurrences_in_torch.py`.
Python puts the folder of the script first on the import path, so the folder is
replaced by the root of the repository, as `caching/validate_caching.py` does.
`notebooks/linear_attention/SurveyingLinearAttention.ipynb` makes the same claims with
the prose around them.
'''
from __future__ import annotations

import pathlib
import sys
import time

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import data_structure.Category as cat  # noqa: E402
import data_structure.Numeric as nm  # noqa: E402
import data_structure.Term as fd  # noqa: E402
import para.data_structure.Para as Para  # noqa: E402
import term_utilities.term_utilities as tutil  # noqa: E402

import linear_attention.algebra.count_operations_of_a_form as count_operations_of_a_form  # noqa: E402
import linear_attention.algebra.express_parallel_form as express_parallel_form  # noqa: E402
import linear_attention.algebra.express_recurrent_form as express_recurrent_form  # noqa: E402
import linear_attention.algebra.loop_the_pass_over_chunks as loop_the_pass_over_chunks  # noqa: E402
import linear_attention.algebra.state_monoid as state_monoid  # noqa: E402
from linear_attention.algebra.recurrence_variants import (  # noqa: E402
    GATED_LINEAR_ATTENTION, KIMI_DELTA_ATTENTION, LINEAR_ATTENTION, MAMBA_2,
    PUBLISHED_VARIANTS, RETENTION, RecurrenceAxes, StateWrite)

import notebooks.linear_attention.run_recurrences_in_torch as run_recurrences_in_torch  # noqa: E402
import notebooks.sota.KimiK3.declared_axes as kimi_axes  # noqa: E402
import notebooks.sota.KimiK3.delta_rule_scan as kimi_delta_rule_scan  # noqa: E402

TOLERANCE = 1e-12
SIZES = {'x': 12, 'h': 2, 'k': 3, 'd': 4}

tokens = cat.RawAxis.named('x')
heads, key_channels, value_channels = (
    cat.RawAxis.named(name) for name in ('h', 'k', 'd'))
slots = fd.DynamicName('w').capture(cat.RawAxis(_size=tokens.local_size()))
new_tokens = cat.RawAxis.named(fd.DynamicName('x', fd.DynamicName('new')))
new_slots = fd.DynamicName('w').capture(cat.RawAxis(_size=new_tokens.local_size()))
kept_token = fd.DynamicName('x', fd.DynamicName('kept')).capture(
    cat.RawAxis(_size=nm.Integer(1)))
chunks = cat.RawAxis.named('c')
chunked_tokens = loop_the_pass_over_chunks.tokens_divided_into_chunks(
    chunks, new_tokens, 'x')
AXES = RecurrenceAxes(tokens=tokens, heads=heads, key_channels=key_channels,
                      value_channels=value_channels)
PASS_AXES = AXES.over_other_tokens(new_tokens)
ADDITIVE_VARIANTS = tuple(variant for variant in PUBLISHED_VARIANTS
                          if variant.write is StateWrite.ADDITIVE)


class ClaimDoesNotHold(AssertionError):
    '''A claim the validator checks and finds false.'''


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise ClaimDoesNotHold(f'the claim that {claim} does not hold')


def largest_difference(one: torch.Tensor, other: torch.Tensor) -> float:
    return (one - other).abs().max().item()


def operands_of(variant, axes=AXES, sizes=SIZES):
    return run_recurrences_in_torch.random_operands(
        variant, axes, sizes, torch.Generator().manual_seed(len(variant.name)))


def evaluate(morphism, operands, sizes=SIZES) -> torch.Tensor:
    return run_recurrences_in_torch.evaluate(morphism, operands, sizes)[0]


def check_every_loop_computes_the_recurrence() -> None:
    for variant in PUBLISHED_VARIANTS:
        operands = operands_of(variant)
        loop = express_recurrent_form.recurrent_form(variant, AXES)
        require(tuple(tuple(array.shape()) for array in loop.dom())
                == express_recurrent_form.operand_shapes(variant, AXES),
                f'the loop of {variant.name} reads its operands over the declared axes')
        require(largest_difference(
                    evaluate(loop, operands.in_order()),
                    run_recurrences_in_torch.recurrence_one_token_at_a_time(
                        variant, operands))
                < TOLERANCE, f'the loop of {variant.name} computes the recurrence')


def check_every_masked_form_computes_the_recurrence() -> None:
    for variant in ADDITIVE_VARIANTS:
        operands = operands_of(variant)
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        for placement in express_parallel_form.DecayInTheScores:
            masked = express_parallel_form.parallel_form(
                variant, AXES, slots, placement)
            require(largest_difference(evaluate(masked, operands.in_order()), expected)
                    < TOLERANCE,
                    f'the masked form of {variant.name} with the decay '
                    f'{placement.value} computes the recurrence')


def check_a_delta_write_has_no_masked_form() -> None:
    try:
        express_parallel_form.parallel_form(KIMI_DELTA_ATTENTION, AXES, slots)
    except express_parallel_form.WriteHasNoParallelForm:
        return
    raise ClaimDoesNotHold('a delta write is refused by the masked form')


def check_the_passes_carry_the_state_between_passes() -> None:
    for variant in PUBLISHED_VARIANTS:
        operands = operands_of(variant)
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        passes = [express_recurrent_form.recurrent_pass_carrying_the_state(
            variant, PASS_AXES, kept_token)]
        if variant.write is StateWrite.ADDITIVE:
            passes.append(express_parallel_form.parallel_pass_carrying_the_state(
                variant, PASS_AXES, new_slots, kept_token))
        for pass_over_new_tokens in passes:
            run = run_recurrences_in_torch.run_in_passes(
                pass_over_new_tokens, operands, (5, 4, 1, 2), SIZES, 'xnew')
            require(largest_difference(run.output, expected) < TOLERANCE,
                    f'a pass of {variant.name} run over 5, 4, 1 and 2 tokens computes '
                    'the recurrence')
            require(tuple(run.caches.entries['c{S}'].shape) == (4, 2, 3, 4),
                    f'a pass of {variant.name} appends one state per pass')


def check_the_chunkwise_form_holds_at_every_chunk_size() -> None:
    for variant in PUBLISHED_VARIANTS:
        operands = operands_of(variant)
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        pass_over_new_tokens = (
            express_parallel_form.parallel_pass_carrying_the_state(
                variant, PASS_AXES, new_slots, kept_token,
                express_parallel_form.DecayInTheScores.SPLIT_INTO_FACTORS)
            if variant.write is StateWrite.ADDITIVE
            else express_recurrent_form.recurrent_pass_carrying_the_state(
                variant, PASS_AXES, kept_token))
        chunkwise = loop_the_pass_over_chunks.chunkwise_form(
            pass_over_new_tokens, new_tokens, chunks, chunked_tokens, variant.name)
        require(not list(tutil.type_search(Para.CacheGrab, chunkwise))
                and not list(tutil.type_search(Para.CacheDrop, chunkwise)),
                f'the chunkwise form of {variant.name} holds no cache seed')
        for chunk in (1, 2, 3, 4, 6, 12):
            require(largest_difference(
                        evaluate(chunkwise, operands.in_order(),
                                 {**SIZES, 'c': SIZES['x'] // chunk, 'xnew': chunk}),
                        expected) < TOLERANCE,
                    f'the chunkwise form of {variant.name} over chunks of {chunk} '
                    'tokens computes the recurrence')


def check_the_summaries_form_a_monoid() -> None:
    for variant in ADDITIVE_VARIANTS:
        summary = state_monoid.summary_of_the_tokens(variant, PASS_AXES, new_slots)
        product = state_monoid.combined_summaries(variant, AXES)
        operands = operands_of(variant)

        def summary_of(start: int, stop: int) -> tuple[torch.Tensor, ...]:
            return run_recurrences_in_torch.evaluate(
                summary, operands.tokens(start, stop).in_order()[1:],
                {**SIZES, 'xnew': stop - start})

        def times(later, earlier) -> tuple[torch.Tensor, ...]:
            return run_recurrences_in_torch.evaluate(product, (*earlier, *later), SIZES)

        def agree(one, other) -> bool:
            return all(largest_difference(a, b) < TOLERANCE for a, b in zip(one, other))

        first, middle, last = summary_of(0, 5), summary_of(5, 9), summary_of(9, 12)
        require(agree(summary_of(0, 12), times(last, times(middle, first))),
                f'the summary of {variant.name} over twelve tokens is the product of '
                'the summaries of three runs')
        require(agree(times(last, times(middle, first)),
                      times(times(last, middle), first)),
                f'the product of the summaries of {variant.name} is associative')
        unit = run_recurrences_in_torch.evaluate(
            state_monoid.unit_summary(variant, AXES), (), SIZES)
        require(agree(times(first, unit), first) and agree(times(unit, first), first),
                f'the summary of no token of {variant.name} is the unit')
        commutes = agree(times(first, middle), times(middle, first))
        require(commutes == (variant is LINEAR_ATTENTION),
                f'the product of the summaries of {variant.name} commutes exactly when '
                'there is no decay')


def check_the_registry_computes_the_scan_of_kimi_k3() -> None:
    axes = RecurrenceAxes(tokens=kimi_axes.x, heads=kimi_axes.j,
                          key_channels=kimi_axes.d, value_channels=kimi_axes.z)
    sizes = {'x': 7, 'j': 2, 'd': 3, 'z': 4}
    operands = operands_of(KIMI_DELTA_ATTENTION, axes, sizes)
    by_the_registry = evaluate(
        express_recurrent_form.recurrent_form(KIMI_DELTA_ATTENTION, axes),
        operands.in_order(), sizes)
    by_the_kimi_package = evaluate(
        kimi_delta_rule_scan.delta_rule_scan(),
        (operands.queries, operands.keys, operands.values, operands.log_decays.exp(),
         operands.strengths), sizes)
    require(largest_difference(by_the_registry, by_the_kimi_package) < TOLERANCE,
            'the loop built from the registries computes the scan of Kimi K3')


def check_the_counts_of_the_forms() -> None:
    sizes = {'x': 4096, 'h': 16, 'k': 128, 'd': 128, 'c': 64, 'xnew': 64}
    recurrent = count_operations_of_a_form.cost_of_a_form(
        express_recurrent_form.recurrent_form(GATED_LINEAR_ATTENTION, AXES), sizes)
    chunkwise = count_operations_of_a_form.cost_of_a_form(
        loop_the_pass_over_chunks.chunkwise_form(
            express_parallel_form.parallel_pass_carrying_the_state(
                GATED_LINEAR_ATTENTION, PASS_AXES, new_slots, kept_token,
                express_parallel_form.DecayInTheScores.SPLIT_INTO_FACTORS),
            new_tokens, chunks, chunked_tokens, 'chunks'), sizes)
    require(recurrent.sequential_steps > 15 * chunkwise.sequential_steps,
            'the chunks take fewer than one fifteenth of the steps in sequence of the '
            'loop')
    masked = {variant.name: count_operations_of_a_form.cost_of_a_form(
                  express_parallel_form.parallel_form(variant, AXES, slots), sizes)
              for variant in (LINEAR_ATTENTION, RETENTION, MAMBA_2)}
    require(masked['Linear attention'].scalar_operations == 0,
            'the masked form with no decay runs on the tensor cores alone')
    doubled = count_operations_of_a_form.cost_of_a_form(
        express_parallel_form.parallel_form(LINEAR_ATTENTION, AXES, slots),
        {**sizes, 'x': 8192})
    require(doubled.total_operations()
            == 4 * masked['Linear attention'].total_operations(),
            'the masked form grows with the square of the tokens')


def check_the_ut_transform_computes_the_delta_rules() -> None:
    for variant in PUBLISHED_VARIANTS:
        if variant.write is not StateWrite.DELTA:
            continue
        operands = operands_of(variant, sizes={'x': 13, 'h': 2, 'k': 8, 'd': 4})
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        for chunk in (1, 3, 5, 13):
            require(largest_difference(run_recurrences_in_torch.delta_rule_over_chunks(
                        operands, chunk), expected) < TOLERANCE,
                    f'the UT transform over chunks of {chunk} tokens computes '
                    f'{variant.name}')


CHECKS = (
    check_every_loop_computes_the_recurrence,
    check_every_masked_form_computes_the_recurrence,
    check_a_delta_write_has_no_masked_form,
    check_the_passes_carry_the_state_between_passes,
    check_the_chunkwise_form_holds_at_every_chunk_size,
    check_the_summaries_form_a_monoid,
    check_the_registry_computes_the_scan_of_kimi_k3,
    check_the_counts_of_the_forms,
    check_the_ut_transform_computes_the_delta_rules,
)


def report_each_check() -> int:
    started = time.perf_counter()
    failures = 0
    for check in CHECKS:
        try:
            check()
            print(f'ok      {check.__name__}')
        except Exception as error:  # noqa: BLE001 - every failure is reported
            failures += 1
            print(f'FAILED  {check.__name__}: {type(error).__name__}: {error}')
    print(f'{len(CHECKS) - failures} of {len(CHECKS)} linear attention checks passed '
          f'in {time.perf_counter() - started:.1f} s')
    return failures


def main() -> int:
    return 1 if report_each_check() else 0


if __name__ == '__main__':
    sys.exit(main())

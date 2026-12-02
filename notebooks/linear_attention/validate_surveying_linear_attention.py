# Claude Opus 5.5 (1M context), effort 40.
'''Check every claim the prose of `SurveyingLinearAttention.ipynb` makes, in the order
the notebook makes them.

    python notebooks/linear_attention/validate_surveying_linear_attention.py

The notebook holds the prose, the figures and the tables, and this script holds the
checks, as the website notebooks and their validators do. It prints one line per check
and exits non-zero on a failure, in the shape of
`linear_attention/validate_linear_attention.py`, which checks the forms in general where
this script checks the numbers the notebook states. Every morphism is evaluated by
`notebooks/caching/mamba/evaluate_numerically.py` and compared with a PyTorch
computation.
'''
from __future__ import annotations

import pathlib
import sys
import time

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

import torch  # noqa: E402

import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import para.data_structure.Para as Para  # noqa: E402
import term_utilities.term_utilities as tutil  # noqa: E402

import linear_attention.algebra.count_operations_of_a_form as count_operations_of_a_form  # noqa: E402
import linear_attention.algebra.express_parallel_form as express_parallel_form  # noqa: E402
import linear_attention.algebra.express_recurrent_form as express_recurrent_form  # noqa: E402
import linear_attention.algebra.loop_the_pass_over_chunks as loop_the_pass_over_chunks  # noqa: E402
import linear_attention.algebra.state_monoid as state_monoid  # noqa: E402
from linear_attention.algebra.recurrence_variants import (  # noqa: E402
    DELTANET, GATED_DELTANET, GATED_LINEAR_ATTENTION, KIMI_DELTA_ATTENTION,
    LINEAR_ATTENTION, MAMBA_2, PUBLISHED_VARIANTS, RETENTION, RecurrenceAxes,
    StateDecay, StateWrite)

import notebooks.caching.linear_attention.causal_linear_attention as causal_linear_attention  # noqa: E402
import notebooks.caching.linear_attention.fold_the_earlier_tokens as fold_the_earlier_tokens  # noqa: E402
import notebooks.caching.linear_attention.run_passes_in_torch as run_passes_in_torch  # noqa: E402
import notebooks.caching.mamba.evaluate_numerically as evaluate_numerically  # noqa: E402
import notebooks.display.titled_blocks_as_boxes as titled_blocks_as_boxes  # noqa: E402
import notebooks.linear_attention.released_hybrid_models as released_hybrid_models  # noqa: E402
import notebooks.linear_attention.run_recurrences_in_torch as run_recurrences_in_torch  # noqa: E402
import notebooks.linear_attention.survey_quantities as survey_quantities  # noqa: E402
import notebooks.linear_attention.survey_tables as survey_tables  # noqa: E402
import notebooks.sota.KimiK3.declared_axes as kimi_axes  # noqa: E402
import notebooks.sota.KimiK3.delta_rule_scan as kimi_delta_rule_scan  # noqa: E402
from notebooks.linear_attention.declared_axes import (  # noqa: E402
    AXES, PASS_AXES, SMALL_SIZES, TWELVE_TOKENS, chunked_tokens, chunks, heads,
    kept_token, key_channels, new_slots, new_tokens, slots, tokens, value_channels)

TOLERANCE = 1e-12
ADDITIVE_VARIANTS = (LINEAR_ATTENTION, RETENTION, MAMBA_2, GATED_LINEAR_ATTENTION)
DELTA_VARIANTS = (DELTANET, GATED_DELTANET, KIMI_DELTA_ATTENTION)


class ClaimDoesNotHold(AssertionError):
    '''A claim of the notebook that this script finds false.'''


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise ClaimDoesNotHold(
            f'the notebook claims that {claim}, and it does not hold')


def largest_difference(one: torch.Tensor, other: torch.Tensor) -> float:
    return (one - other).abs().max().item()


def operands_of(variant, sizes=SMALL_SIZES, axes: RecurrenceAxes = AXES):
    return run_recurrences_in_torch.random_operands(
        variant, axes, sizes, torch.Generator().manual_seed(len(variant.name) + 7))


def evaluate(morphism, operands, sizes) -> torch.Tensor:
    return run_recurrences_in_torch.evaluate(morphism, operands, sizes)[0]


def shape_of(array: cat.Array) -> tuple[cat.Axis, ...]:
    return tuple(array.shape())


def check_softmax_attention_grows_with_the_square_of_the_tokens() -> None:
    core = survey_quantities.softmax_core()
    require(tuple(map(shape_of, core.dom()))
            == ((tokens, heads, key_channels), (tokens, heads, key_channels),
                (tokens, heads, value_channels))
            and tuple(map(shape_of, core.cod())) == ((tokens, heads, value_channels),),
            'the softmax core maps the queries, the keys and the values to the output')
    at = {count: count_operations_of_a_form.cost_of_a_form(
              core, survey_quantities.sizes_at(count)).total_operations()
          for count in (4096, 8192)}
    require(at[8192] == 4 * at[4096], 'doubling the tokens multiplies the work by four')


def check_the_keys_meet_the_values_first_from_129_tokens() -> None:
    require(survey_quantities.first_token_count_summing_keys_first() == 129,
            'absorb_linear_maps sums the keys with the values first from 129 tokens')
    require(not any(survey_quantities.sums_keys_with_values_first(
                        survey_quantities.reordered_at(
                            survey_quantities.unmasked_softmax(), count))
                    for count in (64, 4096, 65536)),
            'with the softmax between the products the order never changes')
    operations = survey_quantities.unmasked_operations(4096)
    form = survey_quantities.UnmaskedForm
    require(operations[form.SCORES_FIRST]
            == 32 * operations[form.KEYS_AND_VALUES_FIRST],
            'at 4,096 tokens the scores-first order takes 32 times the operations')
    sizes = {'x': 6, 'h': 2, 'k': 3, 'd': 4}
    operands = tuple(torch.randn(*shape, generator=torch.Generator().manual_seed(3),
                                 dtype=torch.float64)
                     for shape in ((6, 2, 3), (6, 2, 3), (6, 2, 4)))
    require(largest_difference(
                evaluate(survey_quantities.unmasked_scores_first(), operands, sizes),
                evaluate(survey_quantities.keys_and_values_first(), operands, sizes))
            < TOLERANCE, 'the two orders compute the same output')


def check_the_model_of_2020_divides_by_an_l1_norm() -> None:
    operators = [node.operator for node in tutil.type_search(
        cat.Broadcasted, causal_linear_attention.causal_linear_attention())]
    require(any(isinstance(operator, ops.L1Norm) for operator in operators)
            and not any(isinstance(operator, ops.SoftMax) for operator in operators),
            'an L1 norm stands where the softmax stood')


def check_the_recurrence_and_the_masked_form_agree() -> None:
    for variant in ADDITIVE_VARIANTS:
        operands = operands_of(variant)
        loop = evaluate(express_recurrent_form.recurrent_form(variant, AXES),
                        operands.in_order(), SMALL_SIZES)
        masked = evaluate(express_parallel_form.parallel_form(variant, AXES, slots),
                          operands.in_order(), SMALL_SIZES)
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        require(largest_difference(loop, masked) < TOLERANCE
                and largest_difference(loop, expected) < TOLERANCE,
                'the loop, the masked form and the PyTorch recurrence of '
                f'{variant.name} agree on ten tokens')
    loop_block, = [block for block in tutil.type_search(
                       cat.Block, express_recurrent_form.recurrent_form(
                           LINEAR_ATTENTION, AXES))
                   if block.block_tag.repetition == tokens.local_size()]
    require({shape_of(grab.size)
             for grab in tutil.type_search(Para.StreamGrab, loop_block)}
            == {(heads, key_channels, value_channels), (tokens, heads, value_channels)},
            'the loop carries the state over (h, k, d) and the output over (x, h, d)')


def check_both_passes_carry_the_state() -> None:
    operands = operands_of(LINEAR_ATTENTION)
    expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
        LINEAR_ATTENTION, operands)
    for pass_over_new_tokens in (
            express_recurrent_form.recurrent_pass_carrying_the_state(
                LINEAR_ATTENTION, PASS_AXES, kept_token),
            express_parallel_form.parallel_pass_carrying_the_state(
                LINEAR_ATTENTION, PASS_AXES, new_slots, kept_token)):
        run = run_recurrences_in_torch.run_in_passes(
            pass_over_new_tokens, operands, (4, 3, 1, 2), SMALL_SIZES, 'xnew')
        require(largest_difference(run.output, expected) < TOLERANCE,
                'a pass run over 4, 3, 1 and 2 new tokens computes the model')
        require(tuple(run.caches.entries['c{S}'].shape) == (4, 2, 3, 4),
                'a pass appends one state per pass')
        require([shape_of(grab.size) for grab in
                 loop_the_pass_over_chunks.cache_seeds_of(pass_over_new_tokens)]
                == [(kept_token, heads, key_channels, value_channels)],
                'a pass loads one state over the kept token')


def check_the_bytes_of_one_layer_of_kimi_k3() -> None:
    layer = survey_quantities.kimi_k3_layer_bytes()
    require(layer.delta_layer == 6_512_640 and layer.latent_per_token == 1_152
            and layer.multi_head_per_token == 49_152,
            'a delta attention layer keeps 6,512,640 bytes, a latent attention layer '
            '1,152 per token and a multi-head layer 49,152 per token')
    require(layer.latent_keeps_more_from() == 5654,
            'a latent attention layer keeps more bytes than a delta attention layer '
            'from 5,654 tokens')
    require(layer.multi_head_keeps_more_from() == 133,
            'a multi-head layer keeps more bytes than a delta attention layer from 133 '
            'tokens')


def check_the_summaries_form_a_monoid() -> None:
    sizes = TWELVE_TOKENS
    for variant in ADDITIVE_VARIANTS:
        summary = state_monoid.summary_of_the_tokens(variant, PASS_AXES, new_slots)
        product = state_monoid.combined_summaries(variant, AXES)
        operands = operands_of(variant, sizes)

        def summary_of(start: int, stop: int):
            return run_recurrences_in_torch.evaluate(
                summary, operands.tokens(start, stop).in_order()[1:],
                {**sizes, 'xnew': stop - start})

        def times(later, earlier):
            return run_recurrences_in_torch.evaluate(product, (*earlier, *later), sizes)

        def agree(one, other) -> bool:
            return all(largest_difference(a, b) < TOLERANCE for a, b in zip(one, other))

        first, middle, last = summary_of(0, 5), summary_of(5, 9), summary_of(9, 12)
        unit = run_recurrences_in_torch.evaluate(
            state_monoid.unit_summary(variant, AXES), (), sizes)
        require(agree(summary_of(0, 12), times(last, times(middle, first))),
                f'the summary of {variant.name} is the product of the summaries of '
                'its runs')
        require(agree(times(last, times(middle, first)),
                      times(times(last, middle), first)),
                f'the product of {variant.name} is associative')
        require(agree(times(first, unit), first),
                f'the summary of no token of {variant.name} is the unit')
        require(agree(times(first, middle), times(middle, first))
                == (variant.decay is StateDecay.NONE),
                f'the product of {variant.name} commutes exactly when there is no '
                'decay')


def check_a_decay_per_key_channel_costs_more_scalar_work() -> None:
    sizes = survey_quantities.sizes_at(4096)
    per_head = count_operations_of_a_form.cost_of_a_form(
        express_parallel_form.parallel_form(MAMBA_2, AXES, slots), sizes)
    per_key_channel = count_operations_of_a_form.cost_of_a_form(
        express_parallel_form.parallel_form(GATED_LINEAR_ATTENTION, AXES, slots), sizes)
    require(per_key_channel.scalar_operations > 3 * per_head.scalar_operations,
            'at 4,096 tokens a decay per key channel takes more than three times the '
            'scalar operations of a decay per head')


def check_the_delta_loops() -> None:
    axes = RecurrenceAxes(tokens=kimi_axes.x, heads=kimi_axes.j,
                          key_channels=kimi_axes.d, value_channels=kimi_axes.z)
    sizes = {'x': 7, 'j': 2, 'd': 3, 'z': 4}
    operands = operands_of(KIMI_DELTA_ATTENTION, sizes, axes)
    require(largest_difference(
                evaluate(express_recurrent_form.recurrent_form(
                             KIMI_DELTA_ATTENTION, axes),
                         operands.in_order(), sizes),
                evaluate(kimi_delta_rule_scan.delta_rule_scan(),
                         (operands.queries, operands.keys, operands.values,
                          operands.log_decays.exp(), operands.strengths), sizes))
            < TOLERANCE, 'the loop from the registries computes the scan of Kimi K3')
    for variant in DELTA_VARIANTS:
        operands = operands_of(variant)
        require(largest_difference(
                    evaluate(express_recurrent_form.recurrent_form(variant, AXES),
                             operands.in_order(), SMALL_SIZES),
                    run_recurrences_in_torch.recurrence_one_token_at_a_time(
                        variant, operands)) < TOLERANCE,
                f'the loop of {variant.name} agrees with the PyTorch recurrence')


def check_the_recall_experiment() -> None:
    errors = survey_quantities.recall_errors()
    additive = [result.every_pair for result in errors[StateWrite.ADDITIVE]]
    delta = [result.every_pair for result in errors[StateWrite.DELTA]]
    require(all(one < other for one, other in zip(delta, additive)),
            'the delta write returns every key with a smaller mean error')
    require(additive[-1] > 2 and max(delta) < 1.5,
            'after 512 pairs the additive write errs by more than twice the values, '
            'and the delta write stays below one and a half times')
    at_the_key_width = survey_quantities.RECALL_PAIR_COUNTS.index(
        survey_quantities.RECALL_KEY_WIDTH)
    require(0.9 < additive[at_the_key_width] < 1.1,
            'the error of the additive write reaches the size of the values at 64 '
            'pairs, the number of key channels')
    require(all(result.newest_quarter < result.oldest_quarter
                for result in errors[StateWrite.DELTA][2:]),
            'from 16 pairs the delta write returns the newest pairs better than the '
            'oldest')


def check_the_chunkwise_forms() -> None:
    split = express_parallel_form.DecayInTheScores.SPLIT_INTO_FACTORS
    figure = survey_quantities.chunkwise_of_the_parallel_pass(
        GATED_LINEAR_ATTENTION, split)
    require(not list(tutil.type_search(Para.CacheGrab, figure))
            and len(list(tutil.type_search(Para.StreamGrab, figure))) == 2,
            'the chunkwise form holds no cache seed and carries the state and the '
            'output')
    for variant in PUBLISHED_VARIANTS:
        operands = operands_of(variant, TWELVE_TOKENS)
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        forms = [survey_quantities.chunkwise_of_the_recurrent_pass(variant)]
        if variant.write is StateWrite.ADDITIVE:
            forms.append(
                survey_quantities.chunkwise_of_the_parallel_pass(variant, split))
        for form in forms:
            for chunk in (1, 3, 4, 12):
                require(largest_difference(
                            evaluate(form, operands.in_order(),
                                     {**TWELVE_TOKENS, 'c': 12 // chunk,
                                      'xnew': chunk}),
                            expected) < TOLERANCE,
                        f'the chunkwise form of {variant.name} holds over chunks of '
                        f'{chunk}')


def check_the_chunkwise_form_of_the_pass_of_2020() -> None:
    epsilon = causal_linear_attention.EPSILON.uid._name.to_bodies()
    sizes = {'m': 5, 'h': 2, 'k': 3, 'd': 4, epsilon: 0}
    generator = torch.Generator().manual_seed(0)
    model = causal_linear_attention.causal_linear_attention()
    hidden = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    weights = run_passes_in_torch.random_weights(model, {**sizes, 'x': 12}, generator)
    whole = run_passes_in_torch.run_the_model(
        model, {**sizes, 'x': 12}, hidden, weights)
    chunkwise = run_passes_in_torch.with_sizes_bound(
        loop_the_pass_over_chunks.chunkwise_form(
            fold_the_earlier_tokens.pass_carrying_running_sums(), new_tokens, chunks,
            chunked_tokens, 'chunks'), {epsilon: 0})
    linear_weights = {name: evaluate_numerically.LinearValues(
                          weight=weights[run_passes_in_torch.slot_of_the_weight(name)])
                      for name in ('W^{Q}', 'W^{K}', 'W^{V}', 'W^{O}')}
    for chunk in (1, 3, 4, 12):
        output, = evaluate_numerically.evaluate_a_pass(
            chunkwise, (hidden,), linear_weights,
            {**sizes, 'c': 12 // chunk, 'xnew': chunk},
            evaluate_numerically.CachesBetweenPasses())
        require(largest_difference(output, whole) < TOLERANCE,
                f'the pass of 2020 over chunks of {chunk} tokens computes the model')


def check_the_counts_of_the_forms() -> None:
    for count in (4096, 65536):
        costs = survey_quantities.form_costs(count)
        loop = costs[survey_quantities.ONE_TOKEN_AT_A_TIME]
        split = costs[survey_quantities.CHUNKS_WITH_THE_DECAY_SPLIT]
        between = costs[survey_quantities.CHUNKS_WITH_THE_DECAY_BETWEEN_TOKENS]
        require(18 * split.sequential_steps < loop.sequential_steps
                < 20 * split.sequential_steps,
                f'at {count:,} tokens the chunks divide the steps in sequence by about '
                'nineteen')
        require(split.total_operations() * loop.sequential_steps
                > 20 * loop.total_operations() * split.sequential_steps,
                f'at {count:,} tokens a step of the chunks holds over twenty times the '
                'operations of a step of the loop')
        require(5 * split.scalar_operations < between.scalar_operations,
                f'at {count:,} tokens splitting the decay cuts the scalar operations '
                'of the chunks by more than five times')
        require(0.5e6 < loop.total_operations() / loop.sequential_steps < 2e6,
                f'at {count:,} tokens each step of the loop offers about a million '
                'operations')
    costs = survey_quantities.form_costs(65536)
    require(costs[survey_quantities.EVERY_TOKEN_AT_ONCE].total_operations()
            > 500 * costs[
                survey_quantities.CHUNKS_WITH_THE_DECAY_SPLIT].total_operations(),
            'at 65,536 tokens every token at once takes over five hundred times the '
            'operations of the chunks')
    require(costs[survey_quantities.EVERY_TOKEN_AT_ONCE].sequential_steps == 10,
            'every token at once takes ten steps in sequence')


def check_the_ut_transform() -> None:
    for variant in DELTA_VARIANTS:
        operands = operands_of(variant, {'x': 13, 'h': 2, 'k': 8, 'd': 4})
        expected = run_recurrences_in_torch.recurrence_one_token_at_a_time(
            variant, operands)
        require(all(largest_difference(
                        run_recurrences_in_torch.delta_rule_over_chunks(
                            operands, chunk),
                        expected) < TOLERANCE for chunk in (1, 3, 5, 13)),
                f'the UT transform computes {variant.name} over every chunk size')
        log_decays = operands.log_decays_per_key_channel()
        span = slice(0, 3)
        transition = run_recurrences_in_torch.chunk_transition(
            operands.keys[span, 0], operands.values[span, 0],
            operands.strengths[span, 0], log_decays[span, 0])
        token_by_token = run_recurrences_in_torch.transition_token_by_token(
            operands.keys[span, 0], operands.strengths[span, 0], log_decays[span, 0])
        low_rank = torch.diag(log_decays[span, 0].sum(0).exp()) - transition.transition
        require(largest_difference(transition.transition, token_by_token) < TOLERANCE
                and torch.linalg.matrix_rank(low_rank).item() == 3,
                f'the transition of three tokens of {variant.name} is the diagonal of '
                'its decay minus a matrix of rank three')


def check_the_released_models() -> None:
    gibi = 2 ** 30
    kimi = released_hybrid_models.released_model_named('Kimi K3')
    layer = survey_quantities.kimi_k3_layer_bytes()
    require(kimi.bytes_of_one_linear_layer() == layer.delta_layer
            and kimi.softmax_bytes_per_token == layer.latent_per_token
            and kimi.linear_layers == survey_quantities.KIMI_K3_DELTA_LAYERS,
            'the row of Kimi K3 agrees with the sizes of notebooks/sota/KimiK3/')
    require(abs(kimi.bytes_kept(2 ** 20) / gibi - 27.4) < 0.05
            and abs(kimi.bytes_kept_with_every_layer_softmax(2 ** 20) / gibi - 104.625)
            < 1e-9,
            'Kimi K3 keeps 27.4 GiB at 2^20 tokens against 104.6 with every layer '
            'latent attention')
    require(round(survey_quantities.bytes_kept_by_kimi_k3(
                survey_quantities.KimiK3Layout.EVERY_LAYER_DELTA, 1) / 2 ** 20) == 578,
            'with every layer delta attention Kimi K3 keeps 578 MiB at any length')
    every_state = [model.linear_layers * model.bytes_of_one_linear_layer()
                   for model in released_hybrid_models.RELEASED_MODELS]
    require(max(every_state) < gibi,
            'the states of every released model take under one gibibyte')
    reference = [model for model in released_hybrid_models.RELEASED_MODELS
                 if model.is_reference]
    require([model.name for model in reference] == ['MiniMax-M2']
            and reference[0].linear_layers == 0,
            'MiniMax-M2 is the reference row and uses softmax attention at every layer')
    ratios = {model.name: model.linear_layers / model.softmax_layers
              for model in released_hybrid_models.RELEASED_MODELS
              if model.softmax_layers and model.linear_layers}
    require(ratios['Qwen3-Next-80B-A3B'] == 3 and ratios['Nemotron 3 Ultra'] == 4
            and ratios['MiniMax-M1'] == 7 and ratios['Granite 4.0-H-Small'] == 9,
            'the hybrids place three, four, seven or nine linear layers per softmax '
            'layer')
    require(survey_quantities.bytes_kept_by_kimi_k3(
                survey_quantities.KimiK3Layout.AS_RELEASED, 5654)
            < survey_quantities.bytes_kept_by_kimi_k3(
                survey_quantities.KimiK3Layout.EVERY_LAYER_LATENT, 5654)
            and survey_quantities.bytes_kept_by_kimi_k3(
                survey_quantities.KimiK3Layout.AS_RELEASED, 5653)
            > survey_quantities.bytes_kept_by_kimi_k3(
                survey_quantities.KimiK3Layout.EVERY_LAYER_LATENT, 5653),
            'Kimi K3 as released keeps fewer bytes than every layer latent attention '
            'from 5,654 tokens')


def check_the_tables_compare_against_standard_attention() -> None:
    tables = (survey_tables.unmasked_operations_table(),
              survey_tables.kimi_k3_layer_table(),
              survey_tables.form_cost_table(4096), survey_tables.form_cost_table(65536),
              survey_tables.released_models_table(), survey_tables.mechanisms_table())
    require(all(sum(row.is_reference for row in table.rows) == 1
                and table.rows[0].is_reference for table in tables),
            'every table opens with one row of standard attention')
    require(all(word[:1].isupper() or not word[:1].isalpha() for table in tables
                for word in table.title.split()
                if word not in ('of', 'at', 'by', 'between', 'over', 'and', 'in', 'a',
                                'beside')),
            'every table title is in title case')


def check_the_figures_draw_the_titled_blocks_as_boxes() -> None:
    chunkwise = survey_quantities.chunkwise_of_the_parallel_pass(
        GATED_LINEAR_ATTENTION, express_parallel_form.DecayInTheScores.BETWEEN_THE_TOKENS)
    boxed = titled_blocks_as_boxes.titled_blocks_as_boxes(
        chunkwise, survey_quantities.BOX_NAMES)
    boxes = [node.operator for node in tutil.type_search(cat.Broadcasted, boxed)
             if isinstance(node.operator, ops.BlockOperator)]
    require(sorted(box.name.to_bodies() for box in boxes)
            == sorted(survey_quantities.BOX_NAMES.values())
            and boxed.dom() == chunkwise.dom() and boxed.cod() == chunkwise.cod(),
            'the chunkwise figure draws its four titled blocks as boxes with the '
            'domain and codomain of the form')
    require(all(titled_blocks_as_boxes.title_of(inner) != titled_blocks_as_boxes
                .title_of(box.block)
                for box in boxes
                for inner in tutil.type_search(cat.Block, box.block.body)),
            'the body of each box holds no block with the title of the box')


def check_seven_mechanisms_are_pairs() -> None:
    pairs = {variant.name: (variant.decay, variant.write)
             for variant in PUBLISHED_VARIANTS}
    require(len(pairs) == 7
            and pairs['Kimi Delta Attention'] == (StateDecay.PER_KEY_CHANNEL,
                                                  StateWrite.DELTA)
            and pairs['Retention'] == (StateDecay.CONSTANT_PER_HEAD,
                                       StateWrite.ADDITIVE),
            'seven mechanisms are pairs of a decay and a write')


CHECKS = (
    check_softmax_attention_grows_with_the_square_of_the_tokens,
    check_the_keys_meet_the_values_first_from_129_tokens,
    check_the_model_of_2020_divides_by_an_l1_norm,
    check_the_recurrence_and_the_masked_form_agree,
    check_both_passes_carry_the_state,
    check_the_bytes_of_one_layer_of_kimi_k3,
    check_the_summaries_form_a_monoid,
    check_a_decay_per_key_channel_costs_more_scalar_work,
    check_the_delta_loops,
    check_the_recall_experiment,
    check_the_chunkwise_forms,
    check_the_chunkwise_form_of_the_pass_of_2020,
    check_the_counts_of_the_forms,
    check_the_ut_transform,
    check_the_released_models,
    check_the_tables_compare_against_standard_attention,
    check_the_figures_draw_the_titled_blocks_as_boxes,
    check_seven_mechanisms_are_pairs,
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
    print(f'{len(CHECKS) - failures} of {len(CHECKS)} checks of the survey passed in '
          f'{time.perf_counter() - started:.1f} s')
    return failures


def main() -> int:
    return 1 if report_each_check() else 0


if __name__ == '__main__':
    sys.exit(main())

# Claude Fable 5.2, effort low.
'''Check every claim `notebooks/website/modern/AmazonErgo.ipynb` makes about the
quantised Amazon Ergo.

    python notebooks/sota/AmazonErgo/validate_quantised_amazon_ergo.py

The quantised model is `quantised_whole_model.ergo_quantised`, the BF16 checkpoint as
`modeling_ergo.py` of `transformers` runs it. Each check compares the listing of a part
of the quantised model, printed by `agent_display`, with the listing written here, or
reads the quantisations recorded beside the model. The listings were written from the
lines of the reference cited by `quantised_whole_model.POLICY_ROWS`.
`bf16_checkpoint_tensor_formats.json` beside the model records the datatype of the
tensors of the checkpoint. No check evaluates the expression on numbers.

The last five checks read `released_quantisation_levels`, which states the MXFP8 and
the MXFP4 checkpoint as two more levels. `mxfp8_checkpoint_tensor_formats.json` and
`checkpoint_tensor_formats.json` record the tensors of those two checkpoints, and
`released_mxfp8_config.json` and `released_config.json` their configurations.
'''
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import agent_display  # noqa: E402
import caching.algebra.cache_contents as cache_contents  # noqa: E402
import data_structure.Category as cat  # noqa: E402
import quantization.algebra.strip_quantisations as strip_quantisations  # noqa: E402
import quantization.data_structure.Quantization as Quantization  # noqa: E402

import notebooks.sota.AmazonErgo.layer_stack as layer_stack  # noqa: E402
import notebooks.sota.AmazonErgo.mixture_of_experts as mixture_of_experts  # noqa: E402
import notebooks.sota.AmazonErgo.operator_explanations as operator_explanations  # noqa: E402
import notebooks.sota.AmazonErgo.quantised_whole_model as quantised_whole_model  # noqa: E402
import notebooks.sota.AmazonErgo.released_quantisation_levels as released_quantisation_levels  # noqa: E402,E501
import notebooks.sota.AmazonErgo.whole_model as whole_model  # noqa: E402
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text  # noqa: E402,E501

QUANTISED: cat.Morphism = quantised_whole_model.ergo_quantised
BF16_TENSOR_FORMATS: dict[str, dict[str, object]] = json.loads(
    (pathlib.Path(__file__).parent / 'bf16_checkpoint_tensor_formats.json').read_text(
        encoding='utf-8'))['tensors']

CHECKPOINT_TENSOR_OF_A_WEIGHT: dict[str, str] = {
    'E': 'tok_embeddings.weight',
    'W^{L}': 'output.weight',
    'W^{Q}': 'layers.N.attention.wqkv.weight',
    'W^{K}': 'layers.N.attention.wqkv.weight',
    'W^{V}': 'layers.N.attention.wqkv.weight',
    'W^{O}': 'layers.N.attention.wo.weight',
    'W^{Ud}': 'layers.0.feed_forward.up.weight',
    'W^{Dd}': 'layers.0.feed_forward.down.weight',
    'W^{R}': 'layers.N.feed_forward.gate_kernel',
    'W^{U}': 'layers.N.feed_forward.up_proj',
    'W^{D}': 'layers.N.feed_forward.down_proj',
    'W^{Us}': 'layers.N.feed_forward.shared_up_proj',
    'W^{Ds}': 'layers.N.feed_forward.shared_down_proj',
    mixture_of_experts.EXPERT_GAIN_NAME:
        'layers.N.feed_forward.expert_output_norm.scale',
    mixture_of_experts.ROUTER_BIAS_NAME: 'layers.N.feed_forward.router_bias',
    layer_stack.ATTENTION_GATE_NAME: 'layers.N.post_attention_residual.scale',
    layer_stack.FEED_FORWARD_GATE_NAME: 'layers.N.post_ffn_residual.scale',
}
'''The tensor of the checkpoint holding each weight of the expression, by the names of
`conversion_mapping.py` of `transformers`.'''
DATATYPE_OF_THE_CHECKPOINT = {'BF16': 'BF16', 'F32': 'FP32'}

FOLDER = pathlib.Path(__file__).parent
EXPERT_TENSORS: tuple[str, str] = (
    'layers.N.feed_forward.up_proj', 'layers.N.feed_forward.down_proj')
EXPERT_SCALE_TENSORS: tuple[str, str] = (
    'layers.N.feed_forward.up_proj_scale', 'layers.N.feed_forward.down_proj_scale')
VALUES_READ_BY_AN_EXPERT_PROJECTION: dict[str, int] = {
    'layers.N.feed_forward.up_proj': 8192, 'layers.N.feed_forward.down_proj': 4096}
'''The size of the axis each projection of a routed expert contracts with its
operand, which is the last axis of its tensor in the BF16 checkpoint.'''
VALUES_UNDER_ONE_SCALE = 32
VALUES_OF_AN_EXPERT_PROJECTION = 256 * 8192 * 4096
STORED_EXPERT_PROJECTIONS: dict[str, tuple[str, int]] = {
    'bf16': ('BF16', 1), 'mxfp8': ('F8_E4M3', 1), 'mxfp4': ('U8', 2)}
'''The datatype each checkpoint stores a projection of the routed experts in, and
how many values one element of that datatype holds.'''


def tensor_formats_of(file: str) -> dict[str, dict[str, object]]:
    return json.loads((FOLDER / file).read_text(encoding='utf-8'))['tensors']


class ClaimDoesNotHold(AssertionError):
    '''A claim of the notebook that the quantised expression does not meet.'''


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise ClaimDoesNotHold(claim)


def listed_operations(term: cat.Morphism) -> list[str]:
    '''The operations of `term` as `agent_display` lists them, one line for each,
    with the quantisation of every result.'''
    return [line.strip() for line in agent_display.listing(term).splitlines()
            if line.strip().startswith('%')]


def body_of(name: str) -> cat.Morphism:
    return whole_model.part_named(name, QUANTISED).operator.block


def require_listing(term: cat.Morphism, expected: list[str], named: str) -> None:
    listed = listed_operations(term)
    require(listed == expected, f'{named} runs {listed}')


def check_every_wire_carries_a_quantisation() -> None:
    '''Every wire of the quantised model, of its CausalSlide and of its cached pass
    carries a quantisation, and every operator of the model has a rule.'''
    for term in (QUANTISED, quantised_whole_model.ergo_quantised_slid,
                 quantised_whole_model.cached_ergo_quantised):
        bare = quantised_whole_model.unquantised_weaves(term)
        require(not bare, f'{len(bare)} wires carry no quantisation')
    without = quantised_whole_model.operators_without_a_rule()
    require(not without, f'the operators {without} have no rule')


def check_the_quantisations_come_off_again() -> None:
    '''Taking the quantisations off the quantised model gives the operations of the
    model in the reals, with no cast left.'''
    require(listed_operations(quantised_whole_model.ergo_without_quantisations)
            == listed_operations(whole_model.ergo),
            'the model without its quantisations is not the model in the reals')


def check_the_hidden_state_is_fp32_and_a_branch_returns_bf16() -> None:
    '''The embedding writes FP32. A gated residual normalises the FP32 hidden state in
    FP32 and rounds the result to BF16 once, in front of its sublayer. The sublayer
    returns BF16, the output is read into FP32 and normalised in FP32, the box
    of the residual gate returns FP32, and the two products and the sum mixing the
    output with the hidden state are FP32.'''
    require_listing(whole_model.part_titled(text.EMBEDDING_TITLE, QUANTISED),
                    ['%1 = Embedding<E>(%0[x]) : FP32[x, {m}]'], 'the embedding')
    require_listing(whole_model.part_titled(text.RESIDUAL_TITLE, QUANTISED), [
        r'%2 = Linear<\rho^{A}>() : FP32[{m}]',
        r'%3, %4 = BlockOperator<RGate>(%2[{m}]) : FP32[{m}], FP32[{m}]',
        r'%5 = Normalize<RMSNorm>(%0[x, {m}]) : FP32[x, {m}]',
        r'%6 = TypeConvert<cast>(%5[x, m]) : BF16[x, m]',
        r'%7 = BlockOperator<SWA>(%6[{x}, {m}]) : BF16[{x}, {m}]',
        r'%8 = TypeConvert<cast>(%7[x, m]) : FP32[x, m]',
        r'%9 = Normalize<RMSNorm>(%8[x, {m}]) : FP32[x, {m}]',
        r'%10 = Einops(%3[m], %9[x, m]) : FP32[x, m]',
        r'%11 = Einops(%4[m], %0[x, m]) : FP32[x, m]',
        r'%1 = AdditionOp<+>(%10[x, m], %11[x, m]) : FP32[x, m]',
    ], 'the gated residual')
    require_listing(body_of(layer_stack.RESIDUAL_GATE_BOX), [
        r'%1 = Arithmetic<\sigma>(%0[m]) : FP32[m]',
        r'%2 = Arithmetic<\sqrt{1 + \sigma}\, e^{-s^{+} / 2}>(%0[m]) : FP32[m]',
    ], 'the residual gate')


def check_the_attention_holds_no_cast_of_the_hidden_state() -> None:
    '''Sliding window attention reads the hidden state already rounded to BF16, so its
    three projections read one array and the box holds no cast. The normalised heads,
    the turned heads, the keys and the values read back, the core and the output
    projection are BF16.'''
    require_listing(body_of('SWA'), [
        r'%2 = Linear<W^{Q}>(%0[x, {m}]) : BF16[x, {h}, {g}, {a}]',
        r'%3 = Normalize<RMSNorm>(%2[x, h, g, {a}]) : BF16[x, h, g, {a}]',
        r'%4 = BlockOperator<Rot>(%3[{x}, h, g, {a}]) : BF16[{x}, h, g, {a}]',
        r'%5 = Linear<W^{K}>(%0[x, {m}]) : BF16[x, {h}, {a}]',
        r'%6 = Normalize<RMSNorm>(%5[x, h, {a}]) : BF16[x, h, {a}]',
        r'%7 = BlockOperator<Rot>(%6[{x}, h, {a}]) : BF16[{x}, h, {a}]',
        r'%8 = View<\mathrm{Window}>(%7[x, h, a]) : BF16[x, w|x, h, a]   via '
        r'\mathrm{Window}',
        r'%9 = Linear<W^{V}>(%0[x, {m}]) : BF16[x, {h}, {a}]',
        r'%10 = View<\mathrm{Window}>(%9[x, h, a]) : BF16[x, w|x, h, a]   via '
        r'\mathrm{Window}',
        r'%11 = BlockOperator<CoreW>(%4[x, {h}, {g}, {a}], %8[x, {w|x}, {h}, '
        r'{a}], %10[x, {w|x}, {h}, {a}]) : BF16[x, {h}, {g}, {a}]',
        r'%1 = Linear<W^{O}>(%11[x, {h}, {g}, {a}]) : BF16[x, {m}]',
    ], 'sliding window attention')


def check_the_rotation_and_the_softmax_run_in_fp32() -> None:
    '''The rotary box reads the pairs into FP32, turns them with its FP32 table and
    rounds the channels back to BF16. The core takes its scores and scales them in
    BF16, takes the softmax in FP32, rounds the weights to BF16 and sums the values in
    BF16, as `eager_attention_forward` does.'''
    require_listing(body_of('Rot'), [
        r'%2 = PairsAsComplex(%0[x, {a}]) : Com[x, {t}]',
        r'%3 = TypeConvert<cast>(%2[x, t]) : Com[x, t]',
        r'%4 = Rotary<\mathrm{RoPE}>() : Com[{x}, {t}]',
        r'%5 = Einops(%3[x, t], %4[x, t]) : Com[x, t]',
        r'%6 = Decomplex(%5[x, {t}]) : FP32[x, {a}]',
        r'%1 = TypeConvert<cast>(%6[x, a]) : BF16[x, a]',
    ], 'the rotary box')
    require_listing(body_of('CoreW'), [
        r'%4 = Einops(%0[h, g, {a}], %1[w|x, h, {a}]) : BF16[h, g, w|x]',
        r'%5 = Arithmetic<x / \sqrt{\lvert a \rvert}>(%4[h, g, w|x]) : BF16[h, g, w|x]',
        r'%6 = TypeConvert<cast>(%5[h, g, w|x]) : FP32[h, g, w|x]',
        r'%7 = SoftMax(%6[h, g, {w|x}]) : FP32[h, g, {w|x}]',
        r'%8 = TypeConvert<cast>(%7[h, g, w|x]) : BF16[h, g, w|x]',
        r'%3 = Einops(%8[h, g, {w|x}], %2[{w|x}, h, a]) : BF16[h, g, a]',
    ], 'the core of a sliding window layer')


def check_the_router_accumulates_in_fp32_and_returns_bf16_gates() -> None:
    '''The router reads the BF16 hidden state, returns FP32 from its projection,
    computes its scores, its choice and its gates in FP32, and rounds the scaled
    gates to BF16.'''
    require_listing(body_of(mixture_of_experts.GATE_BOX), [
        r'%2 = Linear<W^{R}>(%0[{m}]) : FP32[{e}]',
        r'%3 = Arithmetic<\sigma>(%2[e]) : FP32[e]',
        r'%4 = Linear<\mathrm{bias}>() : FP32[{e}]',
        r'%5 = AdditionOp<+>(%3[e], %4[e]) : FP32[e]',
        r'%6 = TopK(%5[{e}]) : FP32[{k/e}]',
        r'%7 = Arithmetic<\mathbbm{1}_{x > 0}>(%6[k/e]) : FP32[k/e]',
        r'%8 = Select(%7[{k/e}], %3[{e}]) : FP32[{k/e}]',
        r'%9 = L1Norm<L^{1}>(%8[{k/e}]) : FP32[{k/e}]',
        r'%10 = Arithmetic<\lambda x>(%9[k/e]) : FP32[k/e]',
        r'%1 = TypeConvert<cast>(%10[k/e]) : BF16[k/e]',
    ], 'the router')


def check_the_experts_normalise_in_fp32_and_the_mixture_sums_in_fp32() -> None:
    '''A routed expert projects and applies its activation in BF16, normalises and
    multiplies by its gain in FP32, and rounds the result to BF16. The sum under the
    gates is FP32 and is rounded to BF16, and the BF16 output of the shared expert is
    added to it in BF16.'''
    require_listing(body_of(mixture_of_experts.MIXTURE_BOX), [
        r'%2 = BlockOperator<Gate>(%0[{m}]) : BF16[{k/e}]',
        r'%3 = Linear<W^{U}>(%0[{m}]) : BF16[{k/e}, {f}]',
        r'%4 = Arithmetic<\mathrm{ReLU}^{2}>(%3[k/e, f]) : BF16[k/e, f]',
        r'%5 = Linear<W^{D}>(%4[k/e, {f}]) : BF16[k/e, {k/e}, {m}]',
        r'%6 = View<\mathrm{Diagonal}>(%5[k/e, k/e, m]) : BF16[k/e, m]',
        r'%7 = TypeConvert<cast>(%6[k/e, m]) : FP32[k/e, m]',
        r'%8 = Normalize<RMSNorm>(%7[k/e, {m}]) : FP32[k/e, {m}]',
        r'%9 = Linear<\gamma>() : FP32[{k/e}, {m}]',
        r'%10 = Einops(%8[k/e, m], %9[k/e, m]) : FP32[k/e, m]',
        r'%11 = TypeConvert<cast>(%10[k/e, m]) : BF16[k/e, m]',
        r'%12 = Einops(%2[{k/e}], %11[{k/e}, m]) : FP32[m]',
        r'%13 = TypeConvert<cast>(%12[m]) : BF16[m]',
        r'%14 = Linear<W^{Us}>(%0[{m}]) : BF16[{s}]',
        r'%15 = Arithmetic<\mathrm{ReLU}^{2}>(%14[s]) : BF16[s]',
        r'%16 = Linear<W^{Ds}>(%15[{s}]) : BF16[{m}]',
        r'%17 = Normalize<RMSNorm>(%16[{m}]) : BF16[{m}]',
        r'%1 = AdditionOp<+>(%13[m], %17[m]) : BF16[m]',
    ], 'the mixture of experts')


def check_the_output_head_returns_fp32_logits() -> None:
    '''The final normalisation is FP32, the output head rounds the hidden state to the
    BF16 of its weight, and the logits are FP32.'''
    require_listing(whole_model.part_titled(text.OUTPUT_TITLE, QUANTISED), [
        r'%2 = Normalize<RMSNorm>(%0[x, {m}]) : FP32[x, {m}]',
        r'%3 = TypeConvert<cast>(%2[x, m]) : BF16[x, m]',
        r'%1 = Linear<W^{L}>(%3[x, {m}]) : FP32[x, {v}]',
    ], 'the output head')
    logits, = QUANTISED.cod()
    require(Quantization.quantisation_of(logits.datatype) == Quantization.FP32,
            f'the logits are {logits.datatype}')


def check_every_weight_is_read_at_the_datatype_of_the_checkpoint() -> None:
    '''Every weight of the expression is read at the datatype the BF16 checkpoint
    stores its tensor in: FP32 for the embedding, the residual gates, the gain after
    the routed experts and the correction bias, and BF16 for every projection. The
    router weight is the one weight a module holds at another quantisation.'''
    read = {name: quantisation.form.value
            for name, quantisation in quantised_whole_model.WEIGHT_QUANTISATIONS.items()}
    stored = {
        operator_explanations.table_key(name): DATATYPE_OF_THE_CHECKPOINT[
            BF16_TENSOR_FORMATS[tensor]['dtype']]
        for name, tensor in CHECKPOINT_TENSOR_OF_A_WEIGHT.items()}
    require(read == stored,
            f'read and stored differ at {sorted(set(read.items()) ^ set(stored.items()))}')
    require(sorted(name for name, form in read.items() if form == 'FP32')
            == sorted(map(operator_explanations.table_key,
                          quantised_whole_model.FP32_WEIGHT_NAMES)),
            'the FP32 weights are others')
    require(list(quantised_whole_model.MODULE_QUANTISATIONS)
            == [operator_explanations.table_key(
                quantised_whole_model.ROUTER_WEIGHT_NAME)],
            'another weight is held by its module at another quantisation')


def check_the_casts_of_the_model() -> None:
    '''The model writes 14 casts from BF16 to FP32 and 17 from FP32 to BF16, counted as
    written operations, and no cast between two other formats.'''
    counts = dict(quantised_whole_model.cast_counts())
    require(counts == {('BF16', 'FP32'): 14, ('FP32', 'BF16'): 17}, f'the casts {counts}')


def check_every_cache_holds_bf16() -> None:
    '''In the quantised pass over new tokens every cache holds BF16.'''
    formats = {
        Quantization.quantisation_of(cache.cod()[0].datatype)
        for cache in cache_contents.caches_in_the_order_they_run(
            quantised_whole_model.cached_ergo_quantised)}
    require(formats == {Quantization.BF16}, f'the caches hold {formats}')


def check_every_weight_role_names_its_quantisation() -> None:
    '''The role of every weight of the quantised page names the quantisation the
    weight is read at, and the roles of the two projections of the routed experts
    name the MXFP4 of the first checkpoint.'''
    roles = quantised_whole_model.quantised_operator_roles()
    missing = sorted(name for name in quantised_whole_model.WEIGHT_QUANTISATIONS
                     if name not in roles or 'bits' not in roles[name].role)
    require(not missing, f'the roles of {missing} name no quantisation')
    in_mxfp4 = sorted(name for name, role in roles.items() if 'MXFP4' in role.role)
    require(in_mxfp4 == sorted(map(
        operator_explanations.table_key,
        quantised_whole_model.WEIGHTS_IN_MXFP4_IN_THE_FIRST_CHECKPOINT)),
        f'the roles naming MXFP4 are {in_mxfp4}')


def check_the_three_checkpoints_differ_in_the_routed_experts_alone() -> None:
    '''The three checkpoints store every tensor outside the projections of the routed
    experts and their scales in one datatype and one shape, read from the headers of
    all 65 shards of each. The MXFP8 checkpoint
    stores a projection as E4M3 values and the MXFP4 checkpoint as two values to a
    byte, each with one scale byte for every 32 values read by the projection.'''
    formats = {checkpoint.level.identifier: tensor_formats_of(
                   checkpoint.tensor_formats_file)
               for checkpoint in released_quantisation_levels.CHECKPOINTS}
    quantised = (*EXPERT_TENSORS, *EXPERT_SCALE_TENSORS)
    shared = {identifier: {name: entry for name, entry in tensors.items()
                           if name not in quantised}
              for identifier, tensors in formats.items()}
    require(shared['mxfp8'] == shared['mxfp4'],
            'the MXFP8 and the MXFP4 checkpoint differ outside the routed experts')
    differing = sorted(name for name, entry in shared['bf16'].items()
                       if shared['mxfp8'][name] != entry)
    require(not differing, f'the BF16 checkpoint stores {differing} otherwise')
    for identifier, (datatype, values_per_element) in STORED_EXPERT_PROJECTIONS.items():
        for tensor, scale in zip(EXPERT_TENSORS, EXPERT_SCALE_TENSORS):
            read = VALUES_READ_BY_AN_EXPERT_PROJECTION[tensor]
            stored = formats[identifier][tensor]
            require(stored['dtype'] == datatype
                    and math.prod(stored['shape']) * values_per_element
                    == VALUES_OF_AN_EXPERT_PROJECTION,
                    f'{identifier} stores {tensor} as {stored}')
            if identifier == 'bf16':
                require(scale not in formats[identifier],
                        'the BF16 checkpoint holds a scale')
                continue
            require(stored['shape'][-1] * values_per_element == read,
                    f'{identifier} stores {tensor} with the shape {stored["shape"]}')
            scales = formats[identifier][scale]
            require(scales['dtype'] == 'U8'
                    and scales['shape'][-1] * VALUES_UNDER_ONE_SCALE == read,
                    f'{identifier} stores {scale} as {scales}')


def check_the_configurations_name_the_levels() -> None:
    '''The configuration of the MXFP8 checkpoint names the method `mxfp8`, the
    activation scheme `dynamic` and the weight block `[1, 32]`, and that of the MXFP4
    checkpoint names the method `mxfp4` alone.'''
    mxfp8 = json.loads((FOLDER / 'released_mxfp8_config.json').read_text(
        encoding='utf-8'))['quantization_config']
    mxfp4 = json.loads((FOLDER / 'released_config.json').read_text(
        encoding='utf-8'))['quantization_config']
    require(mxfp8 == {'quant_method': 'mxfp8', 'activation_scheme': 'dynamic',
                      'weight_block_size': [1, 32]}, f'the MXFP8 configuration {mxfp8}')
    require(mxfp4 == {'quant_method': 'mxfp4'}, f'the MXFP4 configuration {mxfp4}')


def check_every_level_differs_in_the_expert_projections_alone() -> None:
    '''The three levels are BF16, MXFP8 and MXFP4. Every weight outside the two
    projections of the routed experts is read at one quantisation at all three, and
    the two projections are read at the format of the checkpoint of the level.'''
    require([level.identifier for level in released_quantisation_levels.LEVELS]
            == ['bf16', 'mxfp8', 'mxfp4'], 'the levels are others')
    reference = dict(quantised_whole_model.WEIGHT_QUANTISATIONS)
    for checkpoint in released_quantisation_levels.CHECKPOINTS:
        read = released_quantisation_levels.forms_at(
            checkpoint.level.identifier).whole.weight_quantisations
        expected = {**reference, **{
            key: checkpoint.expert_weights
            for key in released_quantisation_levels.EXPERT_PROJECTION_KEYS}}
        require(dict(read) == expected,
                f'the level {checkpoint.level.title} reads other weights')
    require([Quantization.format_name(checkpoint.expert_weights)
             for checkpoint in released_quantisation_levels.CHECKPOINTS]
            == ['BF16', 'MXFP8', 'MXFP4'], 'the expert projections are read otherwise')


def check_both_block_scaled_levels_round_the_operand_of_each_expert_projection() -> None:
    '''At the MXFP8 and the MXFP4 level a cast to MXFP8 stands in front of each
    projection of a routed expert, and each projection returns BF16. The mixture of
    the two levels runs the same operations, and the casts of each differ from those
    of the BF16 level in those two casts alone.'''
    def mixture_at(identifier: str) -> list[str]:
        return listed_operations(whole_model.part_named(
            mixture_of_experts.MIXTURE_BOX,
            released_quantisation_levels.forms_at(identifier).whole.morphism,
        ).operator.block)

    bf16, mxfp8, mxfp4 = map(mixture_at, ('bf16', 'mxfp8', 'mxfp4'))
    require(mxfp4 == mxfp8, f'the mixture of the MXFP4 level runs {mxfp4}')
    require(mxfp8[:6] == [
        r'%2 = BlockOperator<Gate>(%0[{m}]) : BF16[{k/e}]',
        r'%3 = TypeConvert<cast>(%0[m]) : MXFP8[m]',
        r'%4 = Linear<W^{U}>(%3[{m}]) : BF16[{k/e}, {f}]',
        r'%5 = Arithmetic<\mathrm{ReLU}^{2}>(%4[k/e, f]) : BF16[k/e, f]',
        r'%6 = TypeConvert<cast>(%5[k/e, f]) : MXFP8[k/e, f]',
        r'%7 = Linear<W^{D}>(%6[k/e, {f}]) : BF16[k/e, {k/e}, {m}]',
    ], f'the mixture of the MXFP8 level runs {mxfp8}')
    require(len(mxfp8) == len(bf16) + 2,
            f'the mixture of the MXFP8 level holds {len(mxfp8)} operations')
    counts = {level.identifier: dict(
                  released_quantisation_levels.cast_counts_at(level.identifier))
              for level in released_quantisation_levels.LEVELS}
    rounded = {**counts['bf16'], ('BF16', 'MXFP8'): 2}
    require(counts['mxfp8'] == rounded and counts['mxfp4'] == rounded,
            f'the casts of the levels are {counts}')
    require([Quantization.format_name(checkpoint.expert_operands)
             for checkpoint in released_quantisation_levels.CHECKPOINTS]
            == ['BF16', 'MXFP8', 'MXFP8'], 'the operands are read otherwise')


def check_the_full_attention_core_and_the_dense_mlp() -> None:
    '''The core of a full attention layer takes its scores and their scale in BF16,
    its softmax in FP32 and the product with the values in BF16, as the core of a
    sliding window layer does. The dense MLP of layer 0 projects and applies its
    activation in BF16. Every index of the model is INT64.'''
    require_listing(body_of('Core'), [
        r'%4 = Einops(%0[h, g, {a}], %1[r|x, h, {a}]) : BF16[h, g, r|x]',
        r'%5 = Arithmetic<x / \sqrt{\lvert a \rvert}>(%4[h, g, r|x]) : BF16[h, g, r|x]',
        r'%6 = TypeConvert<cast>(%5[h, g, r|x]) : FP32[h, g, r|x]',
        r'%7 = SoftMax(%6[h, g, {r|x}]) : FP32[h, g, {r|x}]',
        r'%8 = TypeConvert<cast>(%7[h, g, r|x]) : BF16[h, g, r|x]',
        r'%3 = Einops(%8[h, g, {r|x}], %2[{r|x}, h, a]) : BF16[h, g, a]',
    ], 'the core of full attention')
    require_listing(body_of('MLP'), [
        r'%2 = Linear<W^{Ud}>(%0[{m}]) : BF16[{d}]',
        r'%3 = Arithmetic<\mathrm{ReLU}^{2}>(%2[d]) : BF16[d]',
        r'%1 = Linear<W^{Dd}>(%3[{d}]) : BF16[{m}]',
    ], 'the dense MLP')
    identifiers, = QUANTISED.dom()
    require(Quantization.quantisation_of(identifiers.datatype) == Quantization.INT64,
            f'the token identifiers are {identifiers.datatype}')
    require(quantised_whole_model.RELEASED_POLICY.integers == Quantization.INT64,
            'the indices of the policy are another format')


def check_every_level_comes_off_to_the_model_in_the_reals() -> None:
    '''At every level each wire of the model, of its CausalSlide and of its cached
    pass carries a quantisation, every cache holds BF16, taking the quantisations
    off the model gives the operations of the model in the reals, and the roles of
    the two projections of the routed experts name the checkpoint of the level.'''
    in_the_reals = listed_operations(whole_model.ergo)
    for checkpoint in released_quantisation_levels.CHECKPOINTS:
        identifier = checkpoint.level.identifier
        forms = released_quantisation_levels.forms_at(identifier)
        for term in (forms.whole.morphism, forms.slid, forms.cached):
            bare = quantised_whole_model.unquantised_weaves(term)
            require(not bare, f'{identifier}: {len(bare)} wires carry no quantisation')
        require(listed_operations(strip_quantisations.strip_quantisations(
                    forms.whole.morphism)) == in_the_reals,
                f'the level {identifier} does not come off to the model in the reals')
        held = {Quantization.quantisation_of(cache.cod()[0].datatype)
                for cache in cache_contents.caches_in_the_order_they_run(forms.cached)}
        require(held == {Quantization.BF16}, f'{identifier}: the caches hold {held}')
        if checkpoint is released_quantisation_levels.BF16_CHECKPOINT:
            continue
        sentence = (f'The checkpoint {checkpoint.repository} holds it in '
                    f'{Quantization.format_name(checkpoint.expert_weights)}:')
        naming = sorted(
            name for name, role
            in released_quantisation_levels.operator_roles_at(identifier).items()
            if sentence in role.role)
        require(naming == sorted(released_quantisation_levels.EXPERT_PROJECTION_KEYS),
                f'{identifier}: the roles naming the checkpoint are {naming}')


CHECKS: tuple[Callable[[], None], ...] = (
    check_every_wire_carries_a_quantisation,
    check_the_quantisations_come_off_again,
    check_the_hidden_state_is_fp32_and_a_branch_returns_bf16,
    check_the_attention_holds_no_cast_of_the_hidden_state,
    check_the_rotation_and_the_softmax_run_in_fp32,
    check_the_router_accumulates_in_fp32_and_returns_bf16_gates,
    check_the_experts_normalise_in_fp32_and_the_mixture_sums_in_fp32,
    check_the_output_head_returns_fp32_logits,
    check_every_weight_is_read_at_the_datatype_of_the_checkpoint,
    check_the_casts_of_the_model,
    check_every_cache_holds_bf16,
    check_every_weight_role_names_its_quantisation,
    check_the_three_checkpoints_differ_in_the_routed_experts_alone,
    check_the_configurations_name_the_levels,
    check_every_level_differs_in_the_expert_projections_alone,
    check_both_block_scaled_levels_round_the_operand_of_each_expert_projection,
    check_the_full_attention_core_and_the_dense_mlp,
    check_every_level_comes_off_to_the_model_in_the_reals,
)


def report_each_check() -> int:
    '''Every check, with one line printed for each and a line of totals, returning how
    many of them failed.'''
    started = time.perf_counter()
    failures = 0
    for check in CHECKS:
        try:
            check()
            print(f'ok      {check.__name__}', flush=True)
        except Exception as error:  # noqa: BLE001 - every failure is reported
            failures += 1
            print(f'FAILED  {check.__name__}: {type(error).__name__}: {error}', flush=True)
    print(f'{len(CHECKS) - failures} of {len(CHECKS)} checks of the quantised Amazon Ergo '
          f'passed in {time.perf_counter() - started:.0f} s')
    return failures


def main() -> int:
    return 1 if report_each_check() else 0


if __name__ == '__main__':
    sys.exit(main())

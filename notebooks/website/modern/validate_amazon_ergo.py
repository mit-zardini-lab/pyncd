# Claude Fable 5.2, effort low.
'''Check every claim `notebooks/website/modern/AmazonErgo.ipynb` makes about Amazon
Ergo.

    python notebooks/website/modern/validate_amazon_ergo.py

The notebook is public facing and holds the prose and the figures alone. The claims live
here, one `check_` function per claim, in the order the notebook makes them: the axes
and the ends of the model, the parameter counts, the layer plan, the gated residual,
the rotary embedding, the reads of the earlier tokens and the CausalSlide, the
attention, the feed-forward maps and the output head, the tables of the inspection
boxes, the pass over new tokens and its caches, and the page of eight variants. The
script prints one line per check and the time the run took, and it exits non-zero on a
failure.

Four checks compare the listing of a box, printed by `agent_display`, with the listing
written here, so a change to the wiring of the residual gate, the router, the routed
experts, the rotary box or an attention core fails a check. Two checks compare formulas
on numbers in `numpy` and evaluate no expression. `check_the_product_of_pairs_is_the_
rotation_of_the_reference` turns random vectors the way `apply_rotary_pos_emb` of the
reference turns them and by the product of complex pairs stated by the rotary box.
`check_the_residual_factor_is_the_reference_factor` compares the factor of the hidden
state as the reference writes it with the factor written by the expression. No check
evaluates the expression on numbers, because `torch_compile` holds no rule for
`dst.Rotary` or for a complete `TopK`.

Three data files stand beside the model in `notebooks/sota/AmazonErgo/`.
`released_config.json` is the `config.json` of the checkpoint, and the sizes and the
layer plan are checked against it. `checkpoint_tensor_formats.json` records the datatype
and the shape of every tensor of the checkpoint, and the parameter count and the
number formats are checked against it. `router_correction_bias_ranges.json` records
the correction biases of the checkpoint per layer.
'''
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import sys
import time
from collections.abc import Callable

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import advanced_axis_dynamics.data_structure.AffineGuards as AffineGuards  # noqa: E402
import agent_display  # noqa: E402
import caching.data_structure.Caching as Caching  # noqa: E402
import data_structure.Category as cat  # noqa: E402
import data_structure.Numeric as nm  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import data_structure.Term as fd  # noqa: E402
import deepseek.data_structure as dst  # noqa: E402
import quantization.algebra.strip_quantisations as strip_quantisations  # noqa: E402
import quantization.processing.quantise_model as quantise_model  # noqa: E402
import term_utilities.term_utilities as tutil  # noqa: E402

import notebooks.display.explain_cached_reads as explain_cached_reads  # noqa: E402
import notebooks.display.explain_reindexings as explain_reindexings  # noqa: E402
import notebooks.display.notebook_diagrams as notebook_diagrams  # noqa: E402
import notebooks.display.sota_figures as figures  # noqa: E402
import notebooks.sota.AmazonErgo.assemble_page_variants as assemble_page_variants  # noqa: E402
import notebooks.sota.AmazonErgo.attention_modes as attention_modes  # noqa: E402
import notebooks.sota.AmazonErgo.declared_axes as declared_axes  # noqa: E402
import notebooks.sota.AmazonErgo.derive_cached_amazon_ergo as derive_cached_amazon_ergo  # noqa: E402,E501
import notebooks.sota.AmazonErgo.feed_forward as feed_forward  # noqa: E402
import notebooks.sota.AmazonErgo.grouped_query_attention as grouped_query_attention  # noqa: E402,E501
import notebooks.sota.AmazonErgo.layer_stack as layer_stack  # noqa: E402
import notebooks.sota.AmazonErgo.mixture_of_experts as mixture_of_experts  # noqa: E402
import notebooks.sota.AmazonErgo.operator_explanations as operator_explanations  # noqa: E402
import notebooks.sota.AmazonErgo.quantised_whole_model as quantised_whole_model  # noqa: E402,E501
import notebooks.sota.AmazonErgo.released_constants as released_constants  # noqa: E402
import notebooks.sota.AmazonErgo.released_quantisation_levels as released_quantisation_levels  # noqa: E402,E501
import notebooks.sota.AmazonErgo.slide_causal_reads as slide_causal_reads  # noqa: E402
import notebooks.sota.AmazonErgo.whole_model as whole_model  # noqa: E402
from notebooks.display.explain_operators import shows_whole_formula  # noqa: E402
from notebooks.sota.DeepSeekV41Flash.construction_idioms import axes  # noqa: E402
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text  # noqa: E402,E501

MODEL: cat.Morphism = whole_model.ergo
DECODE: cat.Morphism = slide_causal_reads.ergo_slid
CACHED: cat.Morphism = derive_cached_amazon_ergo.cached_ergo
ASSIGNED_SIZES: dict[str, int] = whole_model.released_assigned_sizes()
PAGE = assemble_page_variants.page_settings(figures.DiagramMode.HTML)
VARIANTS = assemble_page_variants.page_variants(PAGE)
PACKAGE = pathlib.Path(__file__).resolve().parents[2] / 'sota/AmazonErgo'
BIAS_RANGES = PACKAGE / 'router_correction_bias_ranges.json'
RELEASED_CONFIG: dict[str, object] = json.loads(
    (PACKAGE / 'released_config.json').read_text(encoding='utf-8'))
'''The `config.json` of `Amazon-FMR/Ergo` at the commit `746d7568105a`, read on
2026-12-02.'''
TENSOR_FORMATS: dict[str, dict[str, object]] = json.loads(
    (PACKAGE / 'checkpoint_tensor_formats.json').read_text(encoding='utf-8'))['tensors']

RELEASED_AXIS_SIZES: dict[str, int] = {
    'm': RELEASED_CONFIG['hidden_size'],
    'h': RELEASED_CONFIG['num_key_value_heads'],
    'g': (RELEASED_CONFIG['num_attention_heads']
          // RELEASED_CONFIG['num_key_value_heads']),
    't': RELEASED_CONFIG['head_dim'] // 2,
    'w': RELEASED_CONFIG['local_attention_window'],
    'e': RELEASED_CONFIG['num_experts'],
    'k': RELEASED_CONFIG['num_experts_per_tok'],
    'f': RELEASED_CONFIG['moe_intermediate_size'],
    's': RELEASED_CONFIG['shared_intermediate_size'],
    'd': RELEASED_CONFIG['first_dense_intermediate_size'],
    'v': RELEASED_CONFIG['vocab_size']}
LAYERS: int = RELEASED_CONFIG['num_hidden_layers']
GLOBAL_ATTENTION_EVERY_N_LAYERS: int = RELEASED_CONFIG['global_attention_every_n_layers']
DENSE_LAYERS = tuple(range(RELEASED_CONFIG['num_dense_blocks']))
VALUES_PACKED_IN_A_BYTE_OF_MXFP4 = 2
TOTAL_PARAMETERS = 1_105_550_917_632
PARAMETERS_RUN_FOR_ONE_TOKEN = 54_766_551_040
KEYS_AND_VALUES_PER_TOKEN = 1024 + 1024
REFERENCE_FACTOR_OF_THE_HIDDEN_STATE = r'e^{-\ln(1 + e^{x}) / 2} \sqrt{1 + \sigma(x)}'
'''The factor `sqrt(1 + sigmoid(x)) exp(-softplus(x) / 2)` of `ErgoResidualGate.forward`
as the expression prints it.'''
FEWEST_POSITIVE_BIASES = 127
ROTATION_TRIALS = 64


class ClaimDoesNotHold(AssertionError):
    '''A claim of the notebook that the expression does not meet.'''


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise ClaimDoesNotHold(claim)


def size_of(axis: str) -> int:
    return ASSIGNED_SIZES[axis]


def evaluated_size(axis: cat.Axis) -> int:
    '''The released size of `axis`, whose size may be a sum or a product of the sizes
    the configuration assigns.'''
    size = axis.local_size()
    return nm.evaluate_integer(size, {
        symbol: ASSIGNED_SIZES[symbol.uid._name.to_bodies()]
        for symbol in nm.free_symbols(size)})


def shape_of(array: cat.Array) -> tuple[cat.Axis, ...]:
    return tuple(array.shape())


def boxes_named(short_name: str, term: object) -> tuple[cat.Broadcasted, ...]:
    return tuple(node for node in tutil.type_search(cat.Broadcasted, term)
                 if whole_model.is_box_named(node, short_name))


def body_of(name: str, term: cat.Morphism) -> cat.Morphism:
    return whole_model.part_named(name, term).operator.block


def nodes_with[O: cat.Operator](kind: type[O], term: object) -> tuple[cat.Broadcasted, ...]:
    return tuple(node for node in tutil.type_search(cat.Broadcasted, term)
                 if isinstance(node.operator, kind))


def linear_maps_named(name: str, term: object) -> tuple[cat.Broadcasted, ...]:
    return tuple(node for node in nodes_with(ops.Linear, term)
                 if node.operator.name.to_bodies() == name)


def weight_names(term: object) -> set[str]:
    return {node.operator.name.to_bodies() for node in nodes_with(ops.Linear, term)}


def bodies_of(name: str) -> str:
    '''The text a table keys a name by, from its LaTeX.'''
    return fd.DynamicName.from_str(name).to_bodies()


def views_named(name: str, operations: tuple[cat.Broadcasted, ...]
                ) -> tuple[cat.Broadcasted, ...]:
    return tuple(node for node in operations
                 if isinstance(node.operator, ops.View) and node.operator.name is not None
                 and node.operator.name.to_bodies() == name)


def operations_outside_boxes(term: object) -> tuple[cat.Broadcasted, ...]:
    '''The operations of `term` that no box of it holds, with each box itself.'''
    match term:
        case cat.Broadcasted():
            return (term,)
        case cat.Composed(content=parts) | cat.ProductOfMorphisms(content=parts):
            return tuple(node for part in parts for node in operations_outside_boxes(part))
        case cat.Block(body=body):
            return operations_outside_boxes(body)
    return ()


def operators_other_than_views(term: cat.Morphism) -> collections.Counter:
    return collections.Counter(
        (type(node.operator).__name__,
         None if getattr(node.operator, 'name', None) is None
         else node.operator.name.to_bodies())
        for node in quantise_model.operations_of(term)
        if not isinstance(node.operator, ops.View))


def sublayer_kinds(term: object) -> list[str]:
    '''The kind of every sublayer `term` runs, in order, with every repeated block
    written out as many times as it repeats.'''
    kinds = {attention_modes.FULL_BOX: 'full', attention_modes.WINDOW_BOX: 'window',
             feed_forward.DENSE_BOX: 'dense', mixture_of_experts.MIXTURE_BOX: 'mixture'}
    match term:
        case cat.Composed(content=parts) | cat.ProductOfMorphisms(content=parts):
            return [kind for part in parts for kind in sublayer_kinds(part)]
        case cat.Block(body=body, block_tag=block_tag):
            return sublayer_kinds(body) * block_tag.repetition._value
        case cat.Broadcasted(operator=ops.BlockOperator(name=name)) if name is not None:
            kind = kinds.get(name.to_bodies())
            return [kind] if kind is not None else []
    return []


def listed_operations(term: cat.Morphism) -> list[str]:
    '''The operations of `term` as `agent_display` lists them, one line for each, which
    states every operator, its name, the wires it reads and the axes it consumes.'''
    return [line.strip() for line in agent_display.listing(term).splitlines()
            if line.strip().startswith('%')]


def as_sent(term: cat.Morphism, settings: notebook_diagrams.DiagramSettings
            ) -> cat.Morphism:
    presented = notebook_diagrams.present_each_side(term, settings)
    sent, _, _ = notebook_diagrams.package_auxiliary(presented, settings)
    return sent


def variant(identifier: str) -> notebook_diagrams.PageVariant:
    return next(entry for entry in VARIANTS if entry.identifier == identifier)


# ==========================================================================
# Reading the figures, and the model.
# ==========================================================================
def check_the_model_reads_identifiers_and_returns_logits() -> None:
    '''The model reads the identifier of each token and returns one logit per token and
    vocabulary entry.'''
    require(axes(MODEL) == ([['x']], [['x', 'v']]),
            f'the model reads and returns {axes(MODEL)}')
    tokens, = MODEL.dom()
    require(isinstance(tokens.datatype, cat.Natural),
            f'the model reads {tokens.datatype}')


def check_the_axes_have_the_released_sizes() -> None:
    '''The axes of the table take the sizes of the configuration, a head holds 128
    channels, and the distance axis is as long as the prompt.'''
    differing = {name: ASSIGNED_SIZES.get(name) for name, size
                 in RELEASED_AXIS_SIZES.items() if ASSIGNED_SIZES.get(name) != size}
    require(not differing and len(RELEASED_AXIS_SIZES) == len(whole_model.RELEASED_SIZES),
            f'the model sizes {differing} otherwise than released_config.json')
    require(evaluated_size(declared_axes.a) == 128,
            f'a head holds {evaluated_size(declared_axes.a)} channels')
    require(declared_axes.r.local_size() == declared_axes.x.local_size(),
            'the distance axis is not as long as the prompt')


def check_the_constants_are_named_symbols() -> None:
    '''Each constant of the table is a named symbol of the model.'''
    symbols = set(tutil.type_search(nm.FreeNumeric, MODEL))
    missing = [constant.symbol.to_latex() for constant in
               released_constants.RELEASED_CONSTANTS if constant.symbol not in symbols]
    require(not missing, f'the model holds no {missing}')


def check_two_axes_hold_a_value_at_some_positions() -> None:
    '''The distance axis `r|x` and the window axis `w|x` each carry the affine form
    `i_x - i_s >= 0` over the query axis.'''
    for axis in (grouped_query_attention.distances, grouped_query_attention.window_slots):
        require(isinstance(axis, AffineGuards.AffineSparseAxis)
                and tuple(axis.guides) == (declared_axes.x,)
                and axis.stride == nm.Integer(-1)
                and axis.guide_strides == (nm.Integer(1),),
                f'{axis.uid._name.to_bodies()} carries no form i_x - i_s >= 0')


def parameters_of_one_attention() -> int:
    hidden, heads, group, head = (size_of('m'), size_of('h'), size_of('g'),
                                  evaluated_size(declared_axes.a))
    joint_projection = (heads * group + 2 * heads) * head * hidden
    output_projection = heads * group * head * hidden
    head_gains = 2 * head
    return joint_projection + output_projection + head_gains


def parameters_of_one_mixture(experts_counted: int) -> int:
    '''The parameters of a mixture with `experts_counted` of its routed experts: the
    two projections and the gain of each, the router, and the shared expert with its
    gain. The correction bias is a buffer and is not counted.'''
    hidden = size_of('m')
    routed = experts_counted * (2 * size_of('f') * hidden + hidden)
    router = hidden * size_of('e')
    shared = 2 * size_of('s') * hidden + hidden
    return routed + router + shared


def parameters_outside_the_mixtures_and_the_embedding() -> int:
    hidden = size_of('m')
    norms_and_gates_of_a_layer = 4 * hidden + 2 * hidden
    return (LAYERS * (parameters_of_one_attention() + norms_and_gates_of_a_layer)
            + 2 * size_of('d') * hidden + hidden + size_of('v') * hidden)


def layers_holding(name: str) -> int:
    '''The number of layers whose tensors `checkpoint_tensor_formats.json` records
    under `name`: one for a tensor of layer 0, the 63 mixtures for a tensor of the
    mixture of experts, and every layer for the rest.'''
    if not name.startswith('layers.'):
        return 1
    if name.startswith('layers.0.'):
        return len(DENSE_LAYERS)
    if '.feed_forward.' in name:
        return LAYERS - len(DENSE_LAYERS)
    return LAYERS


def parameters_stored_in_the_checkpoint() -> int:
    '''The parameters of the tensors of the checkpoint, from their shapes. A byte of an
    MXFP4 projection holds two values. The scale bytes of those projections and the
    correction biases, which the reference holds as buffers, are not parameters.'''
    total = 0
    for name, tensor in TENSOR_FORMATS.items():
        if name.endswith('_scale') or name.endswith('router_bias'):
            continue
        packed = (VALUES_PACKED_IN_A_BYTE_OF_MXFP4 if tensor['dtype'] == 'U8' else 1)
        total += layers_holding(name) * packed * math.prod(tensor['shape'])
    return total


def check_the_parameter_counts_of_the_model_card() -> None:
    '''The sizes of the expression give 1,105,550,917,632 parameters, which is the
    number of parameters in the tensors of the checkpoint and which the model card
    rounds to 1.1 trillion. Counting 8 routed experts per mixture and the output head,
    and leaving out the embedding table, gives 54,766,551,040, which rounds to the 55
    billion of the card. The card does not say which parameters it counts as active,
    so the second count is one convention that gives its number.'''
    mixtures = LAYERS - len(DENSE_LAYERS)
    outside = parameters_outside_the_mixtures_and_the_embedding()
    total = (outside + size_of('v') * size_of('m')
             + mixtures * parameters_of_one_mixture(size_of('e')))
    run = outside + mixtures * parameters_of_one_mixture(size_of('k'))
    require((total, run) == (TOTAL_PARAMETERS, PARAMETERS_RUN_FOR_ONE_TOKEN),
            f'{total} parameters, of which {run} run for one token')
    stored = parameters_stored_in_the_checkpoint()
    require(stored == total, f'the checkpoint stores {stored} parameters, not {total}')
    require((round(total / 1e11), round(run / 1e9)) == (11, 55),
            f'{total / 1e12:.2f} trillion and {run / 1e9:.1f} billion')


# ==========================================================================
# The layer plan and the gated residual.
# ==========================================================================
def check_the_stack_holds_sixty_four_layers() -> None:
    '''The layer stack holds 64 layers, 16 of full attention and 48 of a sliding
    window.'''
    stack = layer_stack.layer_stack
    count = layer_stack.layer_count(stack)
    full = layer_stack.runs_of_blocks_titled(text.FULL_TITLE, stack)
    window = layer_stack.runs_of_blocks_titled(text.WINDOW_TITLE, stack)
    require((count, full, window) == (LAYERS, 16, 48),
            f'the stack holds {count} layers, {full} full and {window} sliding window')


def check_the_layer_plan_is_the_released_plan() -> None:
    '''Layer `i` attends fully where `i + 1` is a multiple of 4 and through the window
    otherwise, and layer 0 alone holds the dense MLP.'''
    kinds = sublayer_kinds(layer_stack.layer_stack)
    plan = tuple(zip(kinds[0::2], kinds[1::2]))
    released = tuple(
        ('window' if (layer + 1) % GLOBAL_ATTENTION_EVERY_N_LAYERS else 'full',
         'dense' if layer in DENSE_LAYERS else 'mixture') for layer in range(LAYERS))
    differing = [layer for layer, (drawn, wanted) in enumerate(zip(plan, released))
                 if drawn != wanted]
    require(len(plan) == LAYERS and not differing,
            f'the plan holds {len(plan)} layers and differs at layers {differing}')


def check_every_repeated_block_returns_its_domain() -> None:
    '''Every block of the plan returns the hidden state it reads.'''
    blocks = (layer_stack.first_layer, layer_stack.first_group,
              layer_stack.later_groups)
    require(all(block.dom() == block.cod() for block in blocks),
            f'the blocks read and return {[axes(block) for block in blocks]}')


def check_every_sublayer_is_normalised_before_and_after() -> None:
    '''A gated residual reads a weight over the channels into the residual gate box,
    normalises the hidden state, runs its sublayer and normalises the output. It
    then multiplies the normalised output by the first factor and the hidden state
    from before the first normalisation by the second, and adds the two products. A layer holds two of them, with two
    weights and one residual gate box.'''
    residual = whole_model.part_titled(text.RESIDUAL_TITLE, layer_stack.first_layer)
    require(listed_operations(residual) == [
        r'%2 = Linear<\rho^{A}>() : R[{m}]',
        r'%3, %4 = BlockOperator<RGate>(%2[{m}]) : R[{m}], R[{m}]',
        r'%5 = Normalize<RMSNorm>(%0[x, {m}]) : R[x, {m}]',
        r'%6 = BlockOperator<SWA>(%5[{x}, {m}]) : R[{x}, {m}]',
        r'%7 = Normalize<RMSNorm>(%6[x, {m}]) : R[x, {m}]',
        r'%8 = Einops(%3[m], %7[x, m]) : R[x, m]',
        r'%9 = Einops(%4[m], %0[x, m]) : R[x, m]',
        r'%1 = AdditionOp<+>(%8[x, m], %9[x, m]) : R[x, m]',
    ],
            f'the residual runs {listed_operations(residual)}')
    operations = operations_outside_boxes(layer_stack.first_layer)
    kinds = [type(node.operator).__name__ for node in operations
             if isinstance(node.operator, (ops.Normalize, ops.BlockOperator))]
    require(kinds == ['BlockOperator', 'Normalize', 'BlockOperator', 'Normalize'] * 2,
            f'layer 0 runs {kinds}')
    gates = [gate for name in (layer_stack.ATTENTION_GATE_NAME,
                               layer_stack.FEED_FORWARD_GATE_NAME)
             for gate in linear_maps_named(bodies_of(name), layer_stack.first_layer)]
    require(len(gates) == 2 and all(shape_of(gate.cod()[0]) == (declared_axes.m,)
                                    for gate in gates),
            f'layer 0 holds {len(gates)} residual gate weights')
    boxes = [node for node in operations
             if whole_model.is_box_named(node, layer_stack.RESIDUAL_GATE_BOX)]
    require(len(boxes) == 2 and boxes[0].operator == boxes[1].operator
            and axes(boxes[0]) == ([['m']], [['m'], ['m']]),
            f'layer 0 holds {len(boxes)} residual gate boxes')


def check_the_gate_multiplies_the_branch_and_the_factor_the_hidden_state() -> None:
    '''The residual gate box returns the sigmoid of the weight and the factor of the
    hidden state, both written from the weight. The mix is written out in a block
    titled Gated Sum, with no box around it: its first product reads the gate at the channel and the normalised
    output of the sublayer at the token and the channel, its second reads the factor
    and the hidden state the same way, and an addition joins the two.'''
    gate = layer_stack.RESIDUAL_GATE.operator.block
    require(listed_operations(gate) == [
        r'%1 = Arithmetic<\sigma>(%0[m]) : R[m]',
        r'%2 = Arithmetic<\sqrt{1 + \sigma}\, e^{-s^{+} / 2}>(%0[m]) : R[m]',
    ],
            f'the residual gate runs {listed_operations(gate)}')
    mix = layer_stack.mix_over_every_token()
    require(listed_operations(mix) == [
        r'%5 = Einops(%0[m], %2[x, m]) : R[x, m]',
        r'%6 = Einops(%1[m], %3[x, m]) : R[x, m]',
        r'%4 = AdditionOp<+>(%5[x, m], %6[x, m]) : R[x, m]',
    ],
            f'the mix runs {listed_operations(mix)}')
    boxed = [node for node in operations_outside_boxes(layer_stack.first_layer)
             if whole_model.is_box_named(node, 'Mix')]
    require(not boxed, 'the model still holds a box named Mix')
    titled = whole_model.part_titled(text.GATED_SUM_TITLE, layer_stack.first_layer)
    require(listed_operations(titled) == listed_operations(mix),
            f'the block titled Gated Sum runs {listed_operations(titled)}')


def operator_heads(term: cat.Morphism) -> list[str]:
    '''The operator of each operation of `term` with its name, in the order
    `agent_display` lists the operations, as `Linear<W^{L}>`.'''
    return [re.search(r'= (\w+(?:<[^(]*>)?)\(', line).group(1)
            for line in listed_operations(term)]


def gated_residual_heads(gate_weight: str, sublayer: str) -> list[str]:
    return [f'Linear<{gate_weight}>', 'BlockOperator<RGate>', 'Normalize<RMSNorm>',
            f'BlockOperator<{sublayer}>', 'Normalize<RMSNorm>', 'Einops', 'Einops',
            'AdditionOp<+>']


def layer_heads(attention: str, feed_forward: str) -> list[str]:
    return [*gated_residual_heads(layer_stack.ATTENTION_GATE_NAME, attention),
            *gated_residual_heads(layer_stack.FEED_FORWARD_GATE_NAME, feed_forward)]


def check_every_written_layer_holds_two_gated_residuals_and_nothing_else() -> None:
    '''The model is the embedding, the five layers written in its three blocks, the
    final normalisation and the output head, and holds no other operation outside a
    box. Every written layer is two gated residuals: a weight, the residual gate
    box, a normalisation, the sublayer, a normalisation, two products and an
    addition. In every gated residual the first product reads the first result of
    the residual gate box and the normalised output, the second reads the second
    result and the wire entering the residual, and the addition reads the two
    products.'''
    expected = ['Embedding<E>',
                *layer_heads('SWA', 'MLP'),
                *layer_heads('SWA', 'MoE'), *layer_heads('Full', 'MoE'),
                *layer_heads('SWA', 'MoE'), *layer_heads('Full', 'MoE'),
                'Normalize<RMSNorm>', 'Linear<W^{L}>']
    heads = operator_heads(whole_model.ergo)
    require(heads == expected, f'the model runs {heads}')
    lines = listed_operations(whole_model.ergo)
    wires = [re.findall(r'%\d+', line) for line in lines]
    entering = wires[0][0]
    for start in range(1, len(lines) - 2, 8):
        weight, gate, before, sublayer, after, first, second, added = wires[
            start:start + 8]
        require(gate[2] == weight[0] and before[1] == entering
                and sublayer[1] == before[0] and after[1] == sublayer[0]
                and first[1:] == [gate[0], after[0]]
                and second[1:] == [gate[1], entering]
                and sorted(added[1:]) == sorted([first[0], second[0]]),
                f'the gated residual at line {start} is wired {lines[start:start + 8]}')
        entering = added[0]
    require(wires[-2][1] == entering and wires[-1][1] == wires[-2][0],
            f'the model ends in {lines[-2:]}')


def check_no_linear_map_adds_a_bias_and_the_gate_is_a_sigmoid() -> None:
    '''No linear map of the model adds a bias, in any box. The first result of the
    residual gate box is the sigmoid of the weight, read from the formula of the
    operation and not from its name.'''
    biased = sorted(node.operator.name.to_bodies()
                    for node in nodes_with(ops.Linear, whole_model.ergo)
                    if node.operator.bias)
    require(not biased, f'the linear maps {biased} add a bias')
    gate, = {node.operator.formula
             for node in nodes_with(ops.Arithmetic, layer_stack.RESIDUAL_GATE)
             if node.operator.name.to_bodies() == bodies_of('\\sigma')}
    require(gate == nm.Sigmoid(nm.x), f'the gate is {gate.to_latex()}')


def check_the_table_of_constants_holds_the_released_values() -> None:
    '''The table of constants shows the rotary base, the epsilon of the
    normalisations and the scale of the gates of the configuration, and the epsilon
    of the router written in `modeling_ergo.py`.'''
    shown = {constant.symbol: constant.released_value
             for constant in released_constants.RELEASED_CONSTANTS}
    require(RELEASED_CONFIG['rope_theta'] == 10 ** 6
            and shown[released_constants.ROTARY_BASE] == '10^{6}',
            f'the rotary base is shown as {shown[released_constants.ROTARY_BASE]}')
    require(RELEASED_CONFIG['rms_norm_eps'] == 1e-12
            and shown[released_constants.NORM_EPSILON] == '10^{-12}',
            f'the epsilon is shown as {shown[released_constants.NORM_EPSILON]}')
    require(shown[released_constants.ROUTER_EPSILON] == '10^{-20}',
            f'the router epsilon is shown as {shown[released_constants.ROUTER_EPSILON]}')
    require(math.isclose(RELEASED_CONFIG['moe_routed_scaling_factor'], math.sqrt(8))
            and shown[released_constants.ROUTED_SCALE] == '\\sqrt{8}',
            f'the scale is shown as {shown[released_constants.ROUTED_SCALE]}')


def check_every_normalisation_adds_the_released_epsilon() -> None:
    '''Every RMS normalisation of the model adds the symbol `\\varepsilon` under its
    root, and the normalisation after the routed experts alone holds no gain of its
    own.'''
    norms = nodes_with(ops.Normalize, MODEL)
    other = [node.operator.epsilon.to_latex() for node in norms
             if node.operator.epsilon != released_constants.NORM_EPSILON]
    require(len(norms) >= 4 and not other, f'{len(norms)} normalisations, {other}')
    without_gain = [node for node in norms if not node.operator.gain]
    routed = whole_model.part_titled(text.EXPERTS_TITLE, mixture_of_experts.MIXTURE)
    require(without_gain == list(nodes_with(ops.Normalize, routed)),
            f'{len(without_gain)} normalisations hold no gain')


def check_the_residual_factor_is_the_reference_factor() -> None:
    '''The expression writes the factor of the hidden state as the reference writes it,
    `sqrt(1 + g) exp(-softplus(rho) / 2)` for the gate `g = sigmoid(rho)`. In the
    reals that factor is `sqrt(1 - g^2)`, so the squares of the two factors of a
    channel sum to one. A weight of zero gives the factors 0.5 and 0.866. The two
    forms are compared in FP64 on weights from -12 to 12, in `numpy`.'''
    weights = numpy.linspace(-12.0, 12.0, 481)
    gate = 1.0 / (1.0 + numpy.exp(-weights))
    reference = numpy.sqrt(1.0 + gate) * numpy.exp(-0.5 * numpy.log1p(numpy.exp(weights)))
    written = numpy.sqrt(1.0 - gate ** 2)
    require(numpy.allclose(reference, written, rtol=1e-9, atol=1e-12),
            f'the factors differ by {numpy.abs(reference - written).max()}')
    require(numpy.allclose(gate ** 2 + reference ** 2, 1.0),
            'the squares of the two factors do not sum to one')
    middle = len(weights) // 2
    require(math.isclose(gate[middle], 0.5)
            and math.isclose(reference[middle], 0.8660254, abs_tol=1e-7),
            f'a weight of zero gives {gate[middle]} and {reference[middle]}')
    factor, = {node.operator.formula
               for node in nodes_with(ops.Arithmetic, layer_stack.first_layer)
               if node.operator.name.to_bodies()
               == bodies_of(layer_stack.RESIDUAL_FACTOR_NAME)}
    require(factor.to_latex() == REFERENCE_FACTOR_OF_THE_HIDDEN_STATE,
            f'the expression writes the factor {factor.to_latex()}')


# ==========================================================================
# The rotary embedding.
# ==========================================================================
def reference_rotation(channels: numpy.ndarray, angles: numpy.ndarray) -> numpy.ndarray:
    '''`apply_rotary_pos_emb` of the reference on one vector: the angle of every pair
    repeated over its two channels, and `rotate_half` writing `(-x2, x1)` in place of
    every pair `(x1, x2)`.'''
    repeated = numpy.repeat(angles, 2)
    rotated = numpy.stack([-channels[1::2], channels[0::2]], axis=-1).reshape(-1)
    return channels * numpy.cos(repeated) + rotated * numpy.sin(repeated)


def product_of_pairs(channels: numpy.ndarray, angles: numpy.ndarray) -> numpy.ndarray:
    '''Adjacent channels read as complex numbers, multiplied by the turn of each
    pair, and written back in place.'''
    turned = (channels[0::2] + 1j * channels[1::2]) * numpy.exp(1j * angles)
    return numpy.stack([turned.real, turned.imag], axis=-1).reshape(-1)


def check_the_product_of_pairs_is_the_rotation_of_the_reference() -> None:
    '''Reading adjacent channels as complex numbers and multiplying each by the turn of
    its pair gives the vector `apply_rotary_pos_emb` gives, for a head of 128 channels
    and the 64 frequencies of the base 10^6. Both sides are written in `numpy` here,
    and `check_the_rotary_box_multiplies_the_pairs_by_the_table` checks that the box
    states the product.'''
    pairs, head = size_of('t'), evaluated_size(declared_axes.a)
    require((pairs, head) == (64, 128), f't is {pairs} and a is {head}')
    frequencies = 1.0 / (1e6 ** (numpy.arange(0, head, 2) / head))
    generator = numpy.random.default_rng(0)
    for _ in range(ROTATION_TRIALS):
        channels = generator.standard_normal(head)
        angles = float(generator.integers(0, 1 << 20)) * frequencies
        require(numpy.allclose(reference_rotation(channels, angles),
                               product_of_pairs(channels, angles), atol=1e-9),
                'the product of pairs and the reference turn a vector differently')


def check_the_rotary_box_multiplies_the_pairs_by_the_table() -> None:
    '''The rotary box reads the channels as pairs, multiplies the pairs by the table of
    turns itself, with no conjugate, and writes the pairs back.'''
    box = whole_model.part_named('Rot', MODEL).operator.block
    require(listed_operations(box) == [
        r'%2 = PairsAsComplex(%0[x, {a}]) : Com[x, {t}]',
        r'%3 = Rotary<\mathrm{RoPE}>() : Com[{x}, {t}]',
        r'%4 = Einops(%2[x, t], %3[x, t]) : Com[x, t]',
        r'%1 = Decomplex(%4[x, {t}]) : R[x, {a}]'],
            f'the rotary box runs {listed_operations(box)}')


def check_the_sliding_window_layers_alone_turn_their_heads() -> None:
    '''A sliding window layer turns its queries and its keys with one table at the base
    beta, over the tokens and 64 pairs, and a full attention layer holds no table.'''
    window_tables = nodes_with(dst.Rotary, attention_modes.WINDOW)
    full_tables = nodes_with(dst.Rotary, attention_modes.FULL)
    require(len(window_tables) >= 1 and not full_tables,
            f'{len(window_tables)} tables in a window layer, {len(full_tables)} in a '
            'full attention layer')
    bases = {node.operator.base for node in window_tables}
    shapes = {shape_of(node.cod()[0]) for node in window_tables}
    require(bases == {released_constants.ROTARY_BASE}
            and shapes == {(declared_axes.x, declared_axes.t)},
            f'the tables are built at {bases} over {shapes}')
    turned = boxes_named('Rot', body_of(attention_modes.WINDOW_BOX, MODEL))
    require(len(turned) == 2, f'a window layer turns {len(turned)} arrays')


# ==========================================================================
# Reading back from each query.
# ==========================================================================
def check_the_views_read_back_from_each_query() -> None:
    '''The views named Back and Window read token `i_x - i_s` for slot `i_s` of query
    `i_x`, the first over as many slots as tokens and the second over 512.'''
    for read, slots in ((grouped_query_attention.READ_BACK, declared_axes.r),
                        (grouped_query_attention.READ_WINDOW, declared_axes.w)):
        (axis, strides, shift), = read._cod_stride_shift
        require(axis == declared_axes.x and strides == (nm.Integer(1), nm.Integer(-1))
                and shift == nm.Integer(0)
                and read._dom[1].local_size() == slots.local_size(),
                f'{read.name.to_bodies()} reads at {strides} and {shift}')
    require(size_of('w') == 512, f"the window holds {size_of('w')} slots")


def check_the_slide_reads_the_hidden_state_back_once() -> None:
    '''In the CausalSlide each mode reads the normalised hidden state back once, at the
    copy that feeds the queries, the keys and the values, and the key and value
    projections run over the queries and the slots while the query projection runs over
    the queries.'''
    for mode, name, slots in (
            (attention_modes.FULL_BOX, grouped_query_attention.BACK_VIEW_NAME,
             grouped_query_attention.distances),
            (attention_modes.WINDOW_BOX, grouped_query_attention.WINDOW_VIEW_NAME,
             grouped_query_attention.window_slots)):
        body = body_of(mode, DECODE)
        backs = views_named(bodies_of(name), operations_outside_boxes(body))
        require(len(backs) == 1 and shape_of(backs[0].dom()[0])
                == (declared_axes.x, declared_axes.m),
                f'the {mode} body reads back {len(backs)} times')
        for weight in ('W^{K}', 'W^{V}'):
            read = {shape_of(node.dom()[0])[:2]
                    for node in linear_maps_named(weight, body)}
            require(read == {(declared_axes.x, slots)}, f'{weight} reads {read}')
        read = {shape_of(node.dom()[0]) for node in linear_maps_named('W^{Q}', body)}
        require(read == {(declared_axes.x, declared_axes.m)}, f'W^{{Q}} reads {read}')


def check_the_slide_moves_the_reads_past_operations_broadcast_over_the_tokens() -> None:
    '''The CausalSlide holds the operators of the model and no other, and a mode reads
    back once where the model as built reads back twice, once for the keys and once for
    the values.'''
    require(set(operators_other_than_views(DECODE))
            == set(operators_other_than_views(MODEL)),
            'the slide adds or removes an operator other than a view')
    for mode, name in ((attention_modes.FULL_BOX, grouped_query_attention.BACK_VIEW_NAME),
                       (attention_modes.WINDOW_BOX,
                        grouped_query_attention.WINDOW_VIEW_NAME)):
        counts = tuple(len(views_named(
            bodies_of(name), operations_outside_boxes(body_of(mode, term))))
            for term in (MODEL, DECODE))
        require(counts == (2, 1), f'the {mode} body reads back {counts} times')


# ==========================================================================
# The attention.
# ==========================================================================
def check_the_sizes_of_the_attention() -> None:
    '''64 query heads in 8 groups of 8, 8 key heads and 8 value heads, each of 128
    channels, which are the 10,240 rows of `wqkv` in the checkpoint. A query head of
    group `i_h` scores against key head `i_h`, because the scores contract the queries
    over `(h, g, a)` with the keys over `(h, a)` and keep `h`.'''
    heads, group, head = (size_of('h'), size_of('g'), evaluated_size(declared_axes.a))
    require((heads, group, head) == (8, 8, 128), f'h, g and a are {heads, group, head}')
    rows, columns = TENSOR_FORMATS['layers.N.attention.wqkv.weight']['shape']
    require(((heads * group + 2 * heads) * head, size_of('m')) == (rows, columns),
            f'the three projections hold {(heads * group + 2 * heads) * head} rows, '
            f'and wqkv of the checkpoint {rows}')


def check_the_queries_and_the_keys_are_normalised_and_the_values_are_not() -> None:
    '''In both modes the query block and the key block each hold one RMS normalisation
    over the channels of a head, with a gain, and the value block holds a projection
    alone.'''
    for mode in (attention_modes.FULL_BOX, attention_modes.WINDOW_BOX):
        body = body_of(mode, MODEL)
        for title in (text.QUERY_TITLE, text.KEY_TITLE):
            norms = nodes_with(ops.Normalize, whole_model.part_titled(title, body))
            require(len(norms) == 1 and norms[0].operator.gain
                    and shape_of(norms[0].input_weaves[0].target()) == (declared_axes.a,)
                    and norms[0].operator.epsilon == released_constants.NORM_EPSILON,
                    f'the {title} of {mode} hold {len(norms)} normalisations')
        value_operators = [type(node.operator).__name__ for node in tutil.type_search(
            cat.Broadcasted, whole_model.part_titled(text.VALUE_TITLE, body))]
        require(value_operators == ['Linear'], f'the values run {value_operators}')


def check_the_cores_are_computed_once_per_query() -> None:
    '''Both cores are one box computed once per query, confirmed by broadcasting the
    box back over the queries, and every query head of a group reads the key and the
    value of its group.'''
    require(grouped_query_attention.CORE.is_confirmed()
            and grouped_query_attention.WINDOW_CORE.is_confirmed(),
            'a core does not expand back to its written-out form')
    for core, slots in ((grouped_query_attention.CORE, 'r|x'),
                        (grouped_query_attention.WINDOW_CORE, 'w|x')):
        require(axes(core.candidate)
                == ([['x', 'h', 'g', 'a'], ['x', slots, 'h', 'a'], ['x', slots, 'h', 'a']],
                    [['x', 'h', 'g', 'a']]),
                f'the core over {slots} reads {axes(core.candidate)}')


def check_the_scores_are_divided_by_the_root_of_the_head_size() -> None:
    '''Both cores divide every score by the square root of `|a|`, 128, take a softmax
    over the slots, and sum the values of the key-value head of the group under
    it.'''
    for core in (grouped_query_attention.CORE, grouped_query_attention.WINDOW_CORE):
        scale, = nodes_with(ops.Arithmetic, core.candidate)
        require(scale.operator.formula
                == nm.x / nm.SquareRoot(declared_axes.a.local_size()),
                f'the scores are scaled by {scale.operator.formula.to_latex()}')
    for core, slots in ((grouped_query_attention.CORE, 'r|x'),
                        (grouped_query_attention.WINDOW_CORE, 'w|x')):
        require(listed_operations(core.candidate.operator.block) == [
            f'%4 = Einops(%0[h, g, {{a}}], %1[{slots}, h, {{a}}]) : R[h, g, {slots}]',
            rf'%5 = Arithmetic<x / \sqrt{{\lvert a \rvert}}>(%4[h, g, {slots}]) '
            f': R[h, g, {slots}]',
            f'%6 = SoftMax(%5[h, g, {{{slots}}}]) : R[h, g, {{{slots}}}]',
            f'%3 = Einops(%6[h, g, {{{slots}}}], %2[{{{slots}}}, h, a]) : R[h, g, a]'],
                f'a core runs {listed_operations(core.candidate.operator.block)}')


# ==========================================================================
# The feed-forward maps and the output head.
# ==========================================================================
def check_one_dense_layer_and_sixty_three_mixtures() -> None:
    '''The dense MLP runs in 1 layer and the mixture of experts in 63, and both are one
    box computed once per token.'''
    stack = layer_stack.layer_stack
    dense = layer_stack.runs_of_blocks_titled(text.DENSE_MLP_TITLE, stack)
    mixture = layer_stack.runs_of_blocks_titled(text.MIXTURE_TITLE, stack)
    require((dense, mixture) == (1, 63),
            f'the dense MLP runs {dense} times and the mixture {mixture} times')
    require(feed_forward.DENSE_MLP_CONFIRMATION.is_confirmed()
            and mixture_of_experts.MIXTURE_CONFIRMATION.is_confirmed(),
            'a box does not expand back to its body over the tokens')


def check_every_feed_forward_map_rectifies_and_squares() -> None:
    '''The dense MLP, the routed experts and the shared expert each hold one activation,
    `ReLU(x)^2`, between an up projection and a down projection, and no gate
    projection.'''
    squared = nm.Power.template(nm.RectifiedLinear(nm.x), nm.Integer(2))
    for term, weights in (
            (feed_forward.DENSE_BODY, {'W^{Ud}', 'W^{Dd}'}),
            (whole_model.part_titled(text.EXPERTS_TITLE, mixture_of_experts.MIXTURE),
             {'W^{U}', 'W^{D}', bodies_of(mixture_of_experts.EXPERT_GAIN_NAME)}),
            (whole_model.part_titled(text.SHARED_EXPERT_TITLE,
                                     mixture_of_experts.MIXTURE),
             {'W^{Us}', 'W^{Ds}'})):
        activations = [node.operator.formula
                       for node in nodes_with(ops.Arithmetic, term)]
        require(activations == [squared] and weight_names(term) == weights,
                f'{sorted(weight_names(term))} with {len(activations)} activations')


def check_the_router_keeps_eight_of_two_hundred_and_fifty_six() -> None:
    '''The router scores 256 experts and keeps 8, each expert is of size 4096, the
    shared expert of size 8192 and the dense MLP of size 32768. The scores are a
    sigmoid, the bias is added on one copy and chooses the experts, the other copy is
    read at the chosen experts, and the gates are divided by their sum and multiplied
    by lambda.'''
    sizes = (size_of('e'), size_of('k'), size_of('f'), size_of('s'), size_of('d'))
    require(sizes == (256, 8, 4096, 8192, 32768), f'e, k, f, s and d are {sizes}')
    gate, = boxes_named(mixture_of_experts.GATE_BOX, mixture_of_experts.MIXTURE)
    require(listed_operations(gate.operator.block) == [
        r'%2 = Linear<W^{R}>(%0[{m}]) : R[{e}]',
        r'%3 = Arithmetic<\sigma>(%2[e]) : R[e]',
        r'%4 = Linear<\mathrm{bias}>() : R[{e}]',
        r'%5 = AdditionOp<+>(%3[e], %4[e]) : R[e]',
        r'%6 = TopK(%5[{e}]) : R[{k/e}]',
        r'%7 = Arithmetic<\mathbbm{1}_{x > 0}>(%6[k/e]) : R[k/e]',
        r'%8 = Select(%7[{k/e}], %3[{e}]) : R[{k/e}]',
        r'%9 = L1Norm<L^{1}>(%8[{k/e}]) : R[{k/e}]',
        r'%1 = Arithmetic<\lambda x>(%9[k/e]) : R[k/e]'],
            f'the gate runs {listed_operations(gate.operator.block)}')
    scale = operations_outside_boxes(gate.operator.block)[-1]
    require(scale.operator.formula == nm.x * released_constants.ROUTED_SCALE,
            f'the gates are scaled by {scale.operator.formula.to_latex()}')
    normalise, = nodes_with(ops.L1Norm, gate)
    require(normalise.operator.epsilon == released_constants.ROUTER_EPSILON,
            'the gates are divided by their sum with another epsilon')


def check_the_released_biases_keep_every_gate() -> None:
    '''In every mixture at least 127 of the 256 correction biases are positive. A score
    is a sigmoid and so is not negative, so at least 8 biased scores are positive for every
    token, and every expert the top-8 keeps has a positive biased score. The biases lie
    between -0.753 and 0.148.'''
    layers = json.loads(BIAS_RANGES.read_text(encoding='utf-8'))['layers']
    fewest = min(layer['positive'] for layer in layers)
    smallest = min(layer['smallest'] for layer in layers)
    largest = max(layer['largest'] for layer in layers)
    require(len(layers) == 63 and fewest == FEWEST_POSITIVE_BIASES
            and fewest >= size_of('k')
            and all(layer['experts'] == size_of('e') for layer in layers),
            f'{len(layers)} layers, at least {fewest} positive biases')
    require(math.isclose(smallest, -0.752694, abs_tol=1e-6)
            and math.isclose(largest, 0.148101, abs_tol=1e-6),
            f'the biases lie between {smallest} and {largest}')


def check_every_expert_output_is_normalised_before_its_gate() -> None:
    '''The output of the down projection is read on the diagonal, normalised over the
    hidden size with no gain of the operator, and multiplied by a gain over the chosen
    experts and the channels. The block of the routed experts ends in the contraction
    of the gates with those outputs. The shared expert ends in a normalisation with a
    gain, and its output is added to the weighted sum.'''
    routed = whole_model.part_titled(text.EXPERTS_TITLE, mixture_of_experts.MIXTURE)
    require(listed_operations(routed) == [
        r'%3 = Linear<W^{U}>(%1[{m}]) : R[{k/e}, {f}]',
        r'%4 = Arithmetic<\mathrm{ReLU}^{2}>(%3[k/e, f]) : R[k/e, f]',
        r'%5 = Linear<W^{D}>(%4[k/e, {f}]) : R[k/e, {k/e}, {m}]',
        r'%6 = View<\mathrm{Diagonal}>(%5[k/e, k/e, m]) : R[k/e, m]',
        r'%7 = Normalize<RMSNorm>(%6[k/e, {m}]) : R[k/e, {m}]',
        r'%8 = Linear<\gamma>() : R[{k/e}, {m}]',
        r'%9 = Einops(%7[k/e, m], %8[k/e, m]) : R[k/e, m]',
        r'%2 = Einops(%0[{k/e}], %9[{k/e}, m]) : R[m]',
    ],
            f'the routed experts run {listed_operations(routed)}')
    normalise, = nodes_with(ops.Normalize, routed)
    gain, = linear_maps_named(bodies_of(mixture_of_experts.EXPERT_GAIN_NAME), routed)
    require(not normalise.operator.gain and len(shape_of(gain.cod()[0])) == 2
            and shape_of(gain.cod()[0])[-1] == declared_axes.m,
            'the gain of the routed experts is not one number per expert and channel')
    shared = whole_model.part_titled(text.SHARED_EXPERT_TITLE,
                                     mixture_of_experts.MIXTURE)
    last = operations_outside_boxes(shared)[-1]
    require(isinstance(last.operator, ops.Normalize) and last.operator.gain,
            'the shared expert does not end in a normalisation with a gain')
    final = operations_outside_boxes(mixture_of_experts.MIXTURE_BODY)[-1]
    require(isinstance(final.operator, ops.AdditionOp),
            'the mixture does not end by adding the shared expert')


def check_the_number_formats_of_the_checkpoint() -> None:
    '''In the checkpoint the two projections of the routed experts are bytes of MXFP4
    with one scale byte per 32 values, the other projections and the router weight are
    BF16, and the embedding, every gain, the residual gates and the correction biases
    are FP32.'''
    datatypes = collections.defaultdict(set)
    for name, tensor in TENSOR_FORMATS.items():
        datatypes[tensor['dtype']].add(name.removeprefix('layers.N.')
                                       .removeprefix('layers.0.'))
    require(datatypes['U8'] == {
        'feed_forward.up_proj', 'feed_forward.up_proj_scale',
        'feed_forward.down_proj', 'feed_forward.down_proj_scale'},
            f"the bytes are {sorted(datatypes['U8'])}")
    require(datatypes['BF16'] == {
        'attention.wqkv.weight', 'attention.wo.weight', 'feed_forward.gate_kernel',
        'feed_forward.shared_up_proj', 'feed_forward.shared_down_proj',
        'feed_forward.up.weight', 'feed_forward.down.weight', 'output.weight'},
            f"the BF16 tensors are {sorted(datatypes['BF16'])}")
    require(len(TENSOR_FORMATS) == 25 and set(datatypes) == {'U8', 'BF16', 'F32'},
            f'{len(TENSOR_FORMATS)} tensor names in {sorted(datatypes)}')
    experts, rows, packed = TENSOR_FORMATS['layers.N.feed_forward.up_proj']['shape']
    scales = TENSOR_FORMATS['layers.N.feed_forward.up_proj_scale']['shape'][-1]
    require((experts, rows, packed * VALUES_PACKED_IN_A_BYTE_OF_MXFP4)
            == (size_of('e'), size_of('f'), size_of('m'))
            and size_of('m') // scales == 32,
            f'the up projections are {experts, rows, packed} with {scales} scales')


def check_the_output_head_writes_every_vocabulary_entry() -> None:
    '''The output head maps the hidden state of 8192 channels onto 262144 entries with a
    weight of its own.'''
    require(size_of('m') == 8192 and size_of('v') == 262144,
            f"m is {size_of('m')} and v is {size_of('v')}")
    require(len(linear_maps_named('W^{L}', MODEL)) == 1,
            'the output head has no weight of its own')


# ==========================================================================
# The tables the inspection boxes are filled from.
# ==========================================================================
def check_every_weight_has_a_role() -> None:
    '''Every weight of the model has a row saying what it is for.'''
    missing = sorted(weight_names(MODEL) - operator_explanations.OPERATOR_ROLES.keys())
    require(not missing, f'the weights {missing} have no role')


def check_every_named_view_and_hidden_formula_is_explained() -> None:
    '''Every named view opens a box, and every elementwise map whose name hides part of
    its formula has a role.'''
    nodes = tuple(tutil.type_search(cat.Broadcasted, MODEL))
    views = {node.operator.name.to_bodies() for node in nodes
             if isinstance(node.operator, ops.View) and node.operator.name is not None}
    hidden = {node.operator.name.to_bodies() for node in nodes
              if isinstance(node.operator, ops.Arithmetic)
              and not shows_whole_formula(node.operator)}
    unexplained_views = sorted(
        views - operator_explanations.REINDEXING_EXPLANATIONS.keys())
    unexplained_maps = sorted(hidden - operator_explanations.ARITHMETIC_ROLES.keys())
    require(not unexplained_views and not unexplained_maps,
            f'the views {unexplained_views} and the maps {unexplained_maps} have no row')
    unboxed = explain_reindexings.names_of_unexplained_views(explain_reindexings.present(
        MODEL, operator_explanations.REINDEXING_EXPLANATIONS))
    require(not unboxed, f'no box opens over the views {unboxed}')


# ==========================================================================
# The pass over new tokens and its caches.
# ==========================================================================
def check_the_pass_reads_and_returns_the_new_tokens() -> None:
    '''The pass reads the identifiers of the new tokens and returns their logits.'''
    require(axes(CACHED) == ([['xnew']], [['xnew', 'v']]),
            f'the pass reads and returns {axes(CACHED)}')


def check_no_operator_is_computed_over_the_cache() -> None:
    '''The derivation computes no operator over the cache, so every cache holds the
    operand of a read of the earlier tokens: the keys after the normalisation in a full
    attention layer and after the rotary box in a sliding window layer, and the values
    after their projection.'''
    require(not derive_cached_amazon_ergo.DERIVED.computed_over_the_cache,
            'an operator is computed over the cache')
    followed = collections.Counter(
        type(operator).__name__ if operator is not None else None
        for operator in derive_cached_amazon_ergo.DERIVED.operators_before_caches)
    require(set(followed) == {'Normalize', 'BlockOperator', 'Linear'},
            f'the caches follow {dict(followed)}')


def check_the_caches_of_each_attention_mode() -> None:
    '''Every layer caches its keys and its values, 1024 values per token each. A full
    attention layer caches every earlier token, and a sliding window layer the last
    `|w| - 1` of them, 511.'''
    modes = {mode.mode: mode for mode in derive_cached_amazon_ergo.caches_by_mode()}
    full, window = modes[attention_modes.FULL_BOX], modes[attention_modes.WINDOW_BOX]
    require(full.layers == 16 and window.layers == 48,
            f'{full.layers} full and {window.layers} sliding window layers cache')
    for mode in (full, window):
        require([values for _, values, _ in mode.caches] == [1024, 1024]
                and mode.values_per_token_of_a_layer() == KEYS_AND_VALUES_PER_TOKEN,
                f'the {mode.mode} layers cache {mode.caches}')
    kept, = derive_cached_amazon_ergo.DERIVED.kept_tokens
    require(kept.parts[0].local_size() == nm.collect_like_terms(
                declared_axes.w.local_size() + nm.Integer(-1)),
            f'a sliding window layer keeps {kept.parts[0].local_size().to_latex()}')
    kept_by_mode = ({kept for _, _, kept in full.caches},
                    {kept for _, _, kept in window.caches})
    require(kept_by_mode == ({None}, {size_of('w') - 1}),
            f'the full and the sliding window caches keep {kept_by_mode} earlier tokens')


def check_the_totals_of_the_caches() -> None:
    '''The 16 full attention layers hold 32,768 values for every token, and the 48
    sliding window layers hold 2,048 values for each of at most 511 tokens,
    50,233,344 values in all. The pass holds four distinct caches: the keys after
    the normalisation in a full attention layer, the keys after the rotary box in a
    sliding window layer, and the values of each of the two modes.'''
    modes = {mode.mode: mode for mode in derive_cached_amazon_ergo.caches_by_mode()}
    full, window = modes[attention_modes.FULL_BOX], modes[attention_modes.WINDOW_BOX]
    kept = size_of('w') - 1
    require(full.values_per_token() == 32768
            and window.values_per_token() * kept == 50233344,
            f'{full.values_per_token()} and {window.values_per_token() * kept}')
    names = sorted(node.operator.name.to_bodies()
                   for node in nodes_with(Caching.Caching, CACHED))
    require(names == ['c_{RMSNorm}', 'c_{Rot}', 'c_{W^{V}}', 'c_{W^{V}}'],
            f'the pass holds the distinct caches {names}')


# ==========================================================================
# The page.
# ==========================================================================
def check_the_page_variants_name_one_another() -> None:
    '''The page holds eight variants, in the groups Decode and Cached, each in the
    reals and at the levels BF16, MXFP8 and MXFP4, and opens on the decode variant in
    the reals. Each variant in the reals is taken from the BF16 variant of its group,
    and every level of a group comes off to the form of that group in the reals.'''
    notebook_diagrams.check_page_variants(VARIANTS, assemble_page_variants.INITIAL_VARIANT)
    require([(entry.identifier, entry.group.title, entry.title, entry.term is not None)
             for entry in VARIANTS]
            == [('decode-unquantised', 'Decode', 'Unquantised', False),
                ('decode-bf16', 'Decode', 'BF16', True),
                ('decode-mxfp8', 'Decode', 'MXFP8', True),
                ('decode-mxfp4', 'Decode', 'MXFP4', True),
                ('cached-unquantised', 'Cached', 'Unquantised', False),
                ('cached-bf16', 'Cached', 'BF16', True),
                ('cached-mxfp8', 'Cached', 'MXFP8', True),
                ('cached-mxfp4', 'Cached', 'MXFP4', True)],
            'the variants are named otherwise')
    require(variant('decode-bf16').term is quantised_whole_model.ergo_quantised_slid
            and variant('cached-bf16').term
            is quantised_whole_model.cached_ergo_quantised,
            'a BF16 variant draws another term')
    require([(entry.derived_from, entry.functor) for entry in VARIANTS
             if entry.term is None]
            == [('decode-bf16', notebook_diagrams.PageFunctor.DEQUANTISE),
                ('cached-bf16', notebook_diagrams.PageFunctor.DEQUANTISE)],
            'a variant in the reals is taken from another variant')
    for level in released_quantisation_levels.LEVELS:
        forms = released_quantisation_levels.forms_at(level.identifier)
        require(variant(f'decode-{level.identifier}').term is forms.slid
                and variant(f'cached-{level.identifier}').term is forms.cached,
                f'a variant of the level {level.title} draws another term')
        require(listed_operations(strip_quantisations.strip_quantisations(forms.slid))
                == listed_operations(DECODE)
                and listed_operations(
                    strip_quantisations.strip_quantisations(forms.cached))
                == listed_operations(CACHED),
                f'a variant of the level {level.title} without its quantisations is '
                'not the form in the reals')
    cached_rows = set(variant('cached-unquantised').settings.reindexing_explanations)
    require(set(explain_cached_reads.CACHED_READ_EXPLANATIONS) <= cached_rows,
            'the cached variant loses the rows of the reads')


def check_every_legend_row_carries_a_code_name() -> None:
    '''Every variant draws its legend, and every row of every legend carries the name
    of its axis in generated code.'''
    legends = notebook_diagrams.page_variant_legends(VARIANTS, PAGE)
    for identifier, rows in legends.items():
        missing = [row['text'] for row in rows if not row['codeName']]
        require(rows and not missing, f'{identifier}: the rows {missing} have no code name')


def check_every_view_of_every_variant_opens_a_box() -> None:
    '''Every named view of every variant holding a term of its own, the reads of the
    token axis among them, opens an inspection box on the page.'''
    for entry in VARIANTS:
        if entry.term is None:
            continue
        unexplained = explain_reindexings.names_of_unexplained_views(
            as_sent(entry.term, entry.settings))
        require(not unexplained, f'{entry.identifier}: no box opens over {unexplained}')


CHECKS: tuple[Callable[[], None], ...] = (
    check_the_model_reads_identifiers_and_returns_logits,
    check_the_axes_have_the_released_sizes,
    check_the_constants_are_named_symbols,
    check_two_axes_hold_a_value_at_some_positions,
    check_the_parameter_counts_of_the_model_card,
    check_the_stack_holds_sixty_four_layers,
    check_the_layer_plan_is_the_released_plan,
    check_every_repeated_block_returns_its_domain,
    check_every_sublayer_is_normalised_before_and_after,
    check_the_gate_multiplies_the_branch_and_the_factor_the_hidden_state,
    check_every_written_layer_holds_two_gated_residuals_and_nothing_else,
    check_no_linear_map_adds_a_bias_and_the_gate_is_a_sigmoid,
    check_the_table_of_constants_holds_the_released_values,
    check_every_normalisation_adds_the_released_epsilon,
    check_the_residual_factor_is_the_reference_factor,
    check_the_product_of_pairs_is_the_rotation_of_the_reference,
    check_the_rotary_box_multiplies_the_pairs_by_the_table,
    check_the_sliding_window_layers_alone_turn_their_heads,
    check_the_views_read_back_from_each_query,
    check_the_slide_reads_the_hidden_state_back_once,
    check_the_slide_moves_the_reads_past_operations_broadcast_over_the_tokens,
    check_the_sizes_of_the_attention,
    check_the_queries_and_the_keys_are_normalised_and_the_values_are_not,
    check_the_cores_are_computed_once_per_query,
    check_the_scores_are_divided_by_the_root_of_the_head_size,
    check_one_dense_layer_and_sixty_three_mixtures,
    check_every_feed_forward_map_rectifies_and_squares,
    check_the_router_keeps_eight_of_two_hundred_and_fifty_six,
    check_the_released_biases_keep_every_gate,
    check_every_expert_output_is_normalised_before_its_gate,
    check_the_number_formats_of_the_checkpoint,
    check_the_output_head_writes_every_vocabulary_entry,
    check_every_weight_has_a_role,
    check_every_named_view_and_hidden_formula_is_explained,
    check_the_pass_reads_and_returns_the_new_tokens,
    check_no_operator_is_computed_over_the_cache,
    check_the_caches_of_each_attention_mode,
    check_the_totals_of_the_caches,
    check_the_page_variants_name_one_another,
    check_every_legend_row_carries_a_code_name,
    check_every_view_of_every_variant_opens_a_box,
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
    print(f'{len(CHECKS) - failures} of {len(CHECKS)} checks of the Amazon Ergo website '
          f'notebook passed in {time.perf_counter() - started:.0f} s')
    return failures


def main() -> int:
    return 1 if report_each_check() else 0


if __name__ == '__main__':
    sys.exit(main())

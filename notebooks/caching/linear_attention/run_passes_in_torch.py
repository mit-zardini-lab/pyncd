# Claude Opus 5.5 (1M context), effort 40.
'''Running the model and its passes in PyTorch, with the caches carried between passes.

A pass holds tape seeds. `para.algebra.detape` writes every grab as a further operand
of the pass and every drop as a further result, and `show_grabbed_parameters` first
writes every weight held by a `Linear` as a grab of a slot named after the weight, so
the model and every pass read one set of weights by name. A `Caching` is written out by its
standard expansion, which loads the earlier entries with a `Para.CacheGrab`, appends
the new ones with a `Para.CacheDrop` and concatenates the two with an
`aops.ConcatenateAxes`.

`carried_caches` keeps every entry appended by the drops of a slot, in the order of the
passes. The grab of a slot loads the last `|K|` of them for the axis `K` held by its
array in place of the tokens, with the universal unit of a sum, zero, at a position
before the first entry. `Para.CacheGrab` states the same reading, and it serves the
keys and the values of every earlier token, where `K` is `x_old`, as well as the running
sums, where `K` is one kept token.

`torch_compile` has no rule for an `aops.ConcatenateAxes` or for a view through a
strided reindexing, and this module registers one for each. The strided view reads
zero at a position outside its operand, which is the universal unit wherever the result
is summed, and an L1 norm sums its operand. The rules read the sizes from the
expression, so every expression is compiled with its sizes bound to integers.
'''
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

import advanced_axis_dynamics.algebra.move_reads_backwards as move_reads_backwards
import advanced_axis_dynamics.data_structure.Operators as aops
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import caching.registries.standard_expansions as cache_expansions
import para.algebra.detape as detape
import para.data_structure.Para as Para
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import performance_modeling.morphism_work as morphism_work
import term_utilities.generate_config as generate_config
import term_utilities.term_utilities as tutil
import torch_compile.torch_compile as torch_compile

import notebooks.caching.linear_attention.count_cache_traffic as count_cache_traffic

DTYPE = torch.float64


class PassReadsAnUnknownSlot(KeyError):
    '''A grab of a slot that is neither a weight of the model nor a cache.'''


def integer_of(size: nm.Numeric) -> int:
    return int(morphism_work.numeric_value(size, {}))


def shape_of(array: cat.Array) -> tuple[int, ...]:
    return tuple(integer_of(axis.local_size()) for axis in array.shape())


class ConstructedConcatenation(torch_compile.ConstructedModule,
                               operation_key=aops.ConcatenateAxes):
    '''Its operands laid one after the other along the concatenated position.'''
    def __init__(self, target: cat.Broadcasted) -> None:
        super().__init__(target)
        self.position = next(
            position for position, entry in enumerate(target.output_weaves[0]._shape)
            if not isinstance(entry, cat.WeaveMode))
        self.shapes = tuple(shape_of(array) for array in target.dom())

    def forward(self, *parts: torch.Tensor) -> torch.Tensor:
        return torch.cat([part.expand(*shape) for part, shape in zip(parts, self.shapes)],
                         dim=self.position)


class ConstructedRead(torch_compile.ConstructedModule, operation_key=ops.View):
    '''A view through a rearrangement as `torch_compile` compiles it, and a view through
    a stride morphism as the entries it reads, with zero outside the operand.'''
    def __init__(self, target: cat.Broadcasted) -> None:
        super().__init__(target)
        self.through_rearrangement = (
            torch_compile.Lambda(target)
            if tutil.is_mappable(target.reindexings[0]) else None)
        self.read = move_reads_backwards.as_stride_morphism(target.reindexings[0])
        self.operand_shape = shape_of(target.dom()[0])

    def forward(self, operand: torch.Tensor) -> torch.Tensor:
        if self.through_rearrangement is not None:
            return self.through_rearrangement(operand)
        operand = operand.expand(*self.operand_shape)
        grids = torch.meshgrid(*(torch.arange(integer_of(axis.local_size()))
                                 for axis in self.read._dom), indexing='ij')
        positions = tuple(
            sum((integer_of(stride) * grid for stride, grid in zip(strides, grids)),
                torch.full_like(grids[0], integer_of(shift)))
            for _, strides, shift in self.read._cod_stride_shift)
        inside = torch.ones_like(grids[0], dtype=torch.bool)
        for position, length in zip(positions, operand.shape):
            inside &= (position >= 0) & (position < length)
        if operand.numel() == 0:
            return torch.zeros(inside.shape, dtype=operand.dtype)
        clamped = tuple(position.clamp(0, length - 1)
                        for position, length in zip(positions, operand.shape))
        return operand[clamped] * inside


def with_sizes_bound[T: cat.BroadcastedCategory](expression: T,
                                                 sizes: Mapping[str, int]) -> T:
    '''`expression` with every symbol named in `sizes` replaced by its integer.'''
    config = generate_config.NumericConfig.template(expression)
    config.assign_values(**sizes)
    return config.apply_context(expression)


@dataclass(frozen=True)
class CompiledPass:
    '''A pass with its tape as operands and results. `operand_shapes` are the shapes
    of every operand, and the last of them are the slots named in `grabbed`. The first
    result is the result of the pass, and the slots named in `dropped` follow it.'''
    module: torch.nn.Module
    operand_shapes: tuple[tuple[int, ...], ...]
    grabbed: tuple[str, ...]
    dropped: tuple[str, ...]

    def grabbed_shapes(self) -> tuple[tuple[int, ...], ...]:
        return self.operand_shapes[len(self.operand_shapes) - len(self.grabbed):]


def compiled_pass(expression: cat.BroadcastedCategory,
                  sizes: Mapping[str, int]) -> CompiledPass:
    '''`expression` with its caches written out, its weights grabbed, its sizes bound
    and its tape made operands and results, compiled.'''
    written_out = show_grabbed_parameters.grab_parameters(
        with_sizes_bound(count_cache_traffic.WriteOutCaches()(expression), sizes))
    pure, tape = detape.detape(written_out)
    return CompiledPass(
        module=torch_compile.ConstructedModule.construct(pure),
        operand_shapes=tuple(shape_of(array) for array in pure.dom()),
        grabbed=tuple(name for name, is_grab in tape if is_grab),
        dropped=tuple(name for name, is_grab in tape if not is_grab))


def slot_name_of_cache(cache_name: str) -> str:
    '''The name given by `detape` to the slot of the cache named `cache_name`.'''
    return cache_expansions.slot_of_cache(cache_name).uid._name.to_bodies()


def cache_slot_names(expression: cat.BroadcastedCategory) -> frozenset[str]:
    return frozenset(grab.tape.uid._name.to_bodies() for grab in tutil.type_search(
        Para.CacheGrab, count_cache_traffic.WriteOutCaches()(expression)))


def random_weights(model: cat.BroadcastedCategory, sizes: Mapping[str, int],
                   generator: torch.Generator) -> dict[str, torch.Tensor]:
    '''One random array per weight of `model`, keyed by the name of its slot.'''
    compiled = compiled_pass(model, sizes)
    return {name: torch.randn(*shape, generator=generator, dtype=DTYPE)
            for name, shape in zip(compiled.grabbed, compiled.grabbed_shapes())}


def results(module: torch.nn.Module, operands: Sequence[torch.Tensor]
            ) -> tuple[torch.Tensor, ...]:
    produced = module(*operands)
    return produced if isinstance(produced, tuple) else (produced,)


def run_the_model(model: cat.BroadcastedCategory, sizes: Mapping[str, int],
                  hidden: torch.Tensor, weights: Mapping[str, torch.Tensor]
                  ) -> torch.Tensor:
    compiled = compiled_pass(model, sizes)
    return results(compiled.module,
                   (hidden, *(weights[name] for name in compiled.grabbed)))[0]


def agree_on_random_operands(one: cat.BroadcastedCategory,
                              other: cat.BroadcastedCategory, sizes: Mapping[str, int],
                              generator: torch.Generator) -> bool:
    '''Whether two expressions with one domain and one codomain return the same
    results on one draw of random operands.'''
    first = compiled_pass(one, sizes)
    second = compiled_pass(other, sizes)
    if first.operand_shapes != second.operand_shapes:
        return False
    operands = [torch.randn(*shape, generator=generator, dtype=DTYPE)
                for shape in first.operand_shapes]
    first_results = results(first.module, operands)
    second_results = results(second.module, operands)
    return len(first_results) == len(second_results) and all(
        torch.allclose(first_result, second_result, atol=1e-12)
        for first_result, second_result in zip(first_results, second_results))


def last_entries(appended: torch.Tensor | None, shape: tuple[int, ...]) -> torch.Tensor:
    '''The last `shape[0]` entries appended to a slot, with zero before the first.'''
    loaded = torch.zeros(*shape, dtype=DTYPE)
    if appended is None or shape[0] == 0:
        return loaded
    count = min(shape[0], appended.shape[0])
    loaded[shape[0] - count:] = appended[appended.shape[0] - count:]
    return loaded


@dataclass(frozen=True)
class CarriedPasses:
    '''The results of every pass laid along the tokens, and the entries appended to
    each cache slot, in order.'''
    result: torch.Tensor
    carried_caches: dict[str, torch.Tensor]


def run_passes(pass_expression: cat.BroadcastedCategory,
               sizes_of_every_pass: Callable[[int, int], Mapping[str, int]],
               hidden: torch.Tensor, pass_lengths: Sequence[int],
               weights: Mapping[str, torch.Tensor]) -> CarriedPasses:
    '''`pass_expression` run once for every length of `pass_lengths`, on the hidden
    vectors of the tokens of that pass, with every cache slot carried from the passes
    before. `sizes_of_every_pass` returns the sizes of a pass from the number of
    earlier tokens and the number of new ones.'''
    caches = cache_slot_names(pass_expression)
    carried_caches: dict[str, torch.Tensor] = {}
    pieces = []
    earlier = 0
    for count in pass_lengths:
        compiled = compiled_pass(pass_expression, sizes_of_every_pass(earlier, count))
        operands = [hidden[earlier:earlier + count]]
        for name, shape in zip(compiled.grabbed, compiled.grabbed_shapes()):
            if name in weights:
                operands.append(weights[name])
            elif name in caches:
                operands.append(last_entries(carried_caches.get(name), shape))
            else:
                raise PassReadsAnUnknownSlot(f'the pass grabs {name}, which is neither '
                                             f'a weight among {sorted(weights)} nor a '
                                             f'cache among {sorted(caches)}')
        produced = results(compiled.module, operands)
        pieces.append(produced[0])
        for name, entries in zip(compiled.dropped, produced[1:]):
            carried_caches[name] = (entries if name not in carried_caches
                                    else torch.cat([carried_caches[name], entries]))
        earlier += count
    return CarriedPasses(result=torch.cat(pieces), carried_caches=carried_caches)


def slot_of_the_weight(linear_name: str) -> str:
    '''The name given by `show_grabbed_parameters` to the slot of the weight of the
    `Linear` named `linear_name`.'''
    return show_grabbed_parameters.parameter_name(
        'W', 'weight', fd.DynamicName.from_str(linear_name)).to_bodies()


@dataclass(frozen=True)
class RecurrentReference:
    '''The results of the recurrence of the reference at every token, after the output
    projection, and the two running sums it holds after the last token.'''
    result: torch.Tensor
    key_value_sum: torch.Tensor
    key_sum: torch.Tensor


def run_the_recurrent_reference(hidden: torch.Tensor, weights: Mapping[str, torch.Tensor],
                                epsilon: float) -> RecurrentReference:
    '''`RecurrentLinearAttention.forward` of `fast-transformers`, run one token at a
    time from zero sums: the sums are updated by the token, `Zi += K` and
    `Si += einsum('nhd,nhm->nhdm', K, value)`, and the result of the token is
    `einsum('nhd,nhdm,nh->nhm', Q, Si, 1 / (einsum('nhd,nhd->nh', Q, Zi) + eps))`. The
    projections and the feature map `elu(x) + 1` are those of the model, and the output
    projection follows.'''
    def feature_map(values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.elu(values) + 1

    queries = feature_map(torch.einsum(
        'xm,mhk->xhk', hidden, weights[slot_of_the_weight('W^{Q}')]))
    keys = feature_map(torch.einsum(
        'xm,mhk->xhk', hidden, weights[slot_of_the_weight('W^{K}')]))
    values = torch.einsum('xm,mhd->xhd', hidden, weights[slot_of_the_weight('W^{V}')])
    key_value_sum = torch.zeros(keys.shape[1], keys.shape[2], values.shape[2],
                                dtype=DTYPE)
    key_sum = torch.zeros(keys.shape[1], keys.shape[2], dtype=DTYPE)
    per_token = []
    for query, key, value in zip(queries, keys, values):
        key_sum = key_sum + key
        key_value_sum = key_value_sum + torch.einsum('hk,hd->hkd', key, value)
        normaliser = 1.0 / (torch.einsum('hk,hk->h', query, key_sum) + epsilon)
        per_token.append(torch.einsum('hk,hkd,h->hd', query, key_value_sum, normaliser))
    attended = torch.stack(per_token)
    return RecurrentReference(
        result=torch.einsum('xhd,hdm->xm', attended,
                            weights[slot_of_the_weight('W^{O}')]),
        key_value_sum=key_value_sum, key_sum=key_sum)

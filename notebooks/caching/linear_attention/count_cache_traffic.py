# Claude Opus 5.5 (1M context), effort 40.
'''The bytes held, loaded and appended by the caches of a pass, and the operations of the
pass, read off the cache seeds of the pass.

A `Caching` is first written out by its standard expansion, so every cache of a pass is
a `Para.CacheGrab` and a `Para.CacheDrop` on one slot, for the passes of
`fold_the_earlier_tokens` and for those of `derive_cached_pass` alike. A grab loads every
entry of its array, and a drop appends every entry of its array. A slot whose
grab reads the axis of every earlier token holds those entries and the appended ones
after the pass. A slot whose grab reads a kept axis holds the entries of that axis,
which for the running sums is one token.

The operations are those counted by `count_pass_operations`, which counts the linear
maps and the contractions of two operands. The seconds are the operations at the matrix
rate plus the bytes loaded and appended at the memory bandwidth, in the way
`cost_cache_placements.cost_of_a_pass` costs a pass, and on a derived pass the two
agree.
'''
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import caching.algebra.cache_contents as cache_contents
import caching.algebra.count_pass_operations as count_pass_operations
import caching.data_structure.Caching as Caching
import caching.registries.standard_expansions as cache_expansions
import data_structure.Category as cat
import graphs.processing.hypergraph_functor as hypergraph_functor
import para.data_structure.Para as Para
import performance_modeling.collective_cost as collective_cost
import term_utilities.term_utilities as tutil

from notebooks.caching.linear_attention.causal_linear_attention import old_tokens


@dataclass
class WriteOutCaches(hypergraph_functor.Endofunctor[cat.Array, cat.Broadcasted]):
    '''Every `Caching` written out as its standard expansion.'''

    def apply_root(self, target: cat.Broadcasted) -> cat.BroadcastedCategory:
        if isinstance(target, cat.Broadcasted) and isinstance(target.operator,
                                                              Caching.Caching):
            return cache_expansions.load_the_past_and_append_this_pass(target)
        return target


@dataclass(frozen=True)
class CacheTraffic:
    '''The bytes held by the caches of one pass after it, the bytes loaded from them
    and appended to them by the pass, the operations of the pass, and the seconds of the
    operations and of the bytes moved at the rates of a machine.'''
    held_bytes: int
    loaded_bytes: int
    appended_bytes: int
    operations: int
    seconds: float

    def moved_bytes(self) -> int:
        return self.loaded_bytes + self.appended_bytes


def entries_of(array: cat.Array, sizes: Mapping[str, int]) -> int:
    return math.prod(cache_contents.size_of(axis.local_size(), sizes)
                     for axis in array.shape())


def keeps_every_earlier_token(grab: Para.CacheGrab) -> bool:
    return tuple(grab.size.shape())[0] == old_tokens


@dataclass(frozen=True)
class PassTally:
    '''The cache seeds of a pass and its counted operations, read off the pass once and
    evaluated at any sizes.'''
    grabs: tuple[Para.CacheGrab, ...]
    drops: tuple[Para.CacheDrop, ...]
    operations: tuple[count_pass_operations.NodeOperations, ...]

    @classmethod
    def of(cls, expression: cat.BroadcastedCategory) -> PassTally:
        written_out = WriteOutCaches()(expression)
        return cls(
            grabs=tuple(tutil.type_search(Para.CacheGrab, written_out)),
            drops=tuple(tutil.type_search(Para.CacheDrop, written_out)),
            operations=tuple(count_pass_operations.operations_of_a_pass(written_out)))

    def held_entries(self, sizes: Mapping[str, int]) -> int:
        '''The entries loaded, and the entries appended to every slot whose grab reads
        every earlier token.'''
        growing = {grab.tape for grab in self.grabs if keeps_every_earlier_token(grab)}
        return (sum(entries_of(grab.size, sizes) for grab in self.grabs)
                + sum(entries_of(drop.size, sizes) for drop in self.drops
                      if drop.tape in growing))

    def traffic_at(self, sizes: Mapping[str, int],
                   machine: collective_cost.MachineRates) -> CacheTraffic:
        '''The traffic of the pass with every size bound by the bodies of its name.'''
        loaded = sum(entries_of(grab.size, sizes) for grab in self.grabs)
        appended = sum(entries_of(drop.size, sizes) for drop in self.drops)
        operations = count_pass_operations.operations_at_sizes(self.operations, sizes)
        moved_bytes = machine.bytes_per_element * (loaded + appended)
        return CacheTraffic(
            held_bytes=machine.bytes_per_element * self.held_entries(sizes),
            loaded_bytes=machine.bytes_per_element * loaded,
            appended_bytes=machine.bytes_per_element * appended,
            operations=operations,
            seconds=(operations / machine.matrix_operations_per_second
                     + moved_bytes / machine.memory_bytes_per_second))

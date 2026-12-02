# Claude Opus 5.5 (1M context), effort 40.
'''The operations of a form of a recurrence and the number of loop iterations that run
one after another, read off the morphism at given sizes.

Every operation is read through the rule `performance_modeling.morphism_work` registers
for its operator. A contraction of two operands that sums over an axis is a product of
matrices and runs on the matrix unit of a GPU, the tensor cores. Every other counted
operation runs on the scalar units. A repeated block multiplies the operations inside
it by its repetition, and a box multiplies the operations of its body by its degree.
A view and a covariant write read and place entries and are not counted, and neither is
an operator with no registered rule, such as a constant.

A loop writes the output of one token or one chunk into an output over every token by
a covariant write, which holds the universal unit at every other token, and adds the
written array to the output so far. The addition changes the entries the write placed
and no other, so it is counted at the entries written. The count follows each wire of a
composition from the covariant write that produced it, through products and
rearrangements, to the addition that reads it.

A loop is a repeated block holding a `Para.StreamGrab`, whose iterations read the loop
variables the iteration before wrote. Its iterations run one after another, so a loop
of `n` iterations around a body of `m` sequential steps takes `n m` steps, and an
operation outside every loop is one step. The parts of a composition run one after
another and the factors of a product side by side, so the steps of a composition are
the sum of the steps of its parts and the steps of a product the greatest among its
factors.
'''
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import advanced_axis_dynamics.data_structure.Operators as aops
import caching.algebra.cache_contents as cache_contents
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import para.data_structure.Para as Para
import para.data_structure.ParaWrap as para_wrap
import performance_modeling.morphism_work as morphism_work
import term_utilities.term_utilities as tutil

MATRIX_RESOURCE = 'matrix'

type WrittenEntries = tuple[int | None, ...]
'''For every wire, the entries a covariant write placed on it, or `None` for a wire
no covariant write produced.'''


@dataclass(frozen=True)
class FormCost:
    '''The operations on the matrix unit, the operations on the scalar units, and the
    loop iterations that run one after another.'''
    matrix_operations: int
    scalar_operations: int
    sequential_steps: int

    def total_operations(self) -> int:
        return self.matrix_operations + self.scalar_operations

    def seconds_at(self, matrix_operations_per_second: float,
                   scalar_operations_per_second: float) -> float:
        '''The seconds of the operations at the two rates, with nothing overlapped and
        no time for memory.'''
        return (self.matrix_operations / matrix_operations_per_second
                + self.scalar_operations / scalar_operations_per_second)


NO_COST = FormCost(matrix_operations=0, scalar_operations=0, sequential_steps=0)
ONE_STEP = FormCost(matrix_operations=0, scalar_operations=0, sequential_steps=1)


@dataclass(frozen=True)
class CountedPart:
    '''The cost of a part of a composition, and the entries written on each wire it
    hands out.'''
    cost: FormCost
    written: WrittenEntries


def is_a_loop(block: cat.Block) -> bool:
    return (block.block_tag.repetition != nm.Integer(1)
            and any(True for _ in tutil.type_search(Para.StreamGrab, block.body)))


def entries_of(array: cat.Array, sizes: Mapping[str, int]) -> int:
    return math.prod(cache_contents.size_of(axis.local_size(), sizes)
                     for axis in array.shape())


def unwritten(term: cat.Morphism) -> WrittenEntries:
    return (None,) * len(term.cod())


def cost_of_an_operation(node: cat.Broadcasted, sizes: Mapping[str, int]) -> FormCost:
    try:
        work = morphism_work.read_symbolic_work(node)
    except morphism_work.UnsupportedWork:
        return ONE_STEP
    operations = cache_contents.size_of(work.operations, sizes)
    is_on_the_matrix_unit = work.compute_resource == MATRIX_RESOURCE
    return FormCost(
        matrix_operations=operations if is_on_the_matrix_unit else 0,
        scalar_operations=0 if is_on_the_matrix_unit else operations,
        sequential_steps=1)


def in_sequence(costs: list[FormCost]) -> FormCost:
    return FormCost(
        matrix_operations=sum(cost.matrix_operations for cost in costs),
        scalar_operations=sum(cost.scalar_operations for cost in costs),
        sequential_steps=sum(cost.sequential_steps for cost in costs))


def side_by_side(costs: list[FormCost]) -> FormCost:
    return FormCost(
        matrix_operations=sum(cost.matrix_operations for cost in costs),
        scalar_operations=sum(cost.scalar_operations for cost in costs),
        sequential_steps=max((cost.sequential_steps for cost in costs), default=0))


def repeated(cost: FormCost, times: int, runs_in_sequence: bool) -> FormCost:
    return FormCost(
        matrix_operations=times * cost.matrix_operations,
        scalar_operations=times * cost.scalar_operations,
        sequential_steps=(times * max(cost.sequential_steps, 1) if runs_in_sequence
                          else cost.sequential_steps))


def count_a_composition(parts: tuple[cat.Morphism, ...], sizes: Mapping[str, int],
                        written: WrittenEntries) -> CountedPart:
    costs: list[FormCost] = []
    for part in parts:
        counted = count_a_part(part, sizes, written)
        costs.append(counted.cost)
        written = counted.written
    return CountedPart(cost=in_sequence(costs), written=written)


def count_a_product(factors: tuple[cat.Morphism, ...], sizes: Mapping[str, int],
                    written: WrittenEntries) -> CountedPart:
    costs: list[FormCost] = []
    handed_out: list[int | None] = []
    start = 0
    for factor in factors:
        read = len(factor.dom())
        counted = count_a_part(factor, sizes, written[start:start + read])
        costs.append(counted.cost)
        handed_out.extend(counted.written)
        start += read
    return CountedPart(cost=side_by_side(costs), written=tuple(handed_out))


def count_an_addition(node: cat.Broadcasted, sizes: Mapping[str, int],
                      written: WrittenEntries) -> CountedPart:
    '''An addition that reads a covariant write costs one operation per entry
    written, and any other addition is counted by its rule.'''
    placed = [entries for entries in written if entries is not None]
    if not placed:
        return CountedPart(cost=cost_of_an_operation(node, sizes), written=(None,))
    return CountedPart(
        cost=FormCost(matrix_operations=0, scalar_operations=sum(placed),
                      sequential_steps=1),
        written=(None,))


def count_a_part(term: cat.Morphism, sizes: Mapping[str, int],
                 written: WrittenEntries) -> CountedPart:
    match term:
        case cat.Composed(content=parts):
            return count_a_composition(parts, sizes, written)
        case cat.ProductOfMorphisms(content=parts):
            return count_a_product(parts, sizes, written)
        case cat.Rearrangement():
            return CountedPart(cost=NO_COST,
                               written=tuple(written[index] for index in term.mapping))
        case cat.Broadcasted(operator=aops.CovariantView()):
            return CountedPart(cost=ONE_STEP,
                               written=(entries_of(term.dom()[0], sizes),))
        case cat.Broadcasted(operator=ops.AdditionOp()):
            return count_an_addition(term, sizes, written)
    return CountedPart(cost=cost_of_a_form(term, sizes), written=unwritten(term))


def cost_of_a_form(term: object, sizes: Mapping[str, int]) -> FormCost:
    '''The operations and the sequential steps of `term` with every size bound by the
    bodies of its name.'''
    match term:
        case cat.Composed() | cat.ProductOfMorphisms():
            return count_a_part(term, sizes, (None,) * len(term.dom())).cost
        case cat.Block(body=body, block_tag=block_tag):
            inner = cost_of_a_form(body, sizes)
            if block_tag.repetition == nm.Integer(1):
                return inner
            return repeated(inner, cache_contents.size_of(block_tag.repetition, sizes),
                            runs_in_sequence=is_a_loop(term))
        case para_wrap.ParaWrap(body=body):
            return cost_of_a_form(body, sizes)
        case cat.Broadcasted(operator=ops.BlockOperator(block=block)):
            degree = cache_contents.size_of(nm.Multiplication.template(
                *(axis.local_size() for axis in term.degree())), sizes)
            return repeated(cost_of_a_form(block, sizes), degree,
                            runs_in_sequence=False)
        case cat.Broadcasted(operator=ops.View() | aops.CovariantView()):
            return ONE_STEP
        case cat.Broadcasted():
            return cost_of_an_operation(term, sizes)
    return NO_COST

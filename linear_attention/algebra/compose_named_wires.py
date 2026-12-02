# Claude Opus 5.5 (1M context), effort 40.
'''A composition written as operations applied to named wires.

A morphism with many operands is built by a chain of rearrangements, each placing the
operands of the next operation first and holding every other wire beside it. Writing
each rearrangement as a tuple of positions makes the chain unreadable, because a
position depends on every operation before it. `WiredComposition` keeps a name for
every wire and builds each rearrangement from the names an operation reads, so a step
states which arrays it reads and which it writes:

    wired = WiredComposition.starting_from((('q', queries), ('k', keys)))
    wired = wired.then(contraction, reads=('q', 'k'), writes=('scores',))
    morphism = wired.ending_with(('scores',))

A wire an operation reads is consumed unless it is named in `keeping`, in which case
the rearrangement copies it. `ending_with` deletes every wire it does not name.
`then_in_a_block` applies a run of steps to some of the wires as one titled
`cat.Block`, so a diagram draws the run as one coloured region.
'''
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat


class WireNotPresent(KeyError):
    '''A step reads a name no wire carries.'''


class WireWrittenTwice(ValueError):
    '''A step writes a name a wire already carries.'''


class OperationDoesNotFit(ValueError):
    '''An operation whose domain or codomain does not match the wires named for it.'''


type NamedWire = tuple[str, cat.Array]


@dataclass(frozen=True)
class WiredComposition:
    '''The composition built so far, from the wires it started with, and the named
    wires it hands out.'''
    morphism: cat.Morphism
    wires: tuple[NamedWire, ...]

    @classmethod
    def starting_from(cls, wires: tuple[NamedWire, ...]) -> WiredComposition:
        return cls(
            morphism=cat.ProdObject(tuple(array for _, array in wires)).identity(),
            wires=wires)

    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.wires)

    def position_of(self, name: str) -> int:
        names = self.names()
        if name not in names:
            raise WireNotPresent(f'no wire named {name!r} among {names}')
        return names.index(name)

    def then(self, operation: cat.Morphism, reads: tuple[str, ...],
             writes: tuple[str, ...],
             keeping: tuple[str, ...] = ()) -> WiredComposition:
        '''The composition followed by `operation` applied to the wires `reads`, which
        hands out the wires `writes` ahead of every wire it did not read and of every
        wire in `keeping`.'''
        if len(operation.dom()) != len(reads) or len(operation.cod()) != len(writes):
            raise OperationDoesNotFit(
                f'an operation of {len(operation.dom())} operands and '
                f'{len(operation.cod())} results applied to {reads} writing {writes}')
        held = tuple(index for index, name in enumerate(self.names())
                     if name not in reads or name in keeping)
        written = set(writes) & {self.wires[index][0] for index in held}
        if written:
            raise WireWrittenTwice(f'{sorted(written)} are written and still held')
        routed = tuple(self.position_of(name) for name in reads) + held
        arrays = tuple(array for _, array in self.wires)
        held_identity = cat.ProdObject(
            tuple(arrays[index] for index in held)).identity()
        step = cat.Rearrangement(routed, arrays) @ (operation * held_identity)
        return WiredComposition(
            morphism=self.morphism @ step,
            wires=(*zip(writes, operation.cod()),
                   *(self.wires[index] for index in held)))

    def array_named(self, name: str) -> cat.Array:
        return self.wires[self.position_of(name)][1]

    def then_in_a_block(
        self, steps: Callable[[WiredComposition], WiredComposition],
        reads: tuple[str, ...], writes: tuple[str, ...], title: str, fill_color: str,
        keeping: tuple[str, ...] = (), description: str | None = None,
    ) -> WiredComposition:
        '''The composition followed by `steps` applied to the wires `reads`, held in
        one block titled `title` that hands out the wires `writes`.'''
        inner = steps(WiredComposition.starting_from(
            tuple((name, self.array_named(name)) for name in reads)))
        block = cat.Block.template(inner.ending_with(writes), title=title,
                                   fill_color=fill_color, description=description)
        return self.then(block, reads=reads, writes=writes, keeping=keeping)

    def ending_with(self, names: tuple[str, ...]) -> cat.Morphism:
        arrays = tuple(array for _, array in self.wires)
        return self.morphism @ cat.Rearrangement(
            tuple(self.position_of(name) for name in names), arrays)

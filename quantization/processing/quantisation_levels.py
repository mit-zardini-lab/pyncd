# Claude Fable 5.2, effort low.
'''The quantisation levels of a model: the named policies it is quantised under.

A released model is often published several times, once for each number format its
weights are stored in, and each publication runs with quantisations of its own. A
`QuantisationLevel` names one of them. It pairs a `QuantizationPolicy` with the
identifier a file, an address and a table key carry, and with the title a reader sees.
A model states its levels as a tuple, in the order a selector lists them, and every
later step reads the tuple: `quantise_at_every_level` quantises one expression under
each level, `level_identified` finds a level by its identifier, and
`notebooks/display/quantisation_level_variants.py` writes the variants of an
interactive page from the same tuple. Adding a level to a model is adding one entry
to its tuple.

A level is written from another with `with_weights_held_in`, which names the weights
stored in another format and the format their operands are rounded to, and leaves
every other quantisation of the policy as it was.

`obsidian/04-quantization/Quantization.md` states the package.
'''
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import data_structure.Category as cat
import quantization.data_structure.Quantization as Quantization
import quantization.processing.quantise_model as quantise_model

type Quantisation = Quantization.Quantified[Any]


class LevelsAreInconsistent(ValueError):
    '''Two levels of one model carry one identifier, or an identifier names no
    level.'''


@dataclass(frozen=True)
class QuantisationLevel:
    '''One set of quantisations a model runs with.

    `identifier` is lowercase letters, digits and single hyphens, because it is a
    segment of the address of a page. `title` is the short name a selector shows, such
    as `MXFP4`. `source` says in one clause which release and which code the policy was
    read from, and follows the words "as" or "from" in a sentence.'''
    identifier: str
    title: str
    source: str
    policy: quantise_model.QuantizationPolicy


def check_levels(levels: Sequence[QuantisationLevel]) -> None:
    identifiers = [level.identifier for level in levels]
    repeated = sorted({identifier for identifier in identifiers
                       if identifiers.count(identifier) > 1})
    if repeated:
        raise LevelsAreInconsistent(
            f'the identifiers {repeated} name two levels each')


def level_identified(
    levels: Sequence[QuantisationLevel], identifier: str,
) -> QuantisationLevel:
    for level in levels:
        if level.identifier == identifier:
            return level
    raise LevelsAreInconsistent(
        f'{identifier!r} names none of the levels '
        f'{[level.identifier for level in levels]}')


def with_weights_held_in(
    policy: quantise_model.QuantizationPolicy,
    weights: Mapping[str, Quantisation],
    rounded_operands: Quantisation,
) -> quantise_model.QuantizationPolicy:
    '''`policy` with each weight named by `weights` read at the quantisation given
    for it, and with `rounded_operands` as the quantisation an operand is rounded to
    in front of a projection whose weight has fewer bits than an activation. Naming
    the activation quantisation as `rounded_operands` leaves every such operand as it
    arrives.'''
    return replace(policy, weights={**policy.weights, **weights},
                   rounded_operands=rounded_operands)


def quantise_at_level(
    model: cat.Morphism, level: QuantisationLevel,
) -> quantise_model.QuantisedModel:
    return quantise_model.quantise_model(model, level.policy)


def quantise_at_every_level(
    model: cat.Morphism, levels: Sequence[QuantisationLevel],
) -> dict[str, quantise_model.QuantisedModel]:
    '''`model` quantised under each of `levels`, by the identifier of the level and
    in the order of `levels`.'''
    check_levels(levels)
    return {level.identifier: quantise_at_level(model, level) for level in levels}

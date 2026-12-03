# Claude Fable 5.2, effort low.
'''The variants of an interactive page for one pass of a model drawn at every
quantisation level, and in the reals.

A pass is one group of the selector of a page, such as Decode or Cached. A page that
draws a pass at several quantisation levels carries one variant for each level and one
variant in the reals. `variants_of_pass` writes them from a `PassAtEveryLevel`, which
names the group, the levels of `quantization.processing.quantisation_levels`, and how
the term, the settings and the detail of a level are found.

The identifier of a variant is the identifier of its group, a hyphen, and the
identifier of its level, as `decode-mxfp4`, and the variant in the reals ends in
`unquantised`, as `decode-unquantised`. The diagram viewer of the lab website reads
the levels of a pass from those identifiers: within one group, every variant sharing
the prefix of a variant ending in `-unquantised` is that pass at one level, and the
toolbar of the viewer lists the levels beside the reals. A page with one level may
keep the identifier `quantised` for it, as the pages written before 2026-12-03 do.

The variant in the reals carries no term. The page derives it in the browser from the
variant of the first level with `PageFunctor.DEQUANTISE`, so the levels of a pass must
all come off to one model in the reals, and the validator of a model checks that they
do.

`obsidian/06-practice/Website Notebooks.md` states the pages.
'''
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import data_structure.Category as cat
import quantization.processing.quantisation_levels as quantisation_levels

import notebooks.display.notebook_diagrams as notebook_diagrams

UNQUANTISED_IDENTIFIER = 'unquantised'
UNQUANTISED_TITLE = 'Unquantised'


class PassHasNoLevel(ValueError):
    '''A pass was given no quantisation level, so nothing carries the term its
    variant in the reals is derived from.'''


@dataclass(frozen=True)
class PassAtEveryLevel:
    '''One pass of a model, as a page draws it.

    `term_at` returns the quantised term of the pass at a level, `settings_at` the
    settings the variant of that level is drawn under, and `detail_at` the line
    written under its title in the selector. `settings_in_the_reals` and
    `detail_in_the_reals` are those of the variant in the reals.'''
    group: notebook_diagrams.PageVariantGroup
    levels: Sequence[quantisation_levels.QuantisationLevel]
    term_at: Callable[[quantisation_levels.QuantisationLevel], cat.Morphism]
    settings_at: Callable[
        [quantisation_levels.QuantisationLevel], notebook_diagrams.DiagramSettings]
    detail_at: Callable[[quantisation_levels.QuantisationLevel], str]
    settings_in_the_reals: notebook_diagrams.DiagramSettings
    detail_in_the_reals: str


def variant_identifier(
    group: notebook_diagrams.PageVariantGroup, level_identifier: str,
) -> str:
    return f'{group.identifier}-{level_identifier}'


def variants_of_pass(
    drawn: PassAtEveryLevel,
) -> tuple[notebook_diagrams.PageVariant, ...]:
    '''The variant of `drawn` in the reals, derived from the variant of its first
    level, followed by one variant for each level in the order of the levels.'''
    quantisation_levels.check_levels(drawn.levels)
    if not drawn.levels:
        raise PassHasNoLevel(f'the pass {drawn.group.title!r} names no level')
    in_the_reals = notebook_diagrams.PageVariant(
        identifier=variant_identifier(drawn.group, UNQUANTISED_IDENTIFIER),
        group=drawn.group, title=UNQUANTISED_TITLE,
        detail=drawn.detail_in_the_reals,
        settings=drawn.settings_in_the_reals,
        derived_from=variant_identifier(drawn.group, drawn.levels[0].identifier),
        functor=notebook_diagrams.PageFunctor.DEQUANTISE)
    at_each_level = tuple(
        notebook_diagrams.PageVariant(
            identifier=variant_identifier(drawn.group, level.identifier),
            group=drawn.group, title=level.title, detail=drawn.detail_at(level),
            term=drawn.term_at(level), settings=drawn.settings_at(level))
        for level in drawn.levels)
    return (in_the_reals, *at_each_level)

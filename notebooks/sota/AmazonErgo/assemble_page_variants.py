# Claude Fable 5.2, effort low.
'''The forms of Amazon Ergo that one interactive page switches between, and the
settings the page is written under.

The page has two groups. Decode is the model reading every token of the prompt, with
no cache, drawn in the CausalSlide by `slide_causal_reads`. Cached is the pass over the
new tokens, derived by `derive_cached_amazon_ergo`. Each group holds a variant named
Unquantised, in the reals, and one variant for each level of
`released_quantisation_levels.LEVELS`: BF16, MXFP8 and MXFP4, the three released
checkpoints. `quantisation_level_variants.variants_of_pass` writes the variants of a
group from that tuple, so a level added to the tuple is drawn by the page with no
change here. The page takes each variant in the reals from the BF16 variant of its
group by removing the quantisations, as the page of GLM-5.3 does.

`notebooks/website/modern/AmazonErgo.ipynb` writes the page with `page_settings` and
`page_variants`.
'''
from __future__ import annotations

import dataclasses

import notebooks.display.explain_cached_reads as explain_cached_reads
import data_structure.Category as cat
import quantization.processing.quantisation_levels as quantisation_levels

import notebooks.display.notebook_diagrams as notebook_diagrams
import notebooks.display.quantisation_level_variants as quantisation_level_variants
import notebooks.display.sota_figures as figures
import notebooks.sota.AmazonErgo.operator_explanations as operator_explanations
import notebooks.sota.AmazonErgo.quantised_whole_model as quantised_whole_model
import notebooks.sota.AmazonErgo.released_quantisation_levels as released_quantisation_levels

PAGE_SLUG = 'AmazonErgo'
PAGE_TITLE = 'Amazon Ergo'
INITIAL_VARIANT = 'decode-unquantised'
PAGE_WIDTH = 1500
'''The wrap width every form is drawn at. The notebook draws the whole model inline at
the same setting, in the reals and quantised. In those figures each row holds one
layer, which is two gated residuals side by side: layer 0 beside the embedding, the
sliding window layers of layers 1 to 3, the full attention layer closing them, the
sliding window layers of the repeated group, and the full attention layer closing
that group beside the output logits. The setting was 1200 while the mix of a gated
residual stood in a box. The mix has been written out in a block since 2026-12-03,
and the setting was chosen again from the inline figures at 1300, 1500 and 1700. At
1300 a row holds one gated residual.'''

DECODE_GROUP = notebook_diagrams.PageVariantGroup('decode', 'Decode')
CACHED_GROUP = notebook_diagrams.PageVariantGroup('cached', 'Cached')


def page_settings(
    mode: notebook_diagrams.DiagramMode,
) -> notebook_diagrams.DiagramSettings:
    '''The settings of the page: the legend and an inspection box over every block,
    operator, weight, view and cast, the body of every box left out of the figure and
    shown in its inspection box, and the quantisation kept on every wire.'''
    return quantised_whole_model.with_quantised_explanation_tables(
        figures.DiagramSettings(
            mode=mode,
            display_mode=figures.DisplayMode.FAST,
            tape=figures.TapePresentation.ABSORBED,
            axis_sizes=figures.AxisSizes.SUBSCRIPT,
            axis_label_font_size=0.8,
            block_recycling=figures.BlockRecycling.RECYCLED,
            advanced_display=figures.AdvancedDisplay.INTERACTIVE,
            expanded_parameters=figures.ExpandedParameters.WEIGHT_ARRAYS,
            clean_quantisation_labels=False,
            sub_blocks=figures.SubBlocks.NO_BODIES,
            title=PAGE_TITLE))


def in_the_reals(
    settings: notebook_diagrams.DiagramSettings,
) -> notebook_diagrams.DiagramSettings:
    '''`settings` with the inspection tables of the model in the reals, whose roles
    name no quantisation.'''
    return operator_explanations.with_explanation_tables(settings)


def drawn_at_level(
    settings: notebook_diagrams.DiagramSettings, term: cat.Morphism,
    level: quantisation_levels.QuantisationLevel,
) -> notebook_diagrams.DiagramSettings:
    '''`settings` at the width of the page, with the released sizes of `term` and the
    roles of the weights at `level`.'''
    return released_quantisation_levels.with_explanation_tables_at(
        dataclasses.replace(
            settings, width=PAGE_WIDTH,
            assigned_sizes=quantised_whole_model.released_assigned_sizes(term)),
        level.identifier)


def decode_pass(
    settings: notebook_diagrams.DiagramSettings,
) -> quantisation_level_variants.PassAtEveryLevel:
    def term_at(level: quantisation_levels.QuantisationLevel) -> cat.Morphism:
        return released_quantisation_levels.forms_at(level.identifier).slid

    def settings_at(
        level: quantisation_levels.QuantisationLevel,
    ) -> notebook_diagrams.DiagramSettings:
        return drawn_at_level(settings, term_at(level), level)

    return quantisation_level_variants.PassAtEveryLevel(
        group=DECODE_GROUP, levels=released_quantisation_levels.LEVELS,
        term_at=term_at, settings_at=settings_at,
        detail_at=lambda level: (
            f'Every token of the prompt, with no cache, as {level.source}'),
        settings_in_the_reals=in_the_reals(
            settings_at(released_quantisation_levels.LEVELS[0])),
        detail_in_the_reals='Every token of the prompt, with no cache, in the reals')


def cached_pass(
    settings: notebook_diagrams.DiagramSettings,
) -> quantisation_level_variants.PassAtEveryLevel:
    def term_at(level: quantisation_levels.QuantisationLevel) -> cat.Morphism:
        return released_quantisation_levels.forms_at(level.identifier).cached

    def settings_at(
        level: quantisation_levels.QuantisationLevel,
    ) -> notebook_diagrams.DiagramSettings:
        return explain_cached_reads.with_cached_read_explanations(
            drawn_at_level(settings, term_at(level), level))

    return quantisation_level_variants.PassAtEveryLevel(
        group=CACHED_GROUP, levels=released_quantisation_levels.LEVELS,
        term_at=term_at, settings_at=settings_at,
        detail_at=lambda level: (
            'The new tokens, with the keys and the values cached in BF16, as '
            f'{level.source}'),
        settings_in_the_reals=explain_cached_reads.with_cached_read_explanations(
            in_the_reals(settings_at(released_quantisation_levels.LEVELS[0]))),
        detail_in_the_reals=(
            'The new tokens, with the keys and the values cached, in the reals'))


def page_variants(
    settings: notebook_diagrams.DiagramSettings,
) -> tuple[notebook_diagrams.PageVariant, ...]:
    '''The variants of the page: for each of the two passes, the variant in the
    reals, derived from the variant of the first level, and one variant for each
    level, drawn under `settings` with its own sizes and the roles of its level.'''
    return (*quantisation_level_variants.variants_of_pass(decode_pass(settings)),
            *quantisation_level_variants.variants_of_pass(cached_pass(settings)))

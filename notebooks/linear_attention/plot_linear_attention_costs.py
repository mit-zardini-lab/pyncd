# Claude Opus 5.5 (1M context), effort 40.
'''The charts of `SurveyingLinearAttention.ipynb`.

Each chart draws at most three series in the first three slots of the categorical
palette of the dataviz reference, which stay distinguishable to readers with a
deficiency of colour vision, and labels each line at its end so that no reader has to
match a colour against a legend.
'''
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

SURFACE = '#fcfcfb'
PRIMARY_TEXT = '#0b0b0b'
SECONDARY_TEXT = '#52514e'
GRID = '#e4e3df'
SERIES_COLOURS = ('#2a78d6', '#eb6834', '#1baf7a')


@dataclass(frozen=True)
class Series:
    label: str
    values: Sequence[float]


def styled_panel(panel: plt.Axes) -> None:
    panel.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        panel.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        panel.spines[side].set_color(SECONDARY_TEXT)
    panel.tick_params(colors=SECONDARY_TEXT, labelsize=9)
    panel.grid(True, color=GRID, linewidth=0.8)
    panel.set_axisbelow(True)


def label_at_the_end(panel: plt.Axes, xs: Sequence[float], series: Series,
                     colour: str) -> None:
    panel.annotate(series.label, (xs[-1], series.values[-1]), xytext=(6, 0),
                   textcoords='offset points', va='center', fontsize=9,
                   color=PRIMARY_TEXT)
    panel.plot([xs[-1]], [series.values[-1]], marker='o', markersize=4, color=colour)


def plot_lines(panel: plt.Axes, xs: Sequence[float], every_series: Sequence[Series],
               with_markers: bool) -> None:
    for series, colour in zip(every_series, SERIES_COLOURS):
        panel.plot(xs, series.values, color=colour, linewidth=2,
                   marker='o' if with_markers else None, markersize=4)
        label_at_the_end(panel, xs, series, colour)


def tokens_label(count: float, _: int) -> str:
    if count >= 1 << 20:
        return f'{count / (1 << 20):g}M'
    if count >= 1 << 10:
        return f'{count / (1 << 10):g}K'
    return f'{count:g}'


def bytes_label(count: float, _: int) -> str:
    for unit, scale in (('TB', 1e12), ('GB', 1e9), ('MB', 1e6), ('KB', 1e3)):
        if count >= scale:
            return f'{count / scale:g} {unit}'
    return f'{count:g} B'


def plot_memory_against_context(context_lengths: Sequence[int],
                                every_series: Sequence[Series], title: str) -> Figure:
    '''The bytes one sequence keeps between passes against the tokens it has read, on
    logarithmic axes.'''
    figure, panel = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    styled_panel(panel)
    plot_lines(panel, context_lengths, every_series, with_markers=False)
    panel.set_xscale('log', base=2)
    panel.set_yscale('log')
    panel.xaxis.set_major_formatter(FuncFormatter(tokens_label))
    panel.yaxis.set_major_formatter(FuncFormatter(bytes_label))
    panel.set_xlabel('tokens read', color=SECONDARY_TEXT)
    panel.set_ylabel('bytes kept between passes', color=SECONDARY_TEXT)
    panel.set_title(title, color=PRIMARY_TEXT, fontsize=11, loc='left')
    panel.set_xlim(context_lengths[0], context_lengths[-1] * 6)
    figure.tight_layout()
    return figure


def plot_recall_errors(pair_counts: Sequence[int], every_series: Sequence[Series],
                       key_width: int) -> Figure:
    '''The error of the values a state returns against the pairs written into it, with
    the width of a key marked.'''
    figure, panel = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    styled_panel(panel)
    plot_lines(panel, pair_counts, every_series, with_markers=True)
    panel.axvline(key_width, color=SECONDARY_TEXT, linewidth=1, linestyle='--')
    panel.annotate(f'key width {key_width}', (key_width, 0.02), xytext=(4, 0),
                   textcoords='offset points', fontsize=9, color=SECONDARY_TEXT,
                   xycoords=('data', 'axes fraction'))
    panel.set_xscale('log', base=2)
    panel.set_xlabel('key-value pairs written', color=SECONDARY_TEXT)
    panel.set_ylabel('error of the value read back', color=SECONDARY_TEXT)
    panel.set_title('Reading back every key after writing all the pairs',
                    color=PRIMARY_TEXT, fontsize=11, loc='left')
    panel.set_xlim(pair_counts[0], pair_counts[-1] * 4)
    panel.set_ylim(bottom=0)
    figure.tight_layout()
    return figure


def plot_seconds_against_tokens(token_counts: Sequence[int],
                                every_series: Sequence[Series], title: str) -> Figure:
    '''Estimated seconds of a form against the tokens of the sequence, on logarithmic
    axes.'''
    figure, panel = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    styled_panel(panel)
    plot_lines(panel, token_counts, every_series, with_markers=True)
    panel.set_xscale('log', base=2)
    panel.set_yscale('log')
    panel.xaxis.set_major_formatter(FuncFormatter(tokens_label))
    panel.set_xlabel('tokens in the sequence', color=SECONDARY_TEXT)
    panel.set_ylabel('estimated seconds per layer', color=SECONDARY_TEXT)
    panel.set_title(title, color=PRIMARY_TEXT, fontsize=11, loc='left')
    panel.set_xlim(token_counts[0], token_counts[-1] * 6)
    figure.tight_layout()
    return figure

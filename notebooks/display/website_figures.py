# Claude Opus 5.5, effort 40.
'''Carrying a figure in the output of a notebook cell, for a page holding the notebook.

Under `DiagramMode.WEBSITE`, `notebook_diagrams.show_diagram` and
`notebook_diagrams.show_page_variants` display one output in the cell under the MIME
type `application/vnd.pyncd.figure+json`, beside a line of plain text that a notebook
viewer shows in its place. The output holds the JSON elements a page written under
HTML holds, keyed by the id tsncd reads each element from: the `dataUpdate` under
`tsncd-embedded-message` and, where the settings carry localisations, their element
under `tsncd-localisations`, or the variants of a page under `tsncd-variants`. It also
holds the caption of the call and the form the figure was asked to be drawn in, because
a page opens in the all-broadcasted form whatever its message says, per *A page that
switches its form and its theme* in `obsidian/05-backends/Diagram Wire Format.md`.

`websites/export_notebook_page.py` executes a notebook with `PYNCD_DIAGRAMS=website`,
reads each such output and writes it into a frame of the page it exports, which runs
tsncd's bundle on the elements exactly as a page written under HTML does.
`obsidian/05-backends/Exporting Notebooks as Websites.md` states the page.
'''
from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

import IPython.display as display

FIGURE_MIME_TYPE = 'application/vnd.pyncd.figure+json'
FIGURE_RECORD_VERSION = 1
PLAIN_TEXT_OF_A_FIGURE = (
    '(a tsncd figure, drawn on the page websites/export_notebook_page.py writes)')


class FigureRecord(TypedDict):
    '''The data of one figure output. `elements` maps the id of each JSON element a
    page holds to its contents, and `form` is the value of a `wst.DiagramForm`.'''
    version: int
    caption: str | None
    form: str
    elements: dict[str, object]


def figure_record(
    elements: Mapping[str, object], caption: str | None, form: str,
) -> FigureRecord:
    return {'version': FIGURE_RECORD_VERSION, 'caption': caption, 'form': form,
            'elements': dict(elements)}


def display_figure_record(record: FigureRecord) -> None:
    '''Display `record` in the output of the running cell.'''
    display.display(
        {FIGURE_MIME_TYPE: record, 'text/plain': PLAIN_TEXT_OF_A_FIGURE}, raw=True)

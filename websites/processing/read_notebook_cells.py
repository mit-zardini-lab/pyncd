# Claude Opus 5.5, effort 40.
'''Reading an executed notebook into the cells and outputs a page shows.

Every markdown cell, every markdown or LaTeX output and the caption of every figure is a
`render_markdown.MarkdownSource`, and `NotebookContents.sources` lists them in the
order the page holds them, so that `render_markdown.parse_page_markdown` parses all of
them before any is rendered. A figure output carries the record
`notebooks/display/website_figures.py` displays, and figures are numbered from one in
the order the notebook draws them. A quantity table is displayed under
`QUANTITY_TABLE_MIME_TYPE` beside its decimal rendering in `text/markdown`, as

    {"title": str, "caption": str | null, "columns": [str],
     "rows": [{"cells": [cell, ...], "is_reference": bool}]}

where a cell is `{"text": str}` or `{"decimal": str, "binary": str}`. Its title, its
caption, its column labels and its text cells are markdown sources of one line, so an
equation or a link in them is rendered as prose is. An output holding several MIME
types is read as the first type of `PREFERRED_MIME_TYPES` it holds.
'''
from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import notebooks.display.website_figures as website_figures
import websites.processing.render_markdown as render_markdown

ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
IMAGE_MIME_TYPES = ('image/svg+xml', 'image/png', 'image/jpeg', 'image/gif')
QUANTITY_TABLE_MIME_TYPE = 'application/vnd.pyncd.quantity-table+json'
PREFERRED_MIME_TYPES = (
    website_figures.FIGURE_MIME_TYPE, QUANTITY_TABLE_MIME_TYPE, 'text/html',
    *IMAGE_MIME_TYPES, 'text/markdown', 'text/latex', 'text/plain')


class MalformedQuantityTable(ValueError):
    '''A quantity table output does not hold the fields its MIME type states.'''


@dataclass(frozen=True)
class StreamOutput:
    '''Text a cell wrote to the stream `name`, which is `stdout` or `stderr`.'''
    name: str
    text: str


@dataclass(frozen=True)
class PlainTextOutput:
    text: str


@dataclass(frozen=True)
class HtmlOutput:
    html: str


@dataclass(frozen=True)
class ImageOutput:
    '''An image, whose `data` is base64 for a raster image and text for an SVG.'''
    mime_type: str
    data: str


@dataclass(frozen=True)
class MarkdownOutput:
    '''Markdown or LaTeX a cell displayed.'''
    source: render_markdown.MarkdownSource


@dataclass(frozen=True)
class FigureOutput:
    '''A figure, numbered from one in the order the notebook draws them.'''
    number: int
    record: website_figures.FigureRecord
    caption: render_markdown.MarkdownSource | None


@dataclass(frozen=True)
class TextCell:
    source: render_markdown.MarkdownSource


@dataclass(frozen=True)
class QuantityCell:
    '''A quantity written in powers of ten, as `6.51 × 10⁶ B`, and in powers of 1024,
    as `6.21 MiB`.'''
    decimal: str
    binary: str


type TableCell = TextCell | QuantityCell


@dataclass(frozen=True)
class QuantityRow:
    '''A row of a quantity table. A reference row holds the baseline the other rows
    are compared with.'''
    cells: tuple[TableCell, ...]
    is_reference: bool


@dataclass(frozen=True)
class QuantityTableOutput:
    title: render_markdown.MarkdownSource
    caption: render_markdown.MarkdownSource | None
    columns: tuple[render_markdown.MarkdownSource, ...]
    rows: tuple[QuantityRow, ...]

    def sources(self) -> Iterator[render_markdown.MarkdownSource]:
        yield self.title
        yield from self.columns
        for row in self.rows:
            yield from (cell.source for cell in row.cells if isinstance(cell, TextCell))
        if self.caption is not None:
            yield self.caption


@dataclass(frozen=True)
class ErrorOutput:
    name: str
    value: str
    traceback: str


type CellOutput = (StreamOutput | PlainTextOutput | HtmlOutput | ImageOutput
                   | MarkdownOutput | FigureOutput | QuantityTableOutput | ErrorOutput)


@dataclass(frozen=True)
class MarkdownCell:
    source: render_markdown.MarkdownSource


@dataclass(frozen=True)
class CodeCell:
    source: str
    outputs: tuple[CellOutput, ...]


type NotebookCell = MarkdownCell | CodeCell


def markdown_sources_of(cell: NotebookCell) -> Iterator[render_markdown.MarkdownSource]:
    if isinstance(cell, MarkdownCell):
        yield cell.source
        return
    for output in cell.outputs:
        if isinstance(output, MarkdownOutput):
            yield output.source
        elif isinstance(output, FigureOutput) and output.caption is not None:
            yield output.caption
        elif isinstance(output, QuantityTableOutput):
            yield from output.sources()


@dataclass(frozen=True)
class NotebookContents:
    cells: tuple[NotebookCell, ...]
    language: str

    def sources(self) -> tuple[render_markdown.MarkdownSource, ...]:
        '''Every markdown source of the page, in the order the page holds them.'''
        return tuple(source for cell in self.cells
                     for source in markdown_sources_of(cell))

    def figures(self) -> tuple[FigureOutput, ...]:
        return tuple(output for cell in self.cells if isinstance(cell, CodeCell)
                     for output in cell.outputs if isinstance(output, FigureOutput))

    def quantity_tables(self) -> tuple[QuantityTableOutput, ...]:
        return tuple(output for cell in self.cells if isinstance(cell, CodeCell)
                     for output in cell.outputs
                     if isinstance(output, QuantityTableOutput))


def without_terminal_codes(text: str) -> str:
    '''`text` without ANSI escapes, and with each line kept from its last carriage
    return, which is what a terminal shows of a line a progress bar rewrote.'''
    return '\n'.join(line.rsplit('\r', 1)[-1]
                     for line in ANSI_ESCAPE.sub('', text).split('\n'))


def joined_streams(outputs: Sequence[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    '''`outputs` with every run of stream outputs to one stream joined into one.'''
    pending: dict[str, Any] | None = None
    for output in outputs:
        if output.get('output_type') == 'stream':
            if pending is not None and pending['name'] == output.get('name'):
                pending = {**pending, 'text': pending['text'] + output.get('text', '')}
                continue
            if pending is not None:
                yield pending
            pending = {'output_type': 'stream', 'name': output.get('name', 'stdout'),
                       'text': output.get('text', '')}
            continue
        if pending is not None:
            yield pending
            pending = None
        yield output
    if pending is not None:
        yield pending


def preferred_mime_type(data: Mapping[str, Any]) -> str | None:
    return next((mime for mime in PREFERRED_MIME_TYPES if mime in data), None)


def text_of(value: Any) -> str:
    return ''.join(value) if isinstance(value, list) else str(value)


def figure_output(record: website_figures.FigureRecord) -> FigureOutput:
    '''The figure of `record`, numbered zero until `with_figures_numbered` runs.'''
    caption = record.get('caption')
    return FigureOutput(
        number=0, record=record,
        caption=None if not caption else render_markdown.MarkdownSource(
            caption, render_markdown.MarkdownLayout.INLINE))


def inline_source(text: str) -> render_markdown.MarkdownSource:
    return render_markdown.MarkdownSource(text, render_markdown.MarkdownLayout.INLINE)


def table_cell(cell: Any) -> TableCell:
    if isinstance(cell, Mapping) and isinstance(cell.get('text'), str):
        return TextCell(inline_source(cell['text']))
    if (isinstance(cell, Mapping) and isinstance(cell.get('decimal'), str)
            and isinstance(cell.get('binary'), str)):
        return QuantityCell(decimal=cell['decimal'], binary=cell['binary'])
    raise MalformedQuantityTable(
        f'the cell {cell!r} holds neither "text" nor "decimal" and "binary"')


def quantity_row(row: Any, column_count: int) -> QuantityRow:
    if not isinstance(row, Mapping) or not isinstance(row.get('cells'), list):
        raise MalformedQuantityTable(f'the row {row!r} holds no list of cells')
    if len(row['cells']) != column_count:
        raise MalformedQuantityTable(
            f'a row holds {len(row["cells"])} cells for {column_count} columns')
    return QuantityRow(cells=tuple(table_cell(cell) for cell in row['cells']),
                       is_reference=bool(row.get('is_reference', False)))


def quantity_table_output(record: Any) -> QuantityTableOutput:
    if not isinstance(record, Mapping) or not isinstance(record.get('title'), str):
        raise MalformedQuantityTable(f'the table {str(record)[:120]!r} holds no title')
    columns = record.get('columns')
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise MalformedQuantityTable(
            f'the table {record["title"]!r} holds the columns {columns!r}')
    caption = record.get('caption')
    return QuantityTableOutput(
        title=inline_source(record['title']),
        caption=(inline_source(caption) if isinstance(caption, str) and caption
                 else None),
        columns=tuple(inline_source(column) for column in columns),
        rows=tuple(quantity_row(row, len(columns)) for row in record.get('rows', ())))


def displayed_output(data: Mapping[str, Any]) -> CellOutput | None:
    mime_type = preferred_mime_type(data)
    match mime_type:
        case None:
            return None
        case website_figures.FIGURE_MIME_TYPE:
            return figure_output(data[mime_type])
        case str() if mime_type == QUANTITY_TABLE_MIME_TYPE:
            return quantity_table_output(data[mime_type])
        case 'text/html':
            return HtmlOutput(text_of(data[mime_type]))
        case 'text/markdown' | 'text/latex':
            return MarkdownOutput(render_markdown.MarkdownSource(
                text_of(data[mime_type]), render_markdown.MarkdownLayout.BLOCK))
        case 'text/plain':
            return PlainTextOutput(without_terminal_codes(text_of(data[mime_type])))
        case _:
            return ImageOutput(mime_type, text_of(data[mime_type]))


def cell_output(output: Mapping[str, Any]) -> CellOutput | None:
    match output.get('output_type'):
        case 'stream':
            return StreamOutput(output['name'], without_terminal_codes(output['text']))
        case 'display_data' | 'execute_result':
            return displayed_output(output.get('data', {}))
        case 'error':
            return ErrorOutput(
                name=output.get('ename', ''), value=output.get('evalue', ''),
                traceback=without_terminal_codes(
                    '\n'.join(output.get('traceback', ()))))
    return None


def notebook_cell(cell: Mapping[str, Any]) -> NotebookCell | None:
    '''`cell` as the page shows it, or `None` for a raw cell or a blank code cell.'''
    source = text_of(cell.get('source', ''))
    if cell.get('cell_type') == 'markdown':
        return MarkdownCell(render_markdown.MarkdownSource(
            source, render_markdown.MarkdownLayout.BLOCK,
            cell.get('attachments') or {}))
    if cell.get('cell_type') != 'code' or not source.strip():
        return None
    outputs = (cell_output(output)
               for output in joined_streams(cell.get('outputs', ())))
    return CodeCell(source=source,
                    outputs=tuple(output for output in outputs if output is not None))


def with_figures_numbered(cells: Sequence[NotebookCell]) -> tuple[NotebookCell, ...]:
    figure_numbers = itertools.count(1)

    def numbered(output: CellOutput) -> CellOutput:
        if isinstance(output, FigureOutput):
            return dataclasses.replace(output, number=next(figure_numbers))
        return output

    return tuple(
        dataclasses.replace(cell, outputs=tuple(map(numbered, cell.outputs)))
        if isinstance(cell, CodeCell) else cell
        for cell in cells)


def notebook_contents(notebook: Mapping[str, Any]) -> NotebookContents:
    '''The cells of `notebook`, as `nbformat` reads it, with their outputs.'''
    cells = (notebook_cell(cell) for cell in notebook.get('cells', ()))
    language = (notebook.get('metadata', {}).get('language_info', {}).get('name')
                or 'python')
    return NotebookContents(
        cells=with_figures_numbered([cell for cell in cells if cell is not None]),
        language=language)

# Claude Opus 5.5, effort 40.
'''Writing the cells of an executed notebook, and their outputs, as HTML.

A code cell's source is highlighted by pygments in a `details` element that is closed,
so the prose reads on without the code, and its outputs stand beneath it. A figure is
written as a placeholder holding the JSON elements of its output, which
`notebook_page_figures.js` builds into a frame running tsncd's page. A quantity table
is written with both renderings of every quantity, and the page shows one of them, as
the switch of units in the header of the page chooses. Markdown arrives already
rendered, keyed by the identity of its source.
'''
from __future__ import annotations

import html
from collections.abc import Mapping

import pygments
import pygments.formatters
import pygments.lexers
import pygments.util

import notebooks.display.website_figures as website_figures
import websocket_transfer.standalone_page as standalone_page
import websocket_transfer.websockets_transfer as wst
import websites.processing.read_notebook_cells as read_notebook_cells
import websites.processing.render_markdown as render_markdown

type RenderedMarkdown = Mapping[int, str]

FIGURE_ELEMENT_ATTRIBUTE = 'data-tsncd-element'
CODE_CLASS = 'highlight'
REFERENCE_MARKER = (
    '<span class="reference-marker" title="The reference row, which the other rows '
    'are compared with">reference</span>')


def highlighted_code(source: str, language: str) -> str:
    try:
        lexer = pygments.lexers.get_lexer_by_name(language)
    except pygments.util.ClassNotFound:
        lexer = pygments.lexers.TextLexer()
    return pygments.highlight(
        source, lexer, pygments.formatters.HtmlFormatter(cssclass=CODE_CLASS))


def text_of_inert_element(text: str) -> str:
    '''`text` for the inside of an element whose content the parser does not read as
    markup, such as `pre`, with `<` and `&` escaped.'''
    return html.escape(text, quote=False)


def image_html(output: read_notebook_cells.ImageOutput) -> str:
    if output.mime_type == 'image/svg+xml':
        encoded = render_markdown.data_uri(
            output.mime_type, output.data.encode('utf-8'))
    else:
        encoded = f'data:{output.mime_type};base64,{"".join(output.data.split())}'
    return f'<img class="output-image" src="{encoded}" alt="">'


def figure_elements_html(record: website_figures.FigureRecord) -> str:
    return ''.join(
        f'<script type="application/json" '
        f'{FIGURE_ELEMENT_ATTRIBUTE}="{html.escape(name)}">'
        f'{standalone_page.text_of_json_element(contents)}</script>\n'  # type: ignore
        for name, contents in record['elements'].items())


def figure_html(
    output: read_notebook_cells.FigureOutput, rendered: RenderedMarkdown,
) -> str:
    number = output.number
    form = output.record.get('form') or wst.DiagramForm.ALL_BROADCASTED.value
    caption = ('' if output.caption is None else
               f'<figcaption><span class="figure-number">Figure {number}.</span> '
               f'{rendered[id(output.caption)]}</figcaption>\n')
    return (
        f'<figure class="notebook-figure" id="figure-{number}" '
        f'data-form="{html.escape(form)}">\n'
        '<div class="figure-stage">\n'
        '<div class="figure-toolbar">'
        f'<span class="figure-label">Figure {number}</span>'
        '<button type="button" class="figure-full-screen" aria-pressed="false">'
        'Full screen</button></div>\n'
        '<div class="figure-holder">'
        f'<p class="figure-waiting">Figure {number} is drawn when it scrolls into view.'
        '</p></div>\n'
        '</div>\n'
        f'{caption}'
        f'{figure_elements_html(output.record)}'
        '</figure>\n')


def quantity_columns(table: read_notebook_cells.QuantityTableOutput) -> set[int]:
    '''The columns whose every cell is a quantity, which are aligned right.'''
    return {column for column in range(len(table.columns))
            if table.rows and all(
                isinstance(row.cells[column], read_notebook_cells.QuantityCell)
                for row in table.rows)}


def table_cell_html(
    cell: read_notebook_cells.TableCell, rendered: RenderedMarkdown,
) -> str:
    if isinstance(cell, read_notebook_cells.QuantityCell):
        return ('<td class="quantity">'
                f'<span class="quantity-decimal">{html.escape(cell.decimal)}</span>'
                f'<span class="quantity-binary">{html.escape(cell.binary)}</span></td>')
    return f'<td>{rendered[id(cell.source)]}</td>'


def quantity_row_html(
    row: read_notebook_cells.QuantityRow, rendered: RenderedMarkdown,
) -> str:
    cells = [table_cell_html(cell, rendered) for cell in row.cells]
    if row.is_reference and cells:
        cells[0] = cells[0].replace('</td>', f' {REFERENCE_MARKER}</td>', 1)
    return (f'<tr{" class=\"reference-row\"" if row.is_reference else ""}>'
            f'{"".join(cells)}</tr>\n')


def quantity_table_html(
    table: read_notebook_cells.QuantityTableOutput, rendered: RenderedMarkdown,
) -> str:
    right_aligned = quantity_columns(table)
    header = ''.join(
        f'<th scope="col"{" class=\"quantity\"" if column in right_aligned else ""}>'
        f'{rendered[id(label)]}</th>'
        for column, label in enumerate(table.columns))
    rows = ''.join(quantity_row_html(row, rendered) for row in table.rows)
    caption = ('' if table.caption is None else
               f'<p class="quantity-table-caption">{rendered[id(table.caption)]}</p>\n')
    return (
        '<figure class="quantity-table">\n'
        f'<figcaption class="quantity-table-title">{rendered[id(table.title)]}'
        '</figcaption>\n'
        '<div class="table-scroll"><table class="quantities">\n'
        f'<thead><tr>{header}</tr></thead>\n<tbody>\n{rows}</tbody>\n</table></div>\n'
        f'{caption}</figure>\n')


def output_html(
    output: read_notebook_cells.CellOutput, rendered: RenderedMarkdown,
) -> str:
    match output:
        case read_notebook_cells.StreamOutput(name=name, text=text):
            return (f'<pre class="output-text output-{html.escape(name)}">'
                    f'{text_of_inert_element(text.rstrip())}</pre>\n')
        case read_notebook_cells.PlainTextOutput(text=text):
            return (f'<pre class="output-text">'
                    f'{text_of_inert_element(text.rstrip())}</pre>\n')
        case read_notebook_cells.HtmlOutput(html=markup):
            return f'<div class="output-html">{markup}</div>\n'
        case read_notebook_cells.ImageOutput():
            return f'<div class="output-picture">{image_html(output)}</div>\n'
        case read_notebook_cells.MarkdownOutput(source=source):
            return f'<div class="prose output-markdown">{rendered[id(source)]}</div>\n'
        case read_notebook_cells.FigureOutput():
            return figure_html(output, rendered)
        case read_notebook_cells.QuantityTableOutput():
            return quantity_table_html(output, rendered)
        case read_notebook_cells.ErrorOutput(
                traceback=traceback, name=name, value=value):
            return (f'<pre class="output-error">'
                    f'{text_of_inert_element(traceback or f"{name}: {value}")}</pre>\n')
    raise TypeError(f'{type(output).__name__} is not an output of a notebook cell')


def code_cell_html(
    cell: read_notebook_cells.CodeCell, language: str, rendered: RenderedMarkdown,
) -> str:
    line_count = len(cell.source.rstrip('\n').splitlines())
    outputs = ''.join(output_html(output, rendered) for output in cell.outputs)
    return (
        '<section class="cell code-cell">\n'
        '<details class="code-source"><summary><span class="code-source-label">Code'
        f'</span> <span class="code-source-size">{line_count} '
        f'line{"" if line_count == 1 else "s"}</span></summary>\n'
        f'{highlighted_code(cell.source, language)}</details>\n'
        + (f'<div class="cell-outputs">\n{outputs}</div>\n' if outputs else '')
        + '</section>\n')


def cell_html(
    cell: read_notebook_cells.NotebookCell, language: str, rendered: RenderedMarkdown,
) -> str:
    if isinstance(cell, read_notebook_cells.MarkdownCell):
        return ('<section class="cell markdown-cell prose">\n'
                f'{rendered[id(cell.source)]}</section>\n')
    return code_cell_html(cell, language, rendered)

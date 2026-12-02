# Claude Opus 5.5, effort 40.
'''Writing the page that holds the rendered cells of a notebook.

The page has a header holding its title, the switch of units where the page holds a
quantity table, the button that switches between the light and the dark theme, and,
on a narrow window, the button that opens the contents list. The contents list names
the parts of the page, which are the headings of the shallowest level under the title,
with the sections of each part, the headings one level deeper, indented under it. A
script at the top of the head sets the theme and the units the page opens in from the
choices the reader made before, held in `localStorage`, and otherwise from the theme
the system asks for and the decimal units, before the page paints.
`notebook_page_controls.js` answers the header, the contents list and the buttons that
copy the address of a section, and `notebook_page_figures.js` builds the figures.
tsncd's page shell and its bundle are written into the page once, the shell as a JSON
string and the bundle as the text of an inert `script` element, so a page of many
figures holds the bundle of about a megabyte once. The page loads nothing over a
network. `obsidian/05-backends/Exporting Notebooks as Websites.md` states the page.
'''
from __future__ import annotations

import datetime
import html
import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

import pygments.formatters

import websocket_transfer.headless as headless
import websocket_transfer.standalone_page as standalone_page
import websites.processing.read_notebook_cells as read_notebook_cells
import websites.processing.render_cells as render_cells
import websites.processing.render_markdown as render_markdown

PAGE_STYLESHEET = pathlib.Path(__file__).parent / 'notebook_page.css'
HEAD_SCRIPT = pathlib.Path(__file__).parent / 'notebook_page_head.js'
CONTROLS_SCRIPT = pathlib.Path(__file__).parent / 'notebook_page_controls.js'
FIGURES_SCRIPT = pathlib.Path(__file__).parent / 'notebook_page_figures.js'
SHELL_ELEMENT_ID = 'pyncd-tsncd-shell'
BUNDLE_ELEMENT_ID = 'pyncd-tsncd-bundle'
LIGHT_CODE_STYLE = 'xcode'
DARK_CODE_STYLE = 'github-dark'
SYSTEM_DARK_THEME_SELECTOR = ':root:not([data-theme="light"])'


class FiguresWithoutTsncd(ValueError):
    '''The page holds a figure and was given no tsncd page to draw it with.'''


@dataclass(frozen=True)
class TsncdPage:
    '''tsncd's built page without the element that loads its bundle, and the text of
    the bundle, escaped as `standalone_page.text_of_script_element` escapes it.'''
    shell: str
    bundle: str


@dataclass(frozen=True)
class ContentsPart:
    '''A part of the page, with the sections under it.'''
    heading: render_markdown.Heading
    sections: tuple[render_markdown.Heading, ...]


@dataclass(frozen=True)
class PageShell:
    '''Everything the page is written from beside its rendered cells.'''
    notebook_name: str
    markdown: render_markdown.PageMarkdown
    typeset: render_markdown.TypesetTable
    katex_stylesheet: str | None
    tsncd: TsncdPage | None
    holds_quantity_tables: bool
    exported_on: datetime.date


def tsncd_page(dist: str | pathlib.Path | None = None) -> TsncdPage:
    found = headless.find_dist(dist)
    shell, bundle = standalone_page.inline_bundle(
        (found / 'index.html').read_text('utf-8'), found)
    return TsncdPage(shell=shell, bundle=standalone_page.text_of_script_element(bundle))


def code_stylesheet() -> str:
    '''The rules of pygments for the light theme, and for the dark theme under the
    theme the page is switched to and under the theme the system asks for, each
    scoped to the class of a highlighted block.'''
    def scoped_rules(style: str, prefix: str) -> str:
        rules = pygments.formatters.HtmlFormatter(style=style).get_style_defs(
            f'{prefix}.{render_cells.CODE_CLASS}')
        return '\n'.join(line for line in rules.splitlines()
                         if line.startswith(f'{prefix}.{render_cells.CODE_CLASS}'))

    return (f'{scoped_rules(LIGHT_CODE_STYLE, "")}\n'
            f'{scoped_rules(DARK_CODE_STYLE, ":root[data-theme=\"dark\"] ")}\n'
            '@media (prefers-color-scheme: dark) {\n'
            f'{scoped_rules(DARK_CODE_STYLE, SYSTEM_DARK_THEME_SELECTOR + " ")}\n}}\n')


def title_heading(
    headings: Sequence[render_markdown.Heading],
) -> render_markdown.Heading | None:
    '''The first heading of level one, or the first heading where there is none.'''
    return next((heading for heading in headings if heading.level == 1),
                headings[0] if headings else None)


def contents_parts(
    headings: Sequence[render_markdown.Heading],
) -> tuple[ContentsPart, ...]:
    '''The parts of the page, which are the headings of the shallowest level under the
    title, each with the headings one level deeper that follow it. A section standing
    before the first part is a part of its own, and deeper headings are left out.'''
    title = title_heading(headings)
    listed = [heading for heading in headings if heading is not title]
    if not listed:
        return ()
    part_level = min(heading.level for heading in listed)
    parts: list[ContentsPart] = []
    for heading in listed:
        if heading.level == part_level or not parts:
            parts.append(ContentsPart(heading=heading, sections=()))
        elif heading.level == part_level + 1:
            last = parts[-1]
            parts[-1] = ContentsPart(
                heading=last.heading, sections=(*last.sections, heading))
    return tuple(parts)


def contents_link(heading: render_markdown.Heading, shell: PageShell) -> str:
    text = shell.markdown.render_heading(heading, shell.typeset).strip()
    return f'<a href="#{html.escape(heading.identifier)}">{text}</a>'


def contents_html(shell: PageShell) -> str:
    parts = contents_parts(shell.markdown.headings)
    if not parts:
        return ''
    entries = ''.join(
        '<li class="contents-part">'
        f'{contents_link(part.heading, shell)}'
        + ('' if not part.sections else
           '<ol class="contents-sections">'
           + ''.join('<li class="contents-section">'
                     f'{contents_link(section, shell)}</li>'
                     for section in part.sections)
           + '</ol>')
        + '</li>'
        for part in parts)
    return ('<nav class="contents" id="contents" aria-label="Contents">'
            '<p class="contents-title">Contents</p>'
            f'<ol class="contents-parts">{entries}</ol></nav>\n')


def header_html(title_text: str, shell: PageShell, holds_contents: bool) -> str:
    contents_button = (
        '<button type="button" class="contents-button" aria-controls="contents" '
        'aria-expanded="false">Contents</button>' if holds_contents else '')
    units_switch = (
        '<div class="units-switch" role="group" aria-label="Units of the quantities">'
        '<button type="button" data-units="decimal" aria-pressed="true" '
        'title="Powers of ten, as 6.51 × 10⁶ B">10ⁿ</button>'
        '<button type="button" data-units="binary" aria-pressed="false" '
        'title="Powers of 1024: Ki, Mi, Gi, Ti, Pi">1024ⁿ</button></div>'
        if shell.holds_quantity_tables else '')
    return (
        '<header class="page-header">'
        f'{contents_button}'
        f'<a class="page-title" href="#top">{html.escape(title_text)}</a>'
        f'<div class="page-controls">{units_switch}'
        '<button type="button" class="theme-button" aria-label="Switch the theme">'
        '<span class="theme-button-glyph" aria-hidden="true"></span>'
        '<span class="theme-button-label">Dark</span></button></div>'
        '</header>\n')


def tsncd_elements_html(tsncd: TsncdPage) -> str:
    shell = json.dumps(tsncd.shell).replace(
        '<', standalone_page.JSON_ESCAPE_OF_LESS_THAN)
    return (f'<script type="application/json" id="{SHELL_ELEMENT_ID}">'
            f'{shell}</script>\n'
            f'<script type="text/plain" id="{BUNDLE_ELEMENT_ID}">'
            f'{tsncd.bundle}</script>\n')


def inline_script(path: pathlib.Path) -> str:
    script = standalone_page.text_of_script_element(path.read_text('utf-8'))
    return f'<script>\n{script}\n</script>\n'


def notebook_page(
    contents: read_notebook_cells.NotebookContents, rendered_cells: Sequence[str],
    shell: PageShell,
) -> str:
    figure_count = len(contents.figures())
    if figure_count and shell.tsncd is None:
        raise FiguresWithoutTsncd(f'{figure_count} figures and no tsncd page')
    title = title_heading(shell.markdown.headings)
    title_text = (title.text if title is not None
                  else pathlib.Path(shell.notebook_name).stem)
    stylesheets = ''.join(
        f'<style>\n{stylesheet}\n</style>\n'
        for stylesheet in (shell.katex_stylesheet, code_stylesheet(),
                           PAGE_STYLESHEET.read_text('utf-8'))
        if stylesheet)
    contents_list = contents_html(shell)
    page_class = 'page page-with-contents' if contents_list else 'page'
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f'<title>{html.escape(title_text)}</title>\n'
        f'{inline_script(HEAD_SCRIPT)}{stylesheets}</head>\n<body id="top">\n'
        f'{header_html(title_text, shell, bool(contents_list))}'
        f'<div class="{page_class}">\n'
        f'{contents_list}'
        f'<main class="notebook" id="notebook">\n{"".join(rendered_cells)}</main>\n'
        '</div>\n'
        '<footer class="page-footer">Exported from '
        f'<code>{html.escape(shell.notebook_name)}</code> by '
        '<code>websites/export_notebook_page.py</code> on '
        f'{shell.exported_on.isoformat()}.</footer>\n'
        + ('' if shell.tsncd is None else tsncd_elements_html(shell.tsncd))
        + inline_script(CONTROLS_SCRIPT) + inline_script(FIGURES_SCRIPT)
        + '</body>\n</html>\n')

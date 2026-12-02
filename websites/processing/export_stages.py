# Claude Opus 5.5, effort 40.
'''The procedure that exports a notebook as a page, as one ordered list of stages.

Each stage is a function from a `PageState` to a new one, and `EXPORT_STAGES` lists
them in the order they run:

    read_notebook             the notebook file, read by nbformat
    execute_in_website_mode   every code cell executed with `PYNCD_DIAGRAMS=website`,
                              or the outputs saved in the notebook kept as they are
    collect_outputs           the cells and their outputs: text, images, markdown,
                              figures and quantity tables
    parse_markdown            every markdown source of the page parsed, its headings
                              identified and its images embedded
    number_page_equations     the tagged display equations numbered, and the links
                              naming them rewritten
    typeset_page_equations    every equation of the page typeset by one run of KaTeX
    render_page_markdown      every markdown source rendered as HTML
    render_outputs            every cell rendered as HTML, with its figures and its
                              quantity tables
    assemble_page             the page, with its header, its contents list, its
                              stylesheets, tsncd's page and its scripts
    write_page                the page written to its file

`export_page` runs them on one notebook. Nothing in a stage reads a name, a heading or
an output of a particular notebook, so the procedure is the same for every notebook.
`obsidian/05-backends/Exporting Notebooks as Websites.md` states the page.
'''
from __future__ import annotations

import dataclasses
import datetime
import functools
import pathlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

import nbformat

import websites.processing.execute_for_website as execute_for_website
import websites.processing.number_equations as number_equations
import websites.processing.read_notebook_cells as read_notebook_cells
import websites.processing.render_cells as render_cells
import websites.processing.render_markdown as render_markdown
import websites.processing.typeset_equations as typeset_equations
import websites.processing.write_notebook_page as write_notebook_page

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]


class OutputSource(Enum):
    '''Whether the outputs of a page come from executing the notebook under the
    website mode or from the outputs saved in the notebook file.'''
    EXECUTED = 'executed'
    SAVED = 'saved'


class StageOutOfOrder(RuntimeError):
    '''A stage ran before the stage that produces what it reads.'''


@dataclass(frozen=True)
class ExportOptions:
    output_path: pathlib.Path
    output_source: OutputSource = OutputSource.EXECUTED
    kernel: str | None = None
    timeout: int = execute_for_website.DEFAULT_CELL_TIMEOUT_SECONDS
    executed_copy: pathlib.Path | None = None
    dist: str | pathlib.Path | None = None
    katex_package: str | pathlib.Path | None = None
    report: Callable[[str], None] = print


@dataclass(frozen=True)
class PageState:
    '''What the stages have produced for one notebook so far. A field a stage has not
    produced yet is `None`.'''
    notebook_path: pathlib.Path
    options: ExportOptions
    notebook: nbformat.NotebookNode | None = None
    contents: read_notebook_cells.NotebookContents | None = None
    markdown: render_markdown.PageMarkdown | None = None
    numbered_equations: tuple[number_equations.NumberedEquation, ...] | None = None
    katex: typeset_equations.KatexInstallation | None = None
    typeset: render_markdown.TypesetTable | None = None
    rendered_markdown: Mapping[int, str] | None = None
    rendered_cells: tuple[str, ...] | None = None
    text: str | None = None
    written_bytes: int | None = None

    def produced[T](self, value: T | None, field_name: str) -> T:
        if value is None:
            raise StageOutOfOrder(
                f'a stage read {field_name} of {self.notebook_path} before it was '
                'produced')
        return value


type Stage = Callable[[PageState], PageState]


def name_of_notebook(notebook_path: pathlib.Path) -> str:
    '''The path of the notebook relative to the repository, or its file name where it
    lies outside the repository.'''
    resolved = notebook_path.resolve()
    if resolved.is_relative_to(REPOSITORY_ROOT):
        return resolved.relative_to(REPOSITORY_ROOT).as_posix()
    return resolved.name


def read_notebook(state: PageState) -> PageState:
    return dataclasses.replace(
        state, notebook=nbformat.read(state.notebook_path, as_version=4))


def execute_in_website_mode(state: PageState) -> PageState:
    if state.options.output_source is OutputSource.SAVED:
        return state
    options = state.options
    notebook = execute_for_website.executed_notebook(
        state.produced(state.notebook, 'the notebook'),
        state.notebook_path,
        options.kernel or execute_for_website.kernel_running_this_interpreter(),
        options.timeout, options.report)
    if options.executed_copy is not None:
        nbformat.write(notebook, options.executed_copy)
    return dataclasses.replace(state, notebook=notebook)


def collect_outputs(state: PageState) -> PageState:
    return dataclasses.replace(state, contents=read_notebook_cells.notebook_contents(
        state.produced(state.notebook, 'the notebook')))


def parse_markdown(state: PageState) -> PageState:
    contents = state.produced(state.contents, 'the cells')
    return dataclasses.replace(state, markdown=render_markdown.parse_page_markdown(
        contents.sources(), state.notebook_path.resolve().parent))


def number_page_equations(state: PageState) -> PageState:
    markdown, numbered = number_equations.with_equations_numbered(
        state.produced(state.markdown, 'the markdown'))
    return dataclasses.replace(state, markdown=markdown, numbered_equations=numbered)


def typeset_page_equations(state: PageState) -> PageState:
    equations = tuple(dict.fromkeys(
        state.produced(state.markdown, 'the markdown').equations()))
    if not equations:
        return dataclasses.replace(state, typeset={})
    katex = typeset_equations.find_katex(
        state.options.katex_package,
        None if state.options.dist is None else pathlib.Path(state.options.dist))
    return dataclasses.replace(
        state, katex=katex,
        typeset=typeset_equations.typeset_equations(equations, katex))


def render_page_markdown(state: PageState) -> PageState:
    markdown = state.produced(state.markdown, 'the markdown')
    typeset = state.produced(state.typeset, 'the typeset equations')
    sources = state.produced(state.contents, 'the cells').sources()
    if len(sources) != len(markdown.documents):
        raise StageOutOfOrder(
            f'{len(sources)} markdown sources and {len(markdown.documents)} parsed '
            f'documents for {state.notebook_path}')
    return dataclasses.replace(state, rendered_markdown={
        id(source): markdown.render(document, typeset)
        for document, source in enumerate(sources)})


def render_outputs(state: PageState) -> PageState:
    contents = state.produced(state.contents, 'the cells')
    rendered = state.produced(state.rendered_markdown, 'the rendered markdown')
    return dataclasses.replace(state, rendered_cells=tuple(
        render_cells.cell_html(cell, contents.language, rendered)
        for cell in contents.cells))


def assemble_page(state: PageState) -> PageState:
    contents = state.produced(state.contents, 'the cells')
    shell = write_notebook_page.PageShell(
        notebook_name=name_of_notebook(state.notebook_path),
        markdown=state.produced(state.markdown, 'the markdown'),
        typeset=state.produced(state.typeset, 'the typeset equations'),
        katex_stylesheet=(None if state.katex is None
                          else typeset_equations.katex_stylesheet(state.katex)),
        tsncd=(write_notebook_page.tsncd_page(state.options.dist)
               if contents.figures() else None),
        holds_quantity_tables=bool(contents.quantity_tables()),
        exported_on=datetime.date.today())
    return dataclasses.replace(state, text=write_notebook_page.notebook_page(
        contents, state.produced(state.rendered_cells, 'the rendered cells'), shell))


def write_page(state: PageState) -> PageState:
    path = state.options.output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state.produced(state.text, 'the page'), encoding='utf-8')
    return dataclasses.replace(state, written_bytes=path.stat().st_size)


EXPORT_STAGES: tuple[Stage, ...] = (
    read_notebook,
    execute_in_website_mode,
    collect_outputs,
    parse_markdown,
    number_page_equations,
    typeset_page_equations,
    render_page_markdown,
    render_outputs,
    assemble_page,
    write_page,
)


def export_page(notebook_path: pathlib.Path, options: ExportOptions) -> PageState:
    '''The state after every stage of `EXPORT_STAGES` has run on the notebook at
    `notebook_path`.'''
    return functools.reduce(
        lambda state, stage: stage(state), EXPORT_STAGES,
        PageState(notebook_path=notebook_path, options=options))


def refused_equations(state: PageState) -> tuple[typeset_equations.Equation, ...]:
    return tuple(equation for equation, result in (state.typeset or {}).items()
                 if result.html is None)

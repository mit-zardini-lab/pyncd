# Claude Opus 5.5, effort 40.
'''Exporting notebooks as HTML pages whose figures are live tsncd figures.

    python websites/export_notebook_page.py notebooks/para/Parameters.ipynb
    python websites/export_notebook_page.py notebooks/x/Y.ipynb --output pages/Y.html
    python websites/export_notebook_page.py notebooks/a/A.ipynb notebooks/b/B.ipynb \\
        --output-directory pages

Each notebook is exported by the stages of `websites/processing/export_stages.py`, in
the order `export_stages.EXPORT_STAGES` lists them, so every notebook goes through the
same procedure. The notebook is executed from the repository root with
`PYNCD_DIAGRAMS=website`, so that every figure it draws through
`notebook_diagrams.show_diagram` or `show_page_variants` is carried in the output of
its cell, and the notebook file is not written. A page is written to `--output`, which
names the page of a single notebook, or to `<notebook name>.html` in
`--output-directory`, which is `websites/pages/` unless another is named. A page opens
from the disk with no server and no network and can be shared as one file.

`--save-executed PATH` also writes the executed notebook of a single notebook, figure
outputs included, to `PATH`. `--use-saved-outputs` exports each notebook from the
outputs saved in it, without executing it. A figure a notebook draws through
`websocket_transfer` directly, rather than through `show_diagram`, is not carried, and
a notebook saved with INLINE outputs shows them as images.
`obsidian/05-backends/Exporting Notebooks as Websites.md` states the page.
'''
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import websites.processing.execute_for_website as execute_for_website  # noqa: E402
import websites.processing.export_stages as export_stages  # noqa: E402

PAGE_DIRECTORY = pathlib.Path(__file__).resolve().parent / 'pages'


class AmbiguousOutput(ValueError):
    '''An option that names one page or one executed notebook was given with several
    notebooks.'''


def report_on_stderr(line: str) -> None:
    print(line, file=sys.stderr)


def report_of(state: export_stages.PageState) -> str:
    contents = state.produced(state.contents, 'the cells')
    numbered = state.numbered_equations or ()
    lines = [
        f'Wrote {state.options.output_path} '
        f'({(state.written_bytes or 0) / 2**20:.2f} MiB, '
        f'{len(contents.figures())} figures, {len(state.typeset or {})} distinct '
        'equations, '
        f'{len(numbered)} numbered, {len(contents.quantity_tables())} quantity '
        'tables).']
    lines.extend(f'KaTeX refused the equation {equation.latex!r}.'
                 for equation in export_stages.refused_equations(state))
    return '\n'.join(lines)


def output_paths(
    notebooks: list[pathlib.Path], output: pathlib.Path | None,
    output_directory: pathlib.Path,
) -> list[pathlib.Path]:
    if output is not None and len(notebooks) > 1:
        raise AmbiguousOutput(
            f'--output names one page, and {len(notebooks)} notebooks were given')
    if output is not None:
        return [output]
    return [output_directory / f'{notebook.stem}.html' for notebook in notebooks]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Export notebooks as HTML pages holding live tsncd figures.')
    parser.add_argument('notebooks', type=pathlib.Path, nargs='+')
    parser.add_argument('--output', type=pathlib.Path,
                        help='the page to write, for a single notebook')
    parser.add_argument('--output-directory', type=pathlib.Path, default=PAGE_DIRECTORY,
                        help='the folder the pages are written to, websites/pages/ '
                             'by default')
    parser.add_argument(
        '--use-saved-outputs', action='store_true',
        help='export from the outputs saved in each notebook, without executing it')
    parser.add_argument(
        '--save-executed', type=pathlib.Path,
        help='also write the executed notebook, for a single notebook')
    parser.add_argument(
        '--kernel', default=None, help='the kernelspec to execute the notebooks under')
    parser.add_argument(
        '--timeout', type=int, default=execute_for_website.DEFAULT_CELL_TIMEOUT_SECONDS,
        help='seconds allowed per cell')
    parser.add_argument('--dist', help="tsncd's built dist/ directory")
    parser.add_argument('--katex', help='the KaTeX package directory, holding dist/')
    arguments = parser.parse_args(argv)
    if arguments.save_executed is not None and len(arguments.notebooks) > 1:
        raise AmbiguousOutput(
            f'--save-executed names one notebook, and {len(arguments.notebooks)} '
            'notebooks were given')
    source = (export_stages.OutputSource.SAVED if arguments.use_saved_outputs
              else export_stages.OutputSource.EXECUTED)
    paths = output_paths(
        arguments.notebooks, arguments.output, arguments.output_directory)
    for notebook, output_path in zip(arguments.notebooks, paths, strict=True):
        state = export_stages.export_page(notebook, export_stages.ExportOptions(
            output_path=output_path, output_source=source, kernel=arguments.kernel,
            timeout=arguments.timeout, executed_copy=arguments.save_executed,
            dist=arguments.dist, katex_package=arguments.katex,
            report=report_on_stderr))
        print(report_of(state))
    return 0


if __name__ == '__main__':
    sys.exit(main())

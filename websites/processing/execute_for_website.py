# Claude Opus 5.5, effort 40.
'''Executing a notebook with every figure carried in the output of its cell.

The kernel starts at the repository root with `PYNCD_DIAGRAMS=website` in its
environment, so every `show_diagram` and `show_page_variants` call of the notebook
displays the record `notebooks/display/website_figures.py` describes, whatever mode the
notebook declares. The notebook file is not written. `notebooks/execute_notebook.py`
starts its kernel the same way, with a listing in place of every diagram.
'''
from __future__ import annotations

import copy
import os
import pathlib
import sys
import time
import warnings
from collections.abc import Callable

import nbclient
import nbclient.exceptions
import nbformat

import notebooks.display.notebook_diagrams as notebook_diagrams
import notebooks.execute_notebook as execute_notebook

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CELL_TIMEOUT_SECONDS = 900
LINES_OF_A_FAILURE_REPORTED = 12
WARNING_OF_PYZMQ_ON_A_PROACTOR_LOOP = (
    'Proactor event loop does not implement add_reader')


class NotebookCellFailed(RuntimeError):
    '''A cell of the notebook raised while it was executed.'''


def kernel_running_this_interpreter() -> str:
    return execute_notebook.kernelspec_for(sys.executable)


def kernel_environment() -> dict[str, str]:
    '''The environment of the process this runs in, with the repository on the import
    path, UTF-8 output, and the diagram mode set to `DiagramMode.WEBSITE`.'''
    return dict(os.environ, PYTHONUTF8='1', PYTHONPATH=str(REPOSITORY_ROOT), **{
        notebook_diagrams.MODE_OVERRIDE_VARIABLE:
            notebook_diagrams.DiagramMode.WEBSITE.value})


def executed_notebook(
    notebook: nbformat.NotebookNode,
    notebook_path: pathlib.Path,
    kernel: str,
    timeout: int = DEFAULT_CELL_TIMEOUT_SECONDS,
    report: Callable[[str], None] = print,
) -> nbformat.NotebookNode:
    '''A copy of `notebook`, read from `notebook_path`, with every code cell executed
    in order, each cell's time passed to `report`. A failing cell raises
    `NotebookCellFailed` with the end of its traceback. pyzmq warns, on Windows, that
    the event loop nbclient runs has no `add_reader` and that it starts a thread to
    supply one, and the warning is not shown.'''
    executed = copy.deepcopy(notebook)
    client = nbclient.NotebookClient(
        executed, kernel_name=kernel, timeout=timeout,
        resources={'metadata': {'path': str(REPOSITORY_ROOT)}})
    started = time.perf_counter()
    client.reset_execution_trackers()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', message=WARNING_OF_PYZMQ_ON_A_PROACTOR_LOOP,
            category=RuntimeWarning)
        execute_cells(client, executed, notebook_path, report)
    report(f'{notebook_path.name} executed in {time.perf_counter() - started:.0f} s')
    return executed


def execute_cells(
    client: nbclient.NotebookClient, notebook: nbformat.NotebookNode,
    notebook_path: pathlib.Path, report: Callable[[str], None],
) -> None:
    with client.setup_kernel(env=kernel_environment()):
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != 'code':
                continue
            cell_started = time.perf_counter()
            try:
                client.execute_cell(cell, index)
            except nbclient.exceptions.CellExecutionError as error:
                tail = str(error).strip().splitlines()[-LINES_OF_A_FAILURE_REPORTED:]
                raise NotebookCellFailed(
                    f'cell {index} of {notebook_path} raised:\n' + '\n'.join(tail)
                ) from error
            seconds = time.perf_counter() - cell_started
            report(f'cell {index} executed in {seconds:.1f} s')

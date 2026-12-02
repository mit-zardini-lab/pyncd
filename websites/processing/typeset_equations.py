# Claude Opus 5.5, effort 40.
'''Typesetting the equations of a page with KaTeX once, when the page is exported.

Every equation of a page is typeset by one run of node, which loads KaTeX from the
`node_modules/katex` of the tsncd checkout beside this repository and reads the
equations on its standard input, through `typeset_with_katex.cjs` beside this module.
The page then holds the typeset HTML and needs KaTeX's stylesheet alone, which
`katex_stylesheet` returns with every font written into it as a woff2 data URI, so the
page loads nothing to show an equation.
'''
from __future__ import annotations

import base64
import json
import os
import pathlib
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import websocket_transfer.headless as headless

TYPESETTING_SCRIPT = pathlib.Path(__file__).parent / 'typeset_with_katex.cjs'
REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
KATEX_STYLESHEET = pathlib.Path('dist') / 'katex.min.css'
KATEX_FONTS = pathlib.Path('dist') / 'fonts'
FONT_SOURCE_OF_A_FONT_FACE = re.compile(
    r'src:url\(fonts/(?P<font>[\w-]+)\.woff2\)[^;}]*')
FONT_LOADED_FROM_A_FILE = re.compile(r'url\(fonts/')


class EquationLayout(Enum):
    '''Whether an equation stands in a line of text or on a line of its own.'''
    INLINE = 'inline'
    DISPLAY = 'display'


@dataclass(frozen=True)
class Equation:
    latex: str
    layout: EquationLayout


@dataclass(frozen=True)
class TypesetEquation:
    '''The HTML KaTeX wrote for an equation, or the reason it refused the equation.'''
    html: str | None
    error: str | None


@dataclass(frozen=True)
class KatexInstallation:
    '''The node executable and the KaTeX package directory, which holds `dist/`.'''
    node: pathlib.Path
    package: pathlib.Path


class KatexNotFound(FileNotFoundError):
    '''No KaTeX package was found in any of the directories looked in.'''


class NodeNotFound(FileNotFoundError):
    '''No node executable was found on the search path.'''


class TypesettingFailed(RuntimeError):
    '''The run of node that typesets the equations exited with an error.'''


class FontNotEmbedded(ValueError):
    '''KaTeX's stylesheet loads a font in a form `katex_stylesheet` does not embed.'''


def katex_package_candidates(dist: pathlib.Path | None) -> list[pathlib.Path]:
    '''The directories KaTeX is looked for in: the `node_modules` of the tsncd checkout
    holding the build `headless.find_dist(dist)` finds, where it finds one, then those
    of the checkouts beside this repository that `headless.find_dist` looks in.'''
    siblings = REPOSITORY_ROOT.parent
    checkouts = [siblings / pathlib.PurePosixPath(name).parent
                 for name in headless.SIBLING_DIST_CANDIDATES]
    try:
        checkouts.insert(0, headless.find_dist(dist).resolve().parent)
    except FileNotFoundError:
        pass
    return [checkout / 'node_modules' / 'katex'
            for checkout in dict.fromkeys(checkouts)]


def find_katex(
    package: str | pathlib.Path | None = None, dist: pathlib.Path | None = None,
) -> KatexInstallation:
    '''The node executable on the search path and the KaTeX package at `package`, or,
    where `package` is `None`, in the first of `katex_package_candidates(dist)` that
    holds KaTeX's stylesheet.'''
    candidates = ([pathlib.Path(package)] if package is not None
                  else katex_package_candidates(dist))
    found = next((candidate for candidate in candidates
                  if (candidate / KATEX_STYLESHEET).is_file()), None)
    if found is None:
        raise KatexNotFound(
            'no KaTeX package holding dist/katex.min.css in '
            + ', '.join(str(candidate) for candidate in candidates))
    node = shutil.which('node')
    if node is None:
        raise NodeNotFound(
            f'no node executable on the search path {os.environ.get("PATH", "")!r}')
    return KatexInstallation(node=pathlib.Path(node), package=found)


def typeset_equations(
    equations: Sequence[Equation], katex: KatexInstallation,
) -> dict[Equation, TypesetEquation]:
    '''Every equation of `equations` typeset by one run of node, in the order of their
    first appearance, so that a macro is defined before the equations that use it.'''
    distinct = list(dict.fromkeys(equations))
    if not distinct:
        return {}
    finished = subprocess.run(
        [str(katex.node), str(TYPESETTING_SCRIPT), str(katex.package)],
        input=json.dumps([
            {'latex': equation.latex,
             'display': equation.layout is EquationLayout.DISPLAY}
            for equation in distinct]),
        capture_output=True, text=True, encoding='utf-8')
    if finished.returncode != 0:
        raise TypesettingFailed(
            f'node exited with {finished.returncode} typesetting {len(distinct)} '
            f'equations: {finished.stderr.strip()[:800]}')
    written = json.loads(finished.stdout)
    return {
        equation: TypesetEquation(html=result.get('html'), error=result.get('error'))
        for equation, result in zip(distinct, written, strict=True)}


def katex_stylesheet(katex: KatexInstallation) -> str:
    '''KaTeX's stylesheet with the source of every font face replaced by the woff2 file
    of that font written as a data URI.'''
    fonts = katex.package / KATEX_FONTS

    def embedded_source(match: re.Match[str]) -> str:
        data = base64.b64encode((fonts / f'{match["font"]}.woff2').read_bytes())
        return f'src:url(data:font/woff2;base64,{data.decode("ascii")}) format("woff2")'

    stylesheet = FONT_SOURCE_OF_A_FONT_FACE.sub(
        embedded_source, (katex.package / KATEX_STYLESHEET).read_text('utf-8'))
    left = FONT_LOADED_FROM_A_FILE.findall(stylesheet)
    if left:
        raise FontNotEmbedded(
            f'{katex.package / KATEX_STYLESHEET} loads {len(left)} fonts in a form '
            'other than a woff2 file named in a font face')
    return stylesheet

# Claude Opus 5.5, effort 40.
'''Reading the markdown of a notebook into HTML whose equations KaTeX has typeset.

Markdown is parsed by markdown-it-py as CommonMark with tables and strikethrough. The
plugins of `mdit_py_plugins` read `$...$`, `$$...$$` and the environments of amsmath as
equations. Every source of a page is parsed before any is rendered, so that the
equations of the whole page are typeset by one run of KaTeX and every heading is given
an identifier that no other heading of the page holds. The identifier of a heading is
read from its text, so it stays the same from one export to the next while the text
does. A heading, and a display equation `number_equations` has numbered, is written
with a button that copies the address of the page with its identifier. An image a cell
names by an attachment or by a path beside the notebook is written into the page as a
data URI.
'''
from __future__ import annotations

import base64
import html
import mimetypes
import pathlib
import re
import unicodedata
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.amsmath import amsmath_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin

import websites.processing.typeset_equations as typeset_equations

type Attachments = Mapping[str, Mapping[str, str]]
type TypesetTable = Mapping[
    typeset_equations.Equation, typeset_equations.TypesetEquation]

INLINE_EQUATION_TOKENS = frozenset({'math_inline'})
DISPLAY_EQUATION_TOKENS = frozenset(
    {'math_inline_double', 'math_block', 'math_block_label', 'amsmath'})
ATTACHMENT_SCHEME = 'attachment:'
URL_WITH_A_SCHEME = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*:')
CHARACTERS_LEFT_OUT_OF_AN_IDENTIFIER = re.compile(r'[^\w\- ]')
TYPESET_TABLE_KEY = 'typeset'
HEADING_IDENTIFIER_META = 'heading_identifier'
EQUATION_IDENTIFIER_META = 'equation_identifier'
LINK_GLYPH = (
    '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">'
    '<path fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" d="M6.5 9.5l3-3M7 4.5l1.2-1.2a2.6 2.6 0 0 1 3.7 3.7'
    'L10.7 8.2M9 11.5l-1.2 1.2a2.6 2.6 0 0 1-3.7-3.7L5.3 7.8"/></svg>')


class MarkdownLayout(Enum):
    '''Whether a source is a document of blocks, as a cell is, or one line of text, as
    the caption of a figure is.'''
    BLOCK = 'block'
    INLINE = 'inline'


@dataclass(frozen=True)
class MarkdownSource:
    text: str
    layout: MarkdownLayout
    attachments: Attachments = field(default_factory=dict)


@dataclass(frozen=True)
class Heading:
    '''A heading of the page, with the inline token holding its text.'''
    level: int
    identifier: str
    text: str
    inline: Token


@dataclass(frozen=True)
class PageMarkdown:
    '''Every markdown source of a page parsed, in the order the page holds them.'''
    parser: MarkdownIt
    documents: tuple[tuple[Token, ...], ...]
    headings: tuple[Heading, ...]

    def equations(self) -> tuple[typeset_equations.Equation, ...]:
        return tuple(equation for tokens in self.documents
                     for equation in equations_of(tokens))

    def render(self, document: int, typeset: TypesetTable) -> str:
        return self.parser.renderer.render(
            list(self.documents[document]), self.parser.options,
            {TYPESET_TABLE_KEY: typeset})

    def render_heading(self, heading: Heading, typeset: TypesetTable) -> str:
        return self.parser.renderer.render(
            [heading.inline], self.parser.options, {TYPESET_TABLE_KEY: typeset})


def markdown_parser() -> MarkdownIt:
    parser = (MarkdownIt('commonmark', {'html': True})
              .enable('table').enable('strikethrough'))
    dollarmath_plugin(parser, double_inline=True)
    amsmath_plugin(parser)
    for name in INLINE_EQUATION_TOKENS:
        parser.add_render_rule(name, render_inline_equation)
    for name in DISPLAY_EQUATION_TOKENS:
        parser.add_render_rule(name, render_display_equation)
    parser.add_render_rule('table_open', render_table_opening)
    parser.add_render_rule('table_close', render_table_closing)
    parser.add_render_rule('heading_close', render_heading_closing)
    return parser


def parse_page_markdown(
    sources: Sequence[MarkdownSource], notebook_directory: pathlib.Path,
) -> PageMarkdown:
    '''Every source parsed, with its images embedded and its headings identified, the
    identifiers being distinct across the whole page.'''
    parser = markdown_parser()
    used_identifiers: set[str] = set()
    documents: list[tuple[Token, ...]] = []
    for source in sources:
        tokens = (parser.parse(source.text) if source.layout is MarkdownLayout.BLOCK
                  else parser.parseInline(source.text))
        embed_images(tokens, source.attachments, notebook_directory)
        identify_headings(tokens, used_identifiers)
        documents.append(tuple(tokens))
    return PageMarkdown(parser=parser, documents=tuple(documents),
                        headings=headings_of(documents))


def every_token(tokens: Sequence[Token]) -> Iterator[Token]:
    for token in tokens:
        yield token
        if token.children:
            yield from every_token(token.children)


def equation_of(token: Token) -> typeset_equations.Equation | None:
    if token.type in INLINE_EQUATION_TOKENS:
        return typeset_equations.Equation(
            token.content.strip(), typeset_equations.EquationLayout.INLINE)
    if token.type in DISPLAY_EQUATION_TOKENS:
        return typeset_equations.Equation(
            token.content.strip(), typeset_equations.EquationLayout.DISPLAY)
    return None


def equations_of(tokens: Sequence[Token]) -> Iterator[typeset_equations.Equation]:
    for token in every_token(tokens):
        equation = equation_of(token)
        if equation is not None:
            yield equation


def anchor_button(identifier: str, label: str) -> str:
    '''The button that copies the address of the page with `identifier` as its
    fragment, which `notebook_page_controls.js` answers.'''
    return (f'<button type="button" class="anchor-link" '
            f'data-anchor="{html.escape(identifier)}" aria-label="{label}" '
            f'title="{label}">{LINK_GLYPH}</button>')


def typeset_html(token: Token, env: Mapping[str, Any]) -> str:
    '''The HTML KaTeX wrote for the equation of `token`, or its source marked as an
    equation KaTeX refused.'''
    equation = equation_of(token)
    typeset = env[TYPESET_TABLE_KEY].get(equation)
    if typeset is None or typeset.html is None:
        reason = 'not typeset' if typeset is None else typeset.error
        return (f'<code class="equation-refused" title="{html.escape(reason or "")}">'
                f'{html.escape(equation.latex)}</code>')
    return typeset.html


def render_inline_equation(
    renderer: Any, tokens: Sequence[Token], index: int, options: Any,
    env: Mapping[str, Any],
) -> str:
    return f'<span class="equation-inline">{typeset_html(tokens[index], env)}</span>'


def render_display_equation(
    renderer: Any, tokens: Sequence[Token], index: int, options: Any,
    env: Mapping[str, Any],
) -> str:
    token = tokens[index]
    identifier = (token.meta or {}).get(EQUATION_IDENTIFIER_META)
    if identifier is None:
        return f'<div class="equation-display">{typeset_html(token, env)}</div>\n'
    return (f'<div class="equation-display equation-numbered" '
            f'id="{html.escape(identifier)}">{typeset_html(token, env)}'
            f'{anchor_button(identifier, "Copy the link to this equation")}</div>\n')


def render_heading_closing(
    renderer: Any, tokens: Sequence[Token], index: int, options: Any,
    env: Mapping[str, Any],
) -> str:
    identifier = (tokens[index].meta or {}).get(HEADING_IDENTIFIER_META)
    button = ('' if identifier is None
              else anchor_button(identifier, 'Copy the link to this section'))
    return button + renderer.renderToken(tokens, index, options, env)


def render_table_opening(
    renderer: Any, tokens: Sequence[Token], index: int, options: Any,
    env: Mapping[str, Any],
) -> str:
    opening = renderer.renderToken(tokens, index, options, env)
    return f'<div class="table-scroll">{opening}'


def render_table_closing(
    renderer: Any, tokens: Sequence[Token], index: int, options: Any,
    env: Mapping[str, Any],
) -> str:
    return renderer.renderToken(tokens, index, options, env) + '</div>\n'


def data_uri(mime_type: str, data: bytes) -> str:
    return f'data:{mime_type};base64,{base64.b64encode(data).decode("ascii")}'


def embedded_source(
    source: str, attachments: Attachments, notebook_directory: pathlib.Path,
) -> str:
    '''`source` as a data URI where it names an attachment of the cell or a file beside
    the notebook, and `source` itself otherwise.'''
    if source.startswith(ATTACHMENT_SCHEME):
        bundle = attachments.get(urllib.parse.unquote(source[len(ATTACHMENT_SCHEME):]))
        if not bundle:
            return source
        mime_type, encoded = next(iter(bundle.items()))
        return f'data:{mime_type};base64,{"".join(encoded.split())}'
    if URL_WITH_A_SCHEME.match(source) or source.startswith('//'):
        return source
    path = notebook_directory / urllib.parse.unquote(source.split('#')[0])
    if not path.is_file():
        return source
    mime_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
    return data_uri(mime_type, path.read_bytes())


def embed_images(
    tokens: Sequence[Token], attachments: Attachments, notebook_directory: pathlib.Path,
) -> None:
    for token in every_token(tokens):
        if token.type == 'image':
            source = str(token.attrGet('src') or '')
            token.attrSet(
                'src', embedded_source(source, attachments, notebook_directory))


def plain_text(inline: Token) -> str:
    return ''.join(child.content for child in (inline.children or ())
                   if child.type in ('text', 'code_inline', 'math_inline')).strip()


def identifier_of(text: str, used_identifiers: set[str]) -> str:
    '''A lower-case identifier read from `text` that is not in `used_identifiers`,
    which it is added to.'''
    folded = unicodedata.normalize('NFKD', text).lower()
    words = CHARACTERS_LEFT_OUT_OF_AN_IDENTIFIER.sub('', folded).split()
    stem = '-'.join(words) or 'section'
    identifier = stem
    repeat = 2
    while identifier in used_identifiers:
        identifier = f'{stem}-{repeat}'
        repeat += 1
    used_identifiers.add(identifier)
    return identifier


def identify_headings(tokens: Sequence[Token], used_identifiers: set[str]) -> None:
    '''Give every heading of `tokens` an identifier, on its opening, and its closing
    the same identifier to write the button of its address with.'''
    for index, token in enumerate(tokens):
        if token.type != 'heading_open':
            continue
        identifier = identifier_of(plain_text(tokens[index + 1]), used_identifiers)
        token.attrSet('id', identifier)
        closing = next(position for position in range(index, len(tokens))
                       if tokens[position].type == 'heading_close')
        tokens[closing].meta = {
            **(tokens[closing].meta or {}), HEADING_IDENTIFIER_META: identifier}


def headings_of(documents: Sequence[Sequence[Token]]) -> tuple[Heading, ...]:
    '''The headings of `documents`, in the order the page holds them, each read off
    the identifier its opening carries.'''
    return tuple(
        Heading(level=int(token.tag[1:]), identifier=str(token.attrGet('id')),
                text=plain_text(tokens[index + 1]), inline=tokens[index + 1])
        for tokens in documents
        for index, token in enumerate(tokens)
        if token.type == 'heading_open')

# Claude Opus 5.5, effort 40.
'''Numbering the tagged display equations of a page and the links that name them.

A display equation of a notebook may carry `\\tag{name}`, which KaTeX in Jupyter shows
as `(name)`. The page numbers the tagged display equations in the order the page holds
them, (1), (2) and so on, writes `\\tag{n}` in place of each name, and gives each
equation the identifier `eq-name`. A markdown link whose target is `#eq-name`, written
in a notebook as `[(name)](#eq-name)`, is rewritten to read `(n)`. A link naming no
tagged equation raises `UnknownEquationReference`, and a name tagged twice raises
`RepeatedEquationTag`. An equation with no tag stays unnumbered.
'''
from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from markdown_it.token import Token

import websites.processing.render_markdown as render_markdown

EQUATION_IDENTIFIER_PREFIX = 'eq-'
EQUATION_TAG = re.compile(r'\\tag\*?\{(?P<name>[^{}]*)\}')
TAGGED_EQUATION_TOKENS = frozenset(
    {'math_block', 'math_block_label', 'math_inline_double'})


class UnknownEquationReference(ValueError):
    '''A link names an equation that no display equation of the page tags.'''


class RepeatedEquationTag(ValueError):
    '''Two display equations of the page carry the same tag.'''


@dataclass(frozen=True)
class NumberedEquation:
    name: str
    number: int

    def identifier(self) -> str:
        return f'{EQUATION_IDENTIFIER_PREFIX}{self.name}'


def tagged_equations(
    documents: Sequence[Sequence[Token]],
) -> Iterator[tuple[Token, str]]:
    '''Every display equation token of `documents` that carries a tag, with the name
    of its tag, in the order the page holds them.'''
    for tokens in documents:
        for token in render_markdown.every_token(tokens):
            if token.type not in TAGGED_EQUATION_TOKENS:
                continue
            tag = EQUATION_TAG.search(token.content)
            if tag is not None:
                yield token, tag['name'].strip()


def numbered_equations(
    documents: Sequence[Sequence[Token]],
) -> tuple[NumberedEquation, ...]:
    names = [name for _, name in tagged_equations(documents)]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise RepeatedEquationTag(f'the tags {repeated} each stand on two equations')
    return tuple(NumberedEquation(name=name, number=number)
                 for number, name in enumerate(names, 1))


def rewrite_equation_links(
    inline: Token, by_identifier: dict[str, NumberedEquation],
) -> None:
    '''Replace the text of every link of `inline` to a tagged equation with the
    equation's number in parentheses.'''
    children = inline.children or []
    rewritten: list[Token] = []
    index = 0
    while index < len(children):
        child = children[index]
        target = str(child.attrGet('href') or '') if child.type == 'link_open' else ''
        if not target.startswith(f'#{EQUATION_IDENTIFIER_PREFIX}'):
            rewritten.append(child)
            index += 1
            continue
        equation = by_identifier.get(target[1:])
        if equation is None:
            raise UnknownEquationReference(
                f'a link names {target}, and the tagged equations are '
                f'{sorted(by_identifier) or "none"}')
        closing = next(position for position in range(index, len(children))
                       if children[position].type == 'link_close')
        child.attrSet('class', 'equation-reference')
        text = Token('text', '', 0)
        text.content = f'({equation.number})'
        rewritten.extend((child, text, children[closing]))
        index = closing + 1
    inline.children = rewritten


def with_equations_numbered(
    markdown: render_markdown.PageMarkdown,
) -> tuple[render_markdown.PageMarkdown, tuple[NumberedEquation, ...]]:
    '''`markdown` with every tagged display equation numbered and every link to one
    rewritten, on a copy of its tokens, and the numbered equations.'''
    documents = copy.deepcopy(markdown.documents)
    numbered = numbered_equations(documents)
    by_name = {equation.name: equation for equation in numbered}
    for token, name in tagged_equations(documents):
        equation = by_name[name]
        token.content = EQUATION_TAG.sub(
            lambda _: f'\\tag{{{equation.number}}}', token.content, count=1)
        token.meta = {**(token.meta or {}),
                      render_markdown.EQUATION_IDENTIFIER_META: equation.identifier()}
    by_identifier = {equation.identifier(): equation for equation in numbered}
    for tokens in documents:
        for token in render_markdown.every_token(tokens):
            if token.type == 'inline':
                rewrite_equation_links(token, by_identifier)
    return render_markdown.PageMarkdown(
        parser=markdown.parser, documents=documents,
        headings=render_markdown.headings_of(documents)), numbered

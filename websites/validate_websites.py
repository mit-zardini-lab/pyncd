# Claude Opus 5.5, effort 40.
'''Check the page `websites/export_notebook_page.py` writes for a notebook.

    python websites/validate_websites.py

One `check_` function per claim, each printing one line, and a non-zero exit when any
fails. A fixture notebook is written into a temporary directory and exported there by
the stages of `websites/processing/export_stages.py`. It holds a title, a part with two
sections under it, prose with inline equations, a display equation tagged `square`
and a link naming it, a table, a cell that prints, a cell drawing a small morphism
with `show_diagram` and inspection boxes, a quantity table with a reference row, and a
cell drawing two variants with `show_page_variants`.

The claims are that `DiagramMode.WEBSITE` carries the message HTML mode writes into a
page, that the page holds one figure for each diagram the notebook draws, that the
elements of every figure parse and hold a `dataUpdate` or the variants, that tsncd's
bundle is written once, that every equation was typeset, that the tagged equation is
numbered and the link naming it reads its number, that a link naming no tagged
equation is refused, that several notebooks given in one call are written to one
folder, that every heading carries its identifier and a link button,
that the contents list holds the part with its two sections, that the quantity table
holds its title, its caption, its reference row and both renderings of each quantity,
that the printed text and the collapsed code are shown, and that no element loads a
resource over a network. Where Playwright and Chromium are installed, the page is
opened from its file in headless Chromium, and the frame of the first figure is
checked to draw the diagram with no request made over a network, the theme button to
switch the page and the frame, the units switch to change the text shown in a
quantity cell, and the button Expand of an inspection box to draw the box's diagram as
the figure under a bar that returns to the figure.

Nothing is written into the repository and no port is bound.
'''
from __future__ import annotations

import asyncio
import html.parser
import json
import pathlib
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import nbformat  # noqa: E402

from notebooks.caching.linear_attention import (  # noqa: E402
    causal_linear_attention)
import notebooks.display.notebook_diagrams as notebook_diagrams  # noqa: E402
import websocket_transfer.standalone_page as standalone_page  # noqa: E402
import websites.export_notebook_page as export_notebook_page  # noqa: E402
import websites.processing.execute_for_website as execute_for_website  # noqa: E402
import websites.processing.export_stages as export_stages  # noqa: E402
import websites.processing.number_equations as number_equations  # noqa: E402
import websites.processing.read_notebook_cells as read_notebook_cells  # noqa: E402
import websites.processing.render_cells as render_cells  # noqa: E402
import websites.processing.render_markdown as render_markdown  # noqa: E402
import websites.processing.write_notebook_page as write_notebook_page  # noqa: E402

try:
    import playwright.async_api as playwright_api
except ImportError:
    playwright_api = None

OPENING_CELL = r'''# Drawing a Feature Map

The map $\phi(x) = \mathrm{elu}(x) + 1$ is applied at every entry of $x$, and the
squared norm of a row is

$$
\sum_{i_{m} \in m} x[i_{m}]^{2} \tag{square}
$$

| axis | size |
|---|---|
| $x$ | 8 |
| $h$ | 2 |
'''
PART_CELL = (
    '## Drawing the Map\n\n### The Feature Map Alone\n\n'
    r'The norm [(square)](#eq-square) is not drawn. The figure draws $\phi$ over '
    r'$(x, h)$.')
PRINTED_LINE = 'the fixture has run its setup'
SETUP_CELL = f'''import IPython.display
import notebooks.display.notebook_diagrams as notebook_diagrams
import notebooks.caching.linear_attention.causal_linear_attention as linear_attention
DIAGRAMS = notebook_diagrams.DiagramSettings(mode=notebook_diagrams.DiagramMode.OFF)
FEATURE_MAP = linear_attention.feature_map(
    (linear_attention.tokens, linear_attention.heads))
print({PRINTED_LINE!r})'''
DRAWING_CELL = r'''await notebook_diagrams.show_diagram(
    linear_attention.mapped_projection(linear_attention.tokens, 'W^{Q}'),
    r'The projection $W^{Q}$ followed by the feature map.', settings=DIAGRAMS,
    advanced_display=notebook_diagrams.AdvancedDisplay.INTERACTIVE)'''
DECIMAL_OF_THE_REFERENCE = '6.51 × 10⁶ B'
BINARY_OF_THE_REFERENCE = '6.21 MiB'
QUANTITY_TABLE = {
    'title': 'Bytes Held per Token',
    'caption': r'Each cache holds $h$ heads of $k$ channels.',
    'columns': ['model', 'cache'],
    'rows': [
        {'cells': [{'text': 'softmax attention'},
                   {'decimal': DECIMAL_OF_THE_REFERENCE,
                    'binary': BINARY_OF_THE_REFERENCE}],
         'is_reference': True},
        {'cells': [{'text': 'linear attention'},
                   {'decimal': '1.05 × 10⁶ B', 'binary': '1.00 MiB'}],
         'is_reference': False},
    ],
}
QUANTITY_CELL = f'''IPython.display.display({{
    {json.dumps(read_notebook_cells.QUANTITY_TABLE_MIME_TYPE)}: {QUANTITY_TABLE!r},
    'text/markdown': '| model | cache |\\n|---|---|\\n| softmax attention | '
                     '6.51 × 10⁶ B |',
}}, raw=True)'''
VARIANTS_HEADING_CELL = '### Two Variants\n\nThe map, and the map over the heads alone.'
VARIANTS_CELL = '''group = notebook_diagrams.PageVariantGroup('map', 'Map')
await notebook_diagrams.show_page_variants([
    notebook_diagrams.PageVariant(
        'tokens', group, 'Tokens and heads', '', term=FEATURE_MAP),
    notebook_diagrams.PageVariant(
        'heads', group, 'Heads', '',
        term=linear_attention.feature_map((linear_attention.heads,))),
], 'Two variants of one page.', settings=DIAGRAMS, slug='variants')'''
EQUATIONS_ON_THE_PAGE = 10
DIAGRAMS_DRAWN = 2
CODE_CELLS = 4
HEADING_IDENTIFIERS = (
    'drawing-a-feature-map', 'drawing-the-map', 'the-feature-map-alone',
    'two-variants')
CONTENTS = (('part', 'drawing-the-map', 'Drawing the Map'),
            ('section', 'the-feature-map-alone', 'The Feature Map Alone'),
            ('section', 'two-variants', 'Two Variants'))
ATTRIBUTES_THAT_LOAD = {
    'script': 'src', 'img': 'src', 'iframe': 'src', 'source': 'src', 'video': 'src',
    'audio': 'src', 'embed': 'src', 'object': 'data', 'link': 'href'}
NETWORK_ADDRESS = re.compile(r'^\s*(https?:)?//', re.IGNORECASE)
NETWORK_ADDRESS_IN_A_STYLESHEET = re.compile(
    r'url\(\s*["\']?\s*(https?:)?//|@import', re.IGNORECASE)
DRAWN_TIMEOUT_MS = 60_000
DARK_CANVAS = 'rgb(30, 30, 30)'
FIGURE_FRAME = '#figure-1 iframe'


class WebsiteClaimFails(AssertionError):
    '''A claim the validator checks does not hold.'''


class PageElements(html.parser.HTMLParser):
    '''The parts of a page the checks read, collected as a browser parses them: the
    text of a `script` or `style` element runs to its end tag.'''

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[tuple[dict[str, str], str]] = []
        self.loading_addresses: list[str] = []
        self.stylesheets: list[str] = []
        self.figure_count = 0
        self.contents_links: list[tuple[str, str, str]] = []
        self.anchor_buttons: list[str] = []
        self.heading_identifiers: list[str] = []
        self.closed_code_sources = 0
        self.open_code_sources = 0
        self._open_script: dict[str, str] | None = None
        self._open_style = False
        self._text: list[str] = []
        self._in_contents = False
        self._contents_kind = ''
        self._open_link: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or '' for name, value in attrs}
        if tag in ATTRIBUTES_THAT_LOAD and ATTRIBUTES_THAT_LOAD[tag] in attributes:
            self.loading_addresses.append(attributes[ATTRIBUTES_THAT_LOAD[tag]])
        if 'style' in attributes:
            self.stylesheets.append(attributes['style'])
        classes = attributes.get('class', '').split()
        match tag:
            case 'script':
                self._open_script, self._text = attributes, []
            case 'style':
                self._open_style, self._text = True, []
            case 'figure' if 'notebook-figure' in classes:
                self.figure_count += 1
            case 'nav' if 'contents' in classes:
                self._in_contents = True
            case 'li' if self._in_contents:
                self._contents_kind = (
                    'part' if 'contents-part' in classes else 'section')
            case 'a' if self._in_contents:
                self._open_link, self._text = attributes.get('href', ''), []
            case 'h1' | 'h2' | 'h3' | 'h4' if 'id' in attributes:
                self.heading_identifiers.append(attributes['id'])
            case 'button' if 'anchor-link' in classes:
                self.anchor_buttons.append(attributes.get('data-anchor', ''))
            case 'details' if 'code-source' in classes:
                if 'open' in attributes:
                    self.open_code_sources += 1
                else:
                    self.closed_code_sources += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == 'script' and self._open_script is not None:
            self.scripts.append((self._open_script, ''.join(self._text)))
            self._open_script = None
        elif tag == 'style' and self._open_style:
            self.stylesheets.append(''.join(self._text))
            self._open_style = False
        elif tag == 'a' and self._open_link is not None:
            self.contents_links.append(
                (self._contents_kind, self._open_link, ''.join(self._text).strip()))
            self._open_link = None
        elif tag == 'nav':
            self._in_contents = False

    def handle_data(self, data: str) -> None:
        if (self._open_script is not None or self._open_style
                or self._open_link is not None):
            self._text.append(data)


@dataclass(frozen=True)
class ExportedFixture:
    page_path: pathlib.Path
    text: str
    elements: PageElements


def fixture_notebook() -> nbformat.NotebookNode:
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        nbformat.v4.new_markdown_cell(OPENING_CELL),
        nbformat.v4.new_markdown_cell(PART_CELL),
        nbformat.v4.new_code_cell(SETUP_CELL),
        nbformat.v4.new_code_cell(DRAWING_CELL),
        nbformat.v4.new_code_cell(QUANTITY_CELL),
        nbformat.v4.new_markdown_cell(VARIANTS_HEADING_CELL),
        nbformat.v4.new_code_cell(VARIANTS_CELL),
    ]
    return notebook


def exported_fixture(directory: pathlib.Path) -> ExportedFixture:
    notebook_path = directory / 'Fixture.ipynb'
    nbformat.write(fixture_notebook(), notebook_path)
    state = export_stages.export_page(notebook_path, export_stages.ExportOptions(
        output_path=directory / 'Fixture.html',
        kernel=execute_for_website.kernel_running_this_interpreter(),
        report=lambda line: None))
    text = state.options.output_path.read_text('utf-8')
    elements = PageElements()
    elements.feed(text)
    return ExportedFixture(page_path=state.options.output_path, text=text,
                           elements=elements)


def figure_elements(fixture: ExportedFixture) -> list[tuple[str, object]]:
    return [(attributes[render_cells.FIGURE_ELEMENT_ATTRIBUTE], json.loads(text))
            for attributes, text in fixture.elements.scripts
            if render_cells.FIGURE_ELEMENT_ATTRIBUTE in attributes]


def check_website_mode_carries_the_message_html_mode_writes(
    directory: pathlib.Path,
) -> None:
    settings = notebook_diagrams.DiagramSettings(
        sub_blocks=notebook_diagrams.SubBlocks.EVERY_BODY, page_directory=directory,
        advanced_display=notebook_diagrams.AdvancedDisplay.INTERACTIVE)
    term = notebook_diagrams.present_each_side(
        causal_linear_attention.feature_map(
            (causal_linear_attention.tokens, causal_linear_attention.heads)),
        settings)
    term, settings, auxiliary = notebook_diagrams.package_auxiliary(term, settings)
    record = notebook_diagrams.website_figure(term, settings, auxiliary, 'A caption.')
    written = PageElements()
    written.feed(notebook_diagrams.save_page(term, 'feature-map', settings, auxiliary)
                 .read_text('utf-8'))
    message_of_the_page = next(
        json.loads(text) for attributes, text in written.scripts
        if attributes.get('id') == standalone_page.EMBEDDED_MESSAGE_ID)
    carried = json.loads(json.dumps(
        record['elements'][standalone_page.EMBEDDED_MESSAGE_ID]))
    if carried != message_of_the_page:
        raise WebsiteClaimFails(
            'the message WEBSITE carries differs from the message HTML writes, in the '
            f'keys {sorted(set(carried) ^ set(message_of_the_page))} or their values')
    if record['caption'] != 'A caption.' or record['form'] != 'all-broadcasted':
        raise WebsiteClaimFails(
            f'the record holds the caption {record["caption"]!r} and the form '
            f'{record["form"]!r}')


def check_a_link_to_an_untagged_equation_is_refused() -> None:
    markdown = render_markdown.parse_page_markdown(
        [render_markdown.MarkdownSource(
            '$$\nx \\tag{one}\n$$\n\nSee [(two)](#eq-two).',
            render_markdown.MarkdownLayout.BLOCK)],
        pathlib.Path('.'))
    try:
        number_equations.with_equations_numbered(markdown)
    except number_equations.UnknownEquationReference as error:
        if '#eq-two' not in str(error):
            raise WebsiteClaimFails(f'the refusal does not name the link: {error}')
        return
    raise WebsiteClaimFails(
        'a link to #eq-two was accepted with no equation tagged two')


def check_several_notebooks_are_written_to_one_folder() -> None:
    notebooks = [pathlib.Path('a/First.ipynb'), pathlib.Path('b/Second.ipynb')]
    folder = pathlib.Path('pages')
    paths = export_notebook_page.output_paths(notebooks, None, folder)
    if paths != [folder / 'First.html', folder / 'Second.html']:
        raise WebsiteClaimFails(f'two notebooks are written to {paths}')
    try:
        export_notebook_page.output_paths(notebooks, folder / 'One.html', folder)
    except export_notebook_page.AmbiguousOutput:
        return
    raise WebsiteClaimFails('one page was named for two notebooks and accepted')


def check_one_figure_per_diagram(fixture: ExportedFixture) -> None:
    if fixture.elements.figure_count != DIAGRAMS_DRAWN:
        raise WebsiteClaimFails(
            f'{fixture.elements.figure_count} figures for {DIAGRAMS_DRAWN} diagrams')


def check_the_figure_elements_parse_and_hold_their_figures(
    fixture: ExportedFixture,
) -> None:
    elements = figure_elements(fixture)
    names = [name for name, _ in elements]
    expected = [standalone_page.EMBEDDED_MESSAGE_ID,
                standalone_page.EMBEDDED_VARIANTS_ID]
    if names != expected:
        raise WebsiteClaimFails(
            f'the figures hold the elements {names}, not {expected}')
    message, variants = (contents for _, contents in elements)
    if message.get('msgType') != 'dataUpdate' or not json.loads(message['data']):
        raise WebsiteClaimFails(f'the message holds {sorted(message)}')
    identifiers = [variant['id'] for variant in variants.get('variants', ())]
    if identifiers != ['tokens', 'heads']:
        raise WebsiteClaimFails(
            f'the variants element holds the variants {identifiers}')


def check_the_bundle_is_written_once(fixture: ExportedFixture) -> None:
    bundles = [text for attributes, text in fixture.elements.scripts
               if attributes.get('id') == write_notebook_page.BUNDLE_ELEMENT_ID]
    if len(bundles) != 1 or not bundles[0]:
        raise WebsiteClaimFails(f'{len(bundles)} bundle elements in the page')
    opening = bundles[0][:400]
    if fixture.text.count(opening) != 1:
        raise WebsiteClaimFails(
            f'the opening of the bundle appears {fixture.text.count(opening)} times')


def check_every_equation_was_typeset(fixture: ExportedFixture) -> None:
    placed = (fixture.text.count('class="equation-inline"')
              + fixture.text.count('class="equation-display'))
    typeset = fixture.text.count('<span class="katex">')
    refused = fixture.text.count('class="equation-refused"')
    if (placed, typeset, refused) != (EQUATIONS_ON_THE_PAGE, EQUATIONS_ON_THE_PAGE, 0):
        raise WebsiteClaimFails(
            f'{placed} equations placed, {typeset} typeset and {refused} refused, of '
            f'{EQUATIONS_ON_THE_PAGE}')


def check_the_tagged_equation_is_numbered_and_its_link_reads_the_number(
    fixture: ExportedFixture,
) -> None:
    equation = re.search(
        r'<div class="equation-display equation-numbered" id="eq-square">(.*?)</div>',
        fixture.text, re.DOTALL)
    if equation is None:
        raise WebsiteClaimFails('no numbered equation carries the identifier eq-square')
    if '\\tag{1}' not in equation[1] or 'square' in equation[1].split('anchor-link')[0]:
        raise WebsiteClaimFails('the equation tagged square is not typeset as (1)')
    link = '<a href="#eq-square" class="equation-reference">(1)</a>'
    if link not in fixture.text:
        raise WebsiteClaimFails(f'the page holds no link reading {link}')
    if 'data-anchor="eq-square"' not in fixture.text:
        raise WebsiteClaimFails('the numbered equation has no link button')


def check_every_heading_carries_its_identifier_and_a_link_button(
    fixture: ExportedFixture,
) -> None:
    identifiers = tuple(fixture.elements.heading_identifiers)
    if identifiers != HEADING_IDENTIFIERS:
        raise WebsiteClaimFails(
            f'the headings carry {identifiers}, not {HEADING_IDENTIFIERS}')
    missing = [identifier for identifier in HEADING_IDENTIFIERS
               if identifier not in fixture.elements.anchor_buttons]
    if missing:
        raise WebsiteClaimFails(f'the headings {missing} have no link button')


def check_the_contents_list_holds_the_part_and_its_sections(
    fixture: ExportedFixture,
) -> None:
    listed = tuple((kind, href.removeprefix('#'), text)
                   for kind, href, text in fixture.elements.contents_links)
    if listed != CONTENTS:
        raise WebsiteClaimFails(f'the contents list {listed}, not {CONTENTS}')


def check_the_quantity_table_holds_its_title_caption_and_both_renderings(
    fixture: ExportedFixture,
) -> None:
    expected = (
        '<figcaption class="quantity-table-title">Bytes Held per Token</figcaption>',
        '<p class="quantity-table-caption">Each cache holds',
        f'<span class="quantity-decimal">{DECIMAL_OF_THE_REFERENCE}</span>',
        f'<span class="quantity-binary">{BINARY_OF_THE_REFERENCE}</span>',
        '<tr class="reference-row">',
        'class="reference-marker"',
        'class="units-switch"')
    missing = [part for part in expected if part not in fixture.text]
    if missing:
        raise WebsiteClaimFails(f'the page holds none of {missing}')


def check_the_printed_text_and_the_collapsed_code_are_shown(
    fixture: ExportedFixture,
) -> None:
    printed = f'<pre class="output-text output-stdout">{PRINTED_LINE}</pre>'
    if printed not in fixture.text:
        raise WebsiteClaimFails(
            f'the page does not show the printed line {PRINTED_LINE!r}')
    counts = (fixture.elements.closed_code_sources, fixture.elements.open_code_sources)
    if counts != (CODE_CELLS, 0):
        raise WebsiteClaimFails(
            f'{counts[0]} code cells collapsed and {counts[1]} open, of {CODE_CELLS}')


def check_no_element_loads_a_resource_over_a_network(fixture: ExportedFixture) -> None:
    loaded = [address for address in fixture.elements.loading_addresses
              if NETWORK_ADDRESS.match(address)]
    styled = [match.group(0) for stylesheet in fixture.elements.stylesheets
              for match in NETWORK_ADDRESS_IN_A_STYLESHEET.finditer(stylesheet)]
    if loaded or styled:
        raise WebsiteClaimFails(
            f'the page loads {loaded[:3]} by attribute and {styled[:3]} from a '
            'stylesheet')


FIGURE_DRAWN = f'''() => {{
    const frame = document.querySelector({json.dumps(FIGURE_FRAME)});
    return frame !== null && frame.contentWindow.tsncd !== undefined
        && frame.contentDocument.querySelectorAll('#diagram svg').length > 0;
}}'''


async def opened_page(playwright: object, page_path: pathlib.Path) -> object:
    '''The page opened from its file in a light browser, with the first figure drawn.'''
    browser = await playwright.chromium.launch()
    page = await browser.new_page(
        viewport={'width': 1280, 'height': 900}, color_scheme='light')
    await page.goto(page_path.as_uri())
    await page.locator('#figure-1').scroll_into_view_if_needed()
    await page.wait_for_function(FIGURE_DRAWN, timeout=DRAWN_TIMEOUT_MS)
    await page.wait_for_timeout(500)
    return page


async def first_figure_in_chromium(page_path: pathlib.Path) -> dict[str, object]:
    async with playwright_api.async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page(viewport={'width': 1280, 'height': 900})
        requested: list[str] = []
        page.on('request', lambda request: requested.append(request.url))
        await page.goto(page_path.as_uri())
        await page.locator('#figure-1').scroll_into_view_if_needed()
        await page.wait_for_function(FIGURE_DRAWN, timeout=DRAWN_TIMEOUT_MS)
        await page.wait_for_timeout(500)
        measured = await page.evaluate(f'''() => {{
            const frame = document.querySelector({json.dumps(FIGURE_FRAME)});
            const drawn = frame.contentDocument;
            return {{
                frameHeight: frame.getBoundingClientRect().height,
                diagramDrawings: drawn.querySelectorAll('#diagram svg').length,
                loadingScreenLeft: drawn.getElementById('page-loading') !== null,
            }};
        }}''')
        await browser.close()
    return {**measured, 'requested': requested}


def check_the_first_figure_draws_in_chromium(fixture: ExportedFixture) -> None:
    measured = asyncio.run(first_figure_in_chromium(fixture.page_path))
    network = [address for address in measured['requested']
               if NETWORK_ADDRESS.match(address)]
    if (measured['frameHeight'] <= 0 or measured['diagramDrawings'] == 0
            or measured['loadingScreenLeft'] or network):
        raise WebsiteClaimFails(
            f'the frame is {measured["frameHeight"]} pixels high and holds '
            f'{measured["diagramDrawings"]} drawings, its loading screen '
            f'{"stands" if measured["loadingScreenLeft"] else "is gone"}, and the page '
            f'requested {network[:3]}')


async def themes_before_and_after_the_switch(page_path: pathlib.Path) -> list[str]:
    frame_canvas = f'''() => getComputedStyle(
        document.querySelector({json.dumps(FIGURE_FRAME)}).contentDocument.body
    ).backgroundColor'''
    async with playwright_api.async_playwright() as playwright:
        page = await opened_page(playwright, page_path)
        before = [await page.evaluate('document.documentElement.dataset.theme'),
                  await page.evaluate(frame_canvas)]
        await page.locator('.theme-button').click()
        await page.wait_for_timeout(1500)
        after = [await page.evaluate('document.documentElement.dataset.theme'),
                 await page.evaluate(frame_canvas)]
        await page.context.browser.close()
    return [*before, *after]


def check_the_theme_button_switches_the_page_and_a_frame(
    fixture: ExportedFixture,
) -> None:
    page_before, frame_before, page_after, frame_after = asyncio.run(
        themes_before_and_after_the_switch(fixture.page_path))
    if (page_before, page_after, frame_after) != ('light', 'dark', DARK_CANVAS) \
            or frame_before == DARK_CANVAS:
        raise WebsiteClaimFails(
            f'the page went from {page_before} to {page_after} and the frame from '
            f'{frame_before} to {frame_after}')


async def quantity_texts_before_and_after_the_switch(
    page_path: pathlib.Path,
) -> tuple[str, str]:
    cell = '.quantities td.quantity'
    async with playwright_api.async_playwright() as playwright:
        page = await opened_page(playwright, page_path)
        before = await page.locator(cell).first.inner_text()
        await page.locator('.units-switch button[data-units="binary"]').click()
        after = await page.locator(cell).first.inner_text()
        await page.context.browser.close()
    return before.strip(), after.strip()


def check_the_units_switch_changes_the_text_of_a_quantity_cell(
    fixture: ExportedFixture,
) -> None:
    shown = asyncio.run(quantity_texts_before_and_after_the_switch(fixture.page_path))
    if shown != (DECIMAL_OF_THE_REFERENCE, BINARY_OF_THE_REFERENCE):
        raise WebsiteClaimFails(
            f'the quantity cell read {shown[0]!r} then {shown[1]!r}')


async def levels_through_expand_and_return(page_path: pathlib.Path) -> list[object]:
    frame_window = f'document.querySelector({json.dumps(FIGURE_FRAME)}).contentWindow'
    async with playwright_api.async_playwright() as playwright:
        page = await opened_page(playwright, page_path)
        regions = await page.evaluate(f'{frame_window}.tsncd.regions()')
        expansion = next(region for region in regions if region['kind'] == 'expansion')
        frame_box = await page.locator(FIGURE_FRAME).bounding_box()
        x = frame_box['x'] + expansion['left'] + expansion['width'] / 2
        y = frame_box['y'] + expansion['top'] + expansion['height'] / 2
        await page.mouse.move(x - 2, y - 2)
        await page.mouse.move(x, y)
        frame = page.frame_locator(FIGURE_FRAME)
        await frame.locator('.inspection-box-expand').click()
        await page.wait_for_timeout(1000)
        expanded = await page.evaluate(f'{frame_window}.tsncd.expansionLevels()')
        bars_shown = await frame.locator('.expansion-bar').first.is_visible()
        await frame.locator('.expansion-bar').first.click()
        await page.wait_for_timeout(1000)
        returned = await page.evaluate(f'{frame_window}.tsncd.expansionLevels()')
        await page.context.browser.close()
    return [expanded, bars_shown, returned]


def check_expand_draws_a_box_as_the_figure_under_a_bar_that_returns(
    fixture: ExportedFixture,
) -> None:
    expanded, bars_shown, returned = asyncio.run(
        levels_through_expand_and_return(fixture.page_path))
    if len(expanded) != 2 or not bars_shown or len(returned) != 1:
        raise WebsiteClaimFails(
            f'Expand gave the levels {expanded} with the bars '
            f'{"shown" if bars_shown else "hidden"}, and the first bar {returned}')


PAGE_CHECKS: tuple[Callable[[ExportedFixture], None], ...] = (
    check_one_figure_per_diagram,
    check_the_figure_elements_parse_and_hold_their_figures,
    check_the_bundle_is_written_once,
    check_every_equation_was_typeset,
    check_the_tagged_equation_is_numbered_and_its_link_reads_the_number,
    check_every_heading_carries_its_identifier_and_a_link_button,
    check_the_contents_list_holds_the_part_and_its_sections,
    check_the_quantity_table_holds_its_title_caption_and_both_renderings,
    check_the_printed_text_and_the_collapsed_code_are_shown,
    check_no_element_loads_a_resource_over_a_network,
)
BROWSER_CHECKS: tuple[Callable[[ExportedFixture], None], ...] = (
    check_the_first_figure_draws_in_chromium,
    check_the_theme_button_switches_the_page_and_a_frame,
    check_the_units_switch_changes_the_text_of_a_quantity_cell,
    check_expand_draws_a_box_as_the_figure_under_a_bar_that_returns,
)


def report(name: str, check: Callable[[], None]) -> bool:
    try:
        check()
    except Exception as error:
        print(f'{name}: FAILED {type(error).__name__}: {error}')
        return False
    print(f'{name}: ok')
    return True


def main() -> int:
    with tempfile.TemporaryDirectory() as directory_name:
        directory = pathlib.Path(directory_name)
        passed = [
            report(check_website_mode_carries_the_message_html_mode_writes.__name__,
                   lambda: check_website_mode_carries_the_message_html_mode_writes(
                       directory)),
            report(check_a_link_to_an_untagged_equation_is_refused.__name__,
                   check_a_link_to_an_untagged_equation_is_refused),
            report(check_several_notebooks_are_written_to_one_folder.__name__,
                   check_several_notebooks_are_written_to_one_folder)]
        try:
            fixture = exported_fixture(directory)
        except Exception as error:
            print('exporting the fixture notebook: FAILED '
                  f'{type(error).__name__}: {error}')
            return 1
        passed.extend(report(check.__name__, lambda check=check: check(fixture))
                      for check in PAGE_CHECKS)
        for check in BROWSER_CHECKS:
            if playwright_api is None:
                print(f'{check.__name__}: skipped, Playwright is not installed')
                continue
            passed.append(report(check.__name__, lambda check=check: check(fixture)))
    return 0 if all(passed) else 1


if __name__ == '__main__':
    sys.exit(main())

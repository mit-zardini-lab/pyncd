---
tags: [layer/backends, tool]
code: websites/export_notebook_page.py, websites/processing/, notebooks/display/website_figures.py, notebooks/display/notebook_diagrams.py, websocket_transfer/standalone_page.py
status: evolving
---

# Exporting Notebooks as Websites

Written by Claude Opus 5.5, effort 40, on 2026-10-08.

`websites/export_notebook_page.py` writes a notebook as one HTML file that holds the
notebook's prose, its equations typeset by KaTeX, its code collapsed under each cell, its
quantity tables, and every figure the notebook draws as a live tsncd figure in the flow
of the prose. Each figure is the figure `DiagramMode.HTML` writes as a page of its own,
with its legend and its inspection boxes answering the pointer. The file opens from the
disk with no server and no network, so it can be shared as one file.

```bash
python websites/export_notebook_page.py notebooks/linear_attention/SurveyingLinearAttention.ipynb
python websites/export_notebook_page.py notebooks/x/Y.ipynb --output pages/Y.html
python websites/export_notebook_page.py notebooks/a/A.ipynb notebooks/b/B.ipynb --output-directory pages
python websites/export_notebook_page.py Y.executed.ipynb --use-saved-outputs
```

The page is a different thing from the one page per model written for the lab website,
which `notebooks/website/WebsiteDisplay.md` describes. Those pages hold one figure with
several variants and are embedded by the website's own viewer, which [[Diagram Viewer]]
is to replace. This page holds a whole
notebook.

## The export is one ordered list of stages

`websites/processing/export_stages.py` states the procedure. Each stage is a function
from a `PageState` to a new one, and `EXPORT_STAGES` lists them in the order they run.

| stage | what it adds to the state | module |
|---|---|---|
| `read_notebook` | the notebook, read by nbformat | |
| `execute_in_website_mode` | the notebook with every code cell executed under `PYNCD_DIAGRAMS=website`, or the saved outputs kept | `execute_for_website.py` |
| `collect_outputs` | the cells and their outputs: text, images, markdown, figures and quantity tables | `read_notebook_cells.py` |
| `parse_markdown` | every markdown source parsed, its headings identified and its images embedded | `render_markdown.py` |
| `number_page_equations` | the tagged display equations numbered and the links naming them rewritten | `number_equations.py` |
| `typeset_page_equations` | every equation typeset by one run of node with KaTeX | `typeset_equations.py` |
| `render_page_markdown` | every markdown source rendered as HTML | `render_markdown.py` |
| `render_outputs` | every cell rendered as HTML, with its figures and its quantity tables | `render_cells.py` |
| `assemble_page` | the page, with its header, contents list, stylesheets, tsncd's page and scripts | `write_notebook_page.py` |
| `write_page` | the page written to its file | |

No stage reads a name, a heading or an output of a particular notebook, so the same
command exports any notebook, and one call exports several, each to
`<name>.html` in `--output-directory`. A stage that reads a field an earlier stage has
not produced raises `StageOutOfOrder`.

## The notebook is executed under the website mode

The exporter executes a copy of the notebook with nbclient from the repository root, as
`notebooks/execute_notebook.py` does, with `PYNCD_DIAGRAMS=website` in the environment of
the kernel, and does not write the notebook file. Under `DiagramMode.WEBSITE`,
`show_diagram` and `show_page_variants` display one output in the cell under the MIME
type `application/vnd.pyncd.figure+json`, beside a line of plain text for a viewer that
does not know the type. The output holds the JSON elements a page written under HTML
holds, keyed by the id tsncd reads each from: the `dataUpdate` under
`tsncd-embedded-message` and the localisations under `tsncd-localisations`, or the
variants under `tsncd-variants`. `notebook_diagrams.website_figure` builds them through
`standalone_page.page_message` and `standalone_page.page_localisations`, which
`save_standalone_page` calls as well, so the two modes carry the same message, and
`validate_websites.py` checks that they do. The output also holds the caption, which the
mode does not print, and the form the settings ask for. A figure records the bodies it
drew, as INLINE and BROWSER do, so a later figure of the page leaves them out.

`--save-executed` writes the executed notebook of one notebook with these outputs, and
`--use-saved-outputs` exports from saved outputs without executing. A notebook saved
after an INLINE run is exported with its figures as images. A figure a notebook sends
through `websocket_transfer` directly does not reach the page.

## A notebook displays a quantity table beside its decimal markdown

A cell displays a quantity table as one output holding `text/markdown`, the decimal
rendering Jupyter shows, and `application/vnd.pyncd.quantity-table+json`:

```json
{"title": "Bytes Held per Token", "caption": "Each cache holds $h$ heads.",
 "columns": ["model", "cache"],
 "rows": [{"cells": [{"text": "softmax attention"},
                     {"decimal": "6.51 × 10⁶ B", "binary": "6.21 MiB"}],
           "is_reference": true}]}
```

The page reads the second type. The title stands above the table as its caption and the
caption under it, and the title, the caption, the column labels and every text cell are
rendered as prose, so an equation or a link in them is typeset and linked. A quantity
cell holds both renderings, and the root of the page says which is shown. A column whose
every cell is a quantity is aligned right in tabular figures. A row marked
`is_reference` is the baseline the other rows are compared with, and is drawn on a tinted
ground with a rule on its left and a small mark reading reference. A table scrolls in its
own box on a narrow window. A table missing a field raises `MalformedQuantityTable`.

## Tagged display equations are numbered

A display equation may carry `\tag{name}`, which KaTeX in Jupyter shows as `(name)`.
The exporter numbers the tagged display equations in the order the page holds them,
writes `\tag{n}` in place of each name before KaTeX typesets it, and gives the equation
the identifier `eq-name` and a link button. A markdown link whose target is `#eq-name`,
written in a notebook as `[(name)](#eq-name)`, is rewritten to read `(n)` and leads to
the equation. A link naming no tagged equation raises `UnknownEquationReference`, and a
name tagged twice raises `RepeatedEquationTag`. An equation with no tag is not numbered.
The number of a tagged equation is laid out after the equation in the flow of its line.
KaTeX places the number absolutely at the right edge, so an equation wider than the
column would run under it. The page instead centres the equation and scrolls it with its
number when the equation is wider than the column.

## The page has a header, a contents list and links to its sections

The header of the page holds the title, the switch of units where the page holds a
quantity table, labelled 10ⁿ and 1024ⁿ, and the button that switches between the light
and the dark theme. The theme starts from the theme the system asks for, and both
choices are kept in `localStorage` under `pyncd-page-theme` and `pyncd-page-units`, read
by a script at the top of the head before the page paints. A browser that blocks storage
opens the page in the system's theme and the decimal units.

The contents list names the parts of the page, which are the headings of the shallowest
level under the title, with the sections of each part, the headings one level deeper,
indented under it with a rule. It stands in a column beside the notebook on a window
1240 pixels wide or wider, and behind the button Contents of the header on a narrower
one, where it opens as a panel and closes when a link of it is followed. As the page
scrolls, the list marks the section whose heading last passed under the header and the
part holding it.

Every heading carries an identifier read from its text, so it stays the same from one
export to the next while the text does, and a button that copies the address of the page
with the identifier as its fragment and writes the fragment into the address bar. A page
opened at a fragment, or sent to one by a link, is scrolled to the target again each time
the layout moves, because a frame above the target changes height as its figure draws.
The scrolling stops once the layout has been still for 1.5 seconds, after 15 seconds,
or as soon as the reader scrolls, presses a key or touches the page.

## A figure is a frame running tsncd's page

tsncd's built page shell, without the element that loads its bundle, is written into
the page once as a JSON string, and the bundle, about 1.1 MB, once as the text of an
inert `script` element, escaped as `standalone_page.text_of_script_element` escapes it.
Each figure is written as a `figure` holding its JSON elements.
`websites/processing/notebook_page_figures.js` builds a figure once it comes within
1200 pixels of the window, as an `iframe` whose `srcdoc` is the shell holding the
figure's elements and the bundle, which is the standalone page assembled in the browser.
A `srcdoc` frame shares the origin of the page, including the opaque origin of a page
opened from `file://`, so the page reads the size of the drawn figure from the frame's
document and gives the frame that height. No more than eight frames are kept.
A frame far from the window is removed, its height kept, and built again when the reader
returns to it, because each frame runs a whole tsncd page.

Each figure is drawn with `controls: shown`, so its frame holds tsncd's diagram viewer,
[[Diagram Viewer]]: the row of controls with the variants, the three forms, the width,
the sizing and the zoom, and the camera that pans and zooms the figure under the row.
The page draws no selector of its own, because a second copy of the controls would fork
the viewer. Since 2026-10-22 the frame is as tall as the row and the figure at the scale
that fits the width of the frame, between 60% and 100%, read from the camera's stage and
canvas, up to 80% of the window and at least 420 pixels where the figure is taller. The
reader pans the rest of a taller figure into view with the camera, and the camera leaves
the wheel to the page where the figure stands at its edge. A figure that opens
inspection boxes is given a frame at least 460 pixels high. The button Full screen gives
a figure the whole window. Before 2026-10-22 the page hid tsncd's row, drew a toolbar
with a selector of the forms and of the variants, and let a capped figure scroll inside
its frame once the reader had clicked it.

tsncd answers every draw with a `tsncd-state` message, from which the page keeps the
form and the variant on display, per [[Diagram Wire Format]]. A page opens its own
message in the all-broadcasted form and the system's theme whatever the message says, so
the theme of the page, the form the settings asked for, and a form or a variant the
reader chose before a frame was removed, are dispatched to the frame as a
`tsncd-display` message after tsncd's own handler of `DOMContentLoaded` has registered
its answer to such messages and before it draws. The figure is drawn once, in the theme
of the page. The theme button dispatches the event `pyncd-theme-change`, and every live
frame is sent the new theme. A frame draws no button of the theme, because its host sets
the theme.

An inspection box that draws a diagram holds a button labelled Expand, which tsncd draws
on the display of any page with inspection boxes, per *The diagram of a box can be
expanded into the figure* in [[Advanced Display]]. Pressing it draws the diagram as the
figure of the frame under a bar for each level, the whole figure first, and pressing a
bar returns to its level. The bars stand in the frame's document above the figure, and
the frame is sized again after each switch.

The button is offered for the body of an `ops.BlockOperator` and for an operator
expansion. A titled `cat.Block` drawn in place has no diagram of its own in its box, so
a notebook that wants a titled block to expand draws it as a box.
`notebooks/display/titled_blocks_as_boxes.py` replaces each block named in a mapping of
titles by a box at display time, and leaves the term the validator reads unchanged. A
notebook that draws boxes this way sets `SubBlocks.NO_BODIES`, because the inspection box
already holds the body and a body drawn beside the figure pushes the figure out of the
visible part of its frame.

## Gaps

- An inspection box of an inline figure is held to its frame. Growing the frame while
  the pointer is over it was considered and not built, because tsncd places a box inside
  the frame's viewport, and a frame grown past the bottom of the window would place boxes
  out of view. The button Full screen gives the boxes the whole window.
- The heights of the figures are known only once each frame has drawn, so the page grows
  below the window as frames are built, and a page opened at a fragment holds the target
  in place by scrolling to it again. Measuring every figure at export time in a headless
  browser would reserve the heights.
- tsncd posts no message when the reader expands a figure, so a host page holding a
  tsncd page in a frame, such as the lab website, learns of a level only from the
  `tsncd-state` message every draw posts.

## See also

- [[Diagram Display]] states the modes of `show_diagram`.
- [[Diagram Wire Format]] states the elements a page holds and the messages it answers.
- [[Advanced Display]] states the legend, the inspection boxes and the button Expand.

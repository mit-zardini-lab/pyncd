---
tags: [layer/backends, reference]
code: ../tsncd/src/html_infrastructure/, ../tsncd/src/advanced_display/displayControls.ts, ../tsncd/src/display/Render/blockTitleMark.ts
status: evolving
---

# Diagram Viewer

Written by Claude Opus 5.5, effort 10, on 2026-10-22.

The diagram viewer is the page around a tsncd figure. It holds the camera that pans and
zooms the figure, the row of controls above it, and the selection of a block by its title.
It lives in tsncd's `src/html_infrastructure/`. The user ruled on 2026-10-22 that this
folder is the standard viewer of the lab website, `mit-zardini-lab.github.io`, and that
every copy of the viewer is to be replaced by it.

## Where the viewer came from

The lab website wrote the first viewer. Its `_includes/diagram-gestures.js` is a camera
that the Jekyll plugin `_plugins/diagrams.rb` writes into each embedded figure page, and
its `js/diagram-viewer.js` draws the toolbar of the outer page: the model picker, the
variants, the forms, the theme, the zoom and the share button. The outer page holds the
figure in an iframe and opens it with `controls=hidden`, so tsncd draws no controls of
its own there.

On 2026-10-20 the camera and the controls were ported from the website at commit 9b74da4
into tsncd's `src/html_infrastructure/`, and `blockSelection.ts` was added beside them,
through which a host page selects a block of a framed figure by its title.

## What each module does

| module | what it holds |
|---|---|
| `cameraGeometry.ts` | the arithmetic of the camera: the limits of the scale, the view held inside its stage, a zoom about a point, the scale that fits a stage |
| `diagramCamera.ts` | the events of the camera: a mouse drag, the wheel, a pinch, one finger and the arrow keys |
| `cameraOverlays.ts` | moves each inspection box into the camera, so the box zooms and pans with the figure |
| `controlButtons.ts`, `controlIcons.ts`, `controlStyles.ts` | the buttons, the dropdowns a narrow row folds into, the icons and the stylesheet |
| `zoomControls.ts` | the group of the zoom: a button −, a slider, the scale on display and a button + |
| `blockSelection.ts` | outlines the blocks a host names, pans to the first, and reports the block a reader clicks |

`advanced_display/displayControls.ts` builds tsncd's own row from these modules, and
`src/index.ts` installs the camera on a page whose message says `controls: shown`.

## The viewer is independent of the renderer

The viewer imports nothing from outside its own folder. It handles elements, pointer
events and numbers, and it holds no term, setting or theme. A value it needs from the
renderer is passed in by `src/index.ts`, which is the one module that joins the two.
`test/html_infrastructure.test.ts` reads every module of the folder and fails on an
import that leaves it.

The renderer does not import the viewer either. The first version of the block selection
had `CategoryRenderer.ts` and `Multiline.ts` call `blockSelection.mark_block_region` to set
an attribute on a block's rectangle. That call put a DOM attribute into the `Framework`
layer, which holds no HTML, and made the renderer depend on the viewer. The renderer now
records a block's title through `Render/blockTitleMark.ts`, which calls
`DrawHandler.set_data`. A backend that keeps no data on its elements records nothing, and
`HTMLDrawHandler` writes the record as the attribute `data-tsncd-block-title`.
`blockSelection.ts` reads that attribute as the wire contract states it, under *A page
whose blocks a host selects* in [[Diagram Wire Format]]. `test/block_selection.test.ts`
asserts that the two modules name the same attribute.

The independence is what lets the viewer serve more than one host. A page drawn by tsncd
uses it through `displayControls.ts`, and the lab website or a dashboard can load the same
modules around a figure held in a frame.

## How a page uses the viewer

A message with `controls: shown` lays the page out as the camera's stage, with the row of
controls at the top and the figure filling the rest. The figure opens at the scale that
fits the width of the stage, between 60% and 100%. The renderer measures itself with
`getBoundingClientRect`, so the camera paints the figure unscaled while it is drawn and
paints the view again once the draw has settled. A message with `controls: hidden` gets no
camera, and the figure is drawn as it was before the viewer existed. A headless capture is
drawn that way.

A host holding the page in a frame posts `{type: 'tsncd-select-block', title}` to select a
block, and hears `{type: 'tsncd-block-chosen', title}` when a reader clicks one.
[[Diagram Wire Format]] states both messages, and the address parameters and the
`tsncd-display` message through which a host sets the form and the theme.

## What remains before the website runs the viewer

The website still runs its own copy. The steps are these, in order.

1. Export every page under `diagrams/<slug>/figure.html` again from pyncd with a bundle
   built from `main`, and open it with `controls=shown`.
2. Delete `_includes/diagram-gestures.js` and the step of `_plugins/diagrams.rb` that writes
   it into the embed pages.
3. Delete the forms, the theme and the zoom from `js/diagram-viewer.js` and
   `_includes/diagram-viewer.html`, which tsncd's row now draws. The model picker, the
   share button and the layout of the page stay on the website.
4. Pass the outer page's choices to the frame through the address and the `tsncd-display`
   message, and read `tsncd-state` back, as the website already does for the variant.

A change to how a figure is panned, zoomed or controlled is made in
`src/html_infrastructure/` from now on. Making it in the website's copy forks the viewer
again.

## See also

- [[Diagram Wire Format]]: the messages and the address parameters a host uses
- [[Advanced Display]]: the legend and the inspection boxes the camera carries
- [[Diagram Display]]: the modes and the capture

// Claude Opus 5.5, effort 40. Moved onto tsncd's diagram viewer by Claude Opus 5.5, effort 10.
/*
 * Builds every figure of a notebook page as a frame running tsncd's page.
 *
 * `websites/processing/write_notebook_page.py` writes tsncd's page shell and bundle into
 * the page once, and writes each figure as a `figure.notebook-figure` holding the JSON
 * elements of its output. A figure is built when it comes within `BUILD_MARGIN` of the
 * window, as an `iframe` whose `srcdoc` is the shell holding the figure's elements and
 * the bundle. No more than `MOST_LIVE_FRAMES` frames are kept, and a frame far from the
 * window is removed and built again when the reader returns to it.
 *
 * Each figure is drawn with `controls: shown`, so the frame holds tsncd's diagram
 * viewer, `src/html_infrastructure/` in tsncd: the row of controls with the variants,
 * the forms, the width, the sizing and the zoom, and the camera that pans and zooms the
 * figure under it. A `srcdoc` frame shares the origin of the page, which lets the page
 * read the camera's stage and canvas and give the frame the height of the row and of
 * the figure at the scale that fits the width of the frame, or
 * `ROOM_FOR_INSPECTION_BOXES_PX` where the figure opens inspection boxes. A frame taller
 * than the height cap shows the cap, and the reader pans the rest into view. The camera
 * leaves the wheel to the page where the figure stands at its edge, so the page scrolls
 * past a frame.
 *
 * The theme of the page, and a form or a variant chosen before a frame was removed, are
 * dispatched as a `tsncd-display` message once tsncd has read its elements and before
 * it draws, so the figure is drawn once and in the theme of the page. tsncd answers
 * every draw with a `tsncd-state` message, from which the form and the variant are
 * kept. When the theme of the page changes, the event `pyncd-theme-change` of
 * `notebook_page_controls.js` is answered by posting the theme to every live frame.
 */
'use strict';

(() => {
    const SHELL_ID = 'pyncd-tsncd-shell';
    const BUNDLE_ID = 'pyncd-tsncd-bundle';
    const FIGURE_SELECTOR = 'figure.notebook-figure';
    const ELEMENT_SELECTOR = 'script[data-tsncd-element]';
    const DISPLAY_MESSAGE_TYPE = 'tsncd-display';
    const STATE_MESSAGE_TYPE = 'tsncd-state';
    const FORM_OPENED_WITHOUT_A_CHOICE = 'all-broadcasted';
    const CAMERA_PAGE_CLASS = 'diagram-camera-page';
    const CAMERA_STAGE_SELECTOR = '.diagram-camera-stage';
    const CAMERA_CANVAS_SELECTOR = '.diagram-camera-canvas';
    const LEAST_FITTED_SCALE = 0.6;
    const MOST_FITTED_SCALE = 1;
    const BUILD_MARGIN = '1200px 0px';
    const MOST_LIVE_FRAMES = 8;
    const FRAME_PADDING_PX = 20;
    const SMALLEST_HEIGHT_CAP_PX = 420;
    const ROOM_FOR_INSPECTION_BOXES_PX = 460;
    const HEIGHT_CAP_FRACTION_OF_WINDOW = 0.8;
    const REMEASURE_DELAYS_MS = [60, 250, 800, 2000];
    const THEME_EVENT = 'pyncd-theme-change';

    const shellElement = document.getElementById(SHELL_ID);
    const bundleElement = document.getElementById(BUNDLE_ID);
    if (shellElement === null || bundleElement === null) {
        return;
    }
    const shell = JSON.parse(shellElement.textContent);
    const bundle = bundleElement.textContent;
    const figures = [...document.querySelectorAll(FIGURE_SELECTOR)].map(figureState);
    const liveFigures = new Set();

    function figureState(figure) {
        return {
            figure,
            holder: figure.querySelector('.figure-holder'),
            waiting: figure.querySelector('.figure-waiting'),
            fullScreenButton: figure.querySelector('.figure-full-screen'),
            form: figure.dataset.form || FORM_OPENED_WITHOUT_A_CHOICE,
            variant: null,
            frame: null,
            drawn: false,
            near: false,
            fullScreen: false,
        };
    }

    function textOfScriptElement(text) {
        return text.replace(/<(?=!--|\/?script)/gi, '\\x3C');
    }

    function scriptElement(attributes, text) {
        return `<script${attributes}>${text}</script>`;
    }

    function pageIsDark() {
        return document.documentElement.dataset.theme === 'dark';
    }

    function choiceOnOpening(state) {
        const choice = {type: DISPLAY_MESSAGE_TYPE, darkMode: pageIsDark()};
        if (state.form !== FORM_OPENED_WITHOUT_A_CHOICE) {
            choice.form = state.form;
        }
        if (state.variant !== null) {
            choice.variant = state.variant;
        }
        return choice;
    }

    function choiceDispatcher(choice) {
        const message = JSON.stringify(choice).replace(/</g, '\\u003c');
        return scriptElement('', textOfScriptElement(
            "document.addEventListener('DOMContentLoaded', () => window.dispatchEvent("
            + `new MessageEvent('message', {data: ${message}})));`));
    }

    function frameDocument(state) {
        const elements = [...state.figure.querySelectorAll(ELEMENT_SELECTOR)]
            .map((element) => scriptElement(
                ` type="application/json" id="${element.dataset.tsncdElement}"`,
                element.textContent))
            .join('\n');
        const endOfBody = shell.lastIndexOf('</body>');
        return shell.slice(0, endOfBody)
            + elements
            + scriptElement('', bundle)
            + choiceDispatcher(choiceOnOpening(state))
            + shell.slice(endOfBody);
    }

    function heightCap() {
        return Math.max(
            SMALLEST_HEIGHT_CAP_PX,
            Math.round(window.innerHeight * HEIGHT_CAP_FRACTION_OF_WINDOW));
    }

    function framePage(state) {
        try {
            return state.frame === null ? null : state.frame.contentDocument;
        } catch (error) {
            return null;
        }
    }

    function fittedScale(stageWidth, figureWidth) {
        return figureWidth <= 0 ? MOST_FITTED_SCALE : Math.min(
            MOST_FITTED_SCALE, Math.max(LEAST_FITTED_SCALE, stageWidth / figureWidth));
    }

    function measuredSize(state) {
        const page = framePage(state);
        const stage = page.querySelector(CAMERA_STAGE_SELECTOR);
        const canvas = page.querySelector(CAMERA_CANVAS_SELECTOR);
        if (!page.documentElement.classList.contains(CAMERA_PAGE_CLASS)
            || stage === null || canvas === null) {
            return {width: page.documentElement.scrollWidth, height: page.body.offsetHeight};
        }
        const scale = fittedScale(stage.clientWidth, canvas.offsetWidth);
        const rowHeight = stage.getBoundingClientRect().top;
        return {
            width: Math.ceil(canvas.offsetWidth + FRAME_PADDING_PX),
            height: Math.ceil(rowHeight + canvas.offsetHeight * scale + FRAME_PADDING_PX),
        };
    }

    function opensInspectionBoxes(state) {
        const view = state.frame.contentWindow;
        return view.tsncd !== undefined && typeof view.tsncd.regions === 'function'
            && view.tsncd.regions().some((region) => region.kind !== 'none');
    }

    function resize(state) {
        const page = framePage(state);
        if (page === null) {
            return;
        }
        state.drawn = state.drawn || page.getElementById('page-loading') === null;
        if (!state.drawn) {
            return;
        }
        state.waiting.hidden = true;
        const measured = measuredSize(state);
        state.figure.style.setProperty('--natural-width', `${measured.width}px`);
        if (state.fullScreen) {
            state.holder.style.height = '';
            return;
        }
        const wanted = opensInspectionBoxes(state)
            ? Math.max(measured.height, ROOM_FOR_INSPECTION_BOXES_PX) : measured.height;
        state.holder.style.height = `${Math.min(wanted, heightCap())}px`;
    }

    function resizeSoon(state) {
        window.requestAnimationFrame(() => resize(state));
    }

    function resizeAfterDrawing(state) {
        resizeSoon(state);
        REMEASURE_DELAYS_MS.forEach((delay) => window.setTimeout(() => resize(state), delay));
    }

    function watch(state, frame) {
        if (state.frame !== frame) {
            return;
        }
        const page = framePage(state);
        const view = frame.contentWindow;
        const observer = new view.ResizeObserver(() => resizeSoon(state));
        observer.observe(page.body);
        page.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') {
                leaveFullScreen(state);
            }
        });
        resizeAfterDrawing(state);
    }

    function build(state) {
        const frame = document.createElement('iframe');
        frame.className = 'figure-frame';
        frame.title = `Figure ${state.figure.id.replace('figure-', '')}`;
        state.frame = frame;
        state.drawn = false;
        frame.addEventListener('load', () => watch(state, frame));
        frame.srcdoc = frameDocument(state);
        state.holder.appendChild(frame);
        liveFigures.add(state);
        removeDistantFrames();
    }

    function remove(state) {
        state.frame.remove();
        state.frame = null;
        state.drawn = false;
        state.waiting.hidden = false;
        liveFigures.delete(state);
    }

    function distanceFromWindow(state) {
        const box = state.figure.getBoundingClientRect();
        return Math.abs(box.top + box.height / 2 - window.innerHeight / 2);
    }

    function removeDistantFrames() {
        const excess = liveFigures.size - MOST_LIVE_FRAMES;
        if (excess <= 0) {
            return;
        }
        [...liveFigures]
            .filter((state) => !state.near && !state.fullScreen)
            .sort((first, second) => distanceFromWindow(second) - distanceFromWindow(first))
            .slice(0, excess)
            .forEach(remove);
    }

    function post(state, choice) {
        const view = state.frame === null ? null : state.frame.contentWindow;
        if (view !== null && view.tsncd !== undefined) {
            view.postMessage({type: DISPLAY_MESSAGE_TYPE, ...choice}, '*');
            return;
        }
        if (state.frame !== null) {
            remove(state);
            build(state);
        }
    }

    function answerState(event) {
        const message = event.data;
        if (message === null || typeof message !== 'object'
            || message.type !== STATE_MESSAGE_TYPE) {
            return;
        }
        const state = [...liveFigures].find((live) =>
            live.frame !== null && live.frame.contentWindow === event.source);
        if (state === undefined) {
            return;
        }
        state.form = message.form;
        state.variant = message.variant;
        resizeAfterDrawing(state);
    }

    function enterFullScreen(state) {
        state.figure.style.minHeight = `${state.figure.offsetHeight}px`;
        state.fullScreen = true;
        state.figure.classList.add('is-full-screen');
        document.documentElement.classList.add('has-full-screen-figure');
        state.fullScreenButton.setAttribute('aria-pressed', 'true');
        state.fullScreenButton.textContent = 'Close full screen';
        if (state.frame === null) {
            build(state);
        }
        resize(state);
    }

    function leaveFullScreen(state) {
        if (!state.fullScreen) {
            return;
        }
        state.fullScreen = false;
        state.figure.classList.remove('is-full-screen');
        document.documentElement.classList.remove('has-full-screen-figure');
        state.fullScreenButton.setAttribute('aria-pressed', 'false');
        state.fullScreenButton.textContent = 'Full screen';
        state.figure.style.minHeight = '';
        resize(state);
    }

    function listenToFullScreenButton(state) {
        state.fullScreenButton.addEventListener('click', () => {
            if (state.fullScreen) {
                leaveFullScreen(state);
            } else {
                enterFullScreen(state);
            }
        });
    }

    const stateOfFigure = new Map(figures.map((state) => [state.figure, state]));
    const nearWindow = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            const state = stateOfFigure.get(entry.target);
            state.near = entry.isIntersecting;
            if (state.near && state.frame === null) {
                build(state);
            }
        });
        removeDistantFrames();
    }, {rootMargin: BUILD_MARGIN});

    figures.forEach((state) => {
        listenToFullScreenButton(state);
        nearWindow.observe(state.figure);
    });
    window.addEventListener('message', answerState);
    document.addEventListener(THEME_EVENT, () => {
        [...liveFigures].forEach((state) => post(state, {darkMode: pageIsDark()}));
    });
    window.addEventListener('resize', () => liveFigures.forEach(resize));
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
            figures.forEach(leaveFullScreen);
        }
    });
})();

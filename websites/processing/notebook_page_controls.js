// Claude Opus 5.5, effort 40.
/*
 * Answers the header, the contents list and the link buttons of a notebook page.
 *
 * The theme button switches the page between its light and its dark theme, keeps the
 * choice in `localStorage` under `pyncd-page-theme`, and dispatches the event
 * `pyncd-theme-change` on the document, which `notebook_page_figures.js` answers by
 * drawing every live figure in the theme. Until the reader chooses, the page follows
 * the theme the system asks for. The units switch shows every quantity of the page in
 * powers of ten or in powers of 1024 and keeps the choice under `pyncd-page-units`.
 *
 * The contents list marks the part and the section the reader is in as the page
 * scrolls, which is the last heading listed whose top has passed under the header. On
 * a narrow window the list stands behind the button Contents of the header and closes
 * when a link of it is followed. A link button beside a heading or a numbered
 * equation copies the address of the page with the identifier of its target as the
 * fragment.
 *
 * A page opened at a fragment, or sent to one by a link, is scrolled to the target
 * again each time the layout moves, because a frame above the target changes height
 * as its figure draws. The scrolling stops once the layout has not moved for
 * `SETTLED_AFTER_MS`, after `LONGEST_SETTLING_MS`, or as soon as the reader scrolls,
 * presses a key or touches the page.
 */
'use strict';

(() => {
    const THEME_KEY = 'pyncd-page-theme';
    const UNITS_KEY = 'pyncd-page-units';
    const THEME_EVENT = 'pyncd-theme-change';
    const DARK_QUERY = '(prefers-color-scheme: dark)';
    const WIDE_LAYOUT_QUERY = '(min-width: 1240px)';
    const SETTLED_AFTER_MS = 1500;
    const LONGEST_SETTLING_MS = 15000;
    const SETTLING_CHECK_MS = 200;
    const COPY_FEEDBACK_MS = 1600;
    const SPY_MARGIN_PX = 16;
    const root = document.documentElement;

    function stored(key) {
        try {
            return window.localStorage.getItem(key);
        } catch (error) {
            return null;
        }
    }

    function store(key, value) {
        try {
            window.localStorage.setItem(key, value);
        } catch (error) {
            return;
        }
    }

    const themeButton = document.querySelector('.theme-button');

    function markTheme() {
        const dark = root.dataset.theme === 'dark';
        const other = dark ? 'light' : 'dark';
        themeButton.querySelector('.theme-button-label').textContent =
            dark ? 'Light' : 'Dark';
        themeButton.setAttribute('aria-label', `Switch to the ${other} theme`);
        themeButton.title = `Switch to the ${other} theme`;
    }

    function showTheme(theme) {
        root.dataset.theme = theme;
        markTheme();
        document.dispatchEvent(new CustomEvent(THEME_EVENT, {detail: {theme}}));
    }

    markTheme();
    themeButton.addEventListener('click', () => {
        const theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
        store(THEME_KEY, theme);
        showTheme(theme);
    });
    window.matchMedia(DARK_QUERY).addEventListener('change', (query) => {
        const chosen = stored(THEME_KEY);
        if (chosen !== 'light' && chosen !== 'dark') {
            showTheme(query.matches ? 'dark' : 'light');
        }
    });

    const unitButtons = [...document.querySelectorAll('.units-switch button')];

    function showUnits(units) {
        root.dataset.units = units;
        unitButtons.forEach((button) => button.setAttribute(
            'aria-pressed', String(button.dataset.units === units)));
    }

    showUnits(root.dataset.units === 'binary' ? 'binary' : 'decimal');
    unitButtons.forEach((button) => button.addEventListener('click', () => {
        store(UNITS_KEY, button.dataset.units);
        showUnits(button.dataset.units);
    }));

    const contents = document.querySelector('.contents');
    const contentsButton = document.querySelector('.contents-button');
    const wideLayout = window.matchMedia(WIDE_LAYOUT_QUERY);

    function openContents(open) {
        document.body.classList.toggle('contents-open', open);
        if (contentsButton !== null) {
            contentsButton.setAttribute('aria-expanded', String(open));
        }
    }

    if (contents !== null && contentsButton !== null) {
        contentsButton.addEventListener('click', (event) => {
            event.stopPropagation();
            openContents(!document.body.classList.contains('contents-open'));
        });
        contents.addEventListener('click', (event) => {
            if (event.target.closest('a') !== null && !wideLayout.matches) {
                openContents(false);
            }
        });
        document.addEventListener('click', (event) => {
            if (!contents.contains(event.target)) {
                openContents(false);
            }
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') {
                openContents(false);
            }
        });
        wideLayout.addEventListener('change', () => openContents(false));
    }

    function headerHeight() {
        const header = document.querySelector('.page-header');
        return header === null ? 0 : header.getBoundingClientRect().height;
    }

    const spied = contents === null ? [] : [...contents.querySelectorAll('a[href^="#"]')]
        .map((link) => ({
            link,
            target: document.getElementById(decodeURIComponent(link.hash.slice(1))),
            part: link.closest('.contents-part').querySelector(':scope > a'),
        }))
        .filter((entry) => entry.target !== null);

    function keepInView(link) {
        if (contents.scrollHeight <= contents.clientHeight) {
            return;
        }
        const box = link.getBoundingClientRect();
        const frame = contents.getBoundingClientRect();
        if (box.top < frame.top) {
            contents.scrollTop -= frame.top - box.top + SPY_MARGIN_PX;
        } else if (box.bottom > frame.bottom) {
            contents.scrollTop += box.bottom - frame.bottom + SPY_MARGIN_PX;
        }
    }

    function markCurrentSection() {
        const line = headerHeight() + SPY_MARGIN_PX;
        let current = null;
        for (const entry of spied) {
            if (entry.target.getBoundingClientRect().top - line > 1) {
                break;
            }
            current = entry;
        }
        spied.forEach((entry) => {
            entry.link.classList.toggle('is-current', entry === current);
            entry.link.toggleAttribute('aria-current', entry === current);
            entry.link.classList.toggle(
                'is-current-part', current !== null && entry.link === current.part);
        });
        if (current !== null) {
            keepInView(current.link);
        }
    }

    let spyQueued = false;

    function markSoon() {
        if (spyQueued) {
            return;
        }
        spyQueued = true;
        window.requestAnimationFrame(() => {
            spyQueued = false;
            markCurrentSection();
        });
    }

    if (spied.length) {
        window.addEventListener('scroll', markSoon, {passive: true});
        window.addEventListener('resize', markSoon);
        markCurrentSection();
    }

    async function copiedByTheClipboard(text) {
        if (navigator.clipboard === undefined || !window.isSecureContext) {
            return false;
        }
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch (error) {
            return false;
        }
    }

    async function copyText(text) {
        if (await copiedByTheClipboard(text)) {
            return;
        }
        const area = document.createElement('textarea');
        area.value = text;
        area.setAttribute('readonly', '');
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        const copied = document.execCommand('copy');
        area.remove();
        if (!copied) {
            throw new Error('the browser refused to copy');
        }
    }

    function showFeedback(button, text) {
        button.dataset.feedback = text;
        button.classList.add('shows-feedback');
        window.setTimeout(() => button.classList.remove('shows-feedback'), COPY_FEEDBACK_MS);
    }

    document.addEventListener('click', (event) => {
        const button = event.target.closest('.anchor-link');
        if (button === null) {
            return;
        }
        const identifier = button.dataset.anchor;
        const address = `${window.location.href.split('#')[0]}#${identifier}`;
        copyText(address).then(
            () => showFeedback(button, 'Link copied'),
            () => showFeedback(button, address));
        try {
            window.history.replaceState(null, '', `#${identifier}`);
        } catch (error) {
            return;
        }
    });

    let stopSettling = () => undefined;

    function settleOn(identifier) {
        stopSettling();
        const target = document.getElementById(identifier);
        if (target === null) {
            return;
        }
        const started = performance.now();
        let moved = started;
        let settling = true;
        const place = () => target.scrollIntoView({block: 'start'});
        const observer = new ResizeObserver(() => {
            if (settling) {
                moved = performance.now();
                place();
            }
        });
        const readerMoves = ['wheel', 'touchstart', 'keydown', 'pointerdown'];
        const stop = () => {
            settling = false;
            observer.disconnect();
            readerMoves.forEach((name) => window.removeEventListener(name, stop));
        };
        stopSettling = stop;
        place();
        observer.observe(document.querySelector('main') || document.body);
        readerMoves.forEach((name) => window.addEventListener(name, stop, {passive: true}));
        const check = () => {
            const now = performance.now();
            if (!settling) {
                return;
            }
            if (now - moved > SETTLED_AFTER_MS || now - started > LONGEST_SETTLING_MS) {
                stop();
                return;
            }
            window.setTimeout(check, SETTLING_CHECK_MS);
        };
        window.setTimeout(check, SETTLING_CHECK_MS);
    }

    function settleOnTheFragment() {
        const identifier = decodeURIComponent(window.location.hash.slice(1));
        if (identifier) {
            settleOn(identifier);
        }
    }

    window.addEventListener('hashchange', settleOnTheFragment);
    settleOnTheFragment();
})();

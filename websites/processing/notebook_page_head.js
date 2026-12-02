// Claude Opus 5.5, effort 40.
/*
 * Sets the theme and the units a notebook page opens in, before the page paints.
 *
 * The theme is the one the reader chose last on a page of this kind, held in
 * `localStorage` under `pyncd-page-theme`, and otherwise the theme the system asks
 * for. The units are the ones chosen last, under `pyncd-page-units`, and otherwise the
 * decimal ones. A browser that blocks storage throws on the read, and the page then
 * opens in the system's theme and the decimal units. `notebook_page_controls.js`
 * writes both choices.
 */
'use strict';

(() => {
    const root = document.documentElement;
    let theme = null;
    let units = null;
    try {
        theme = window.localStorage.getItem('pyncd-page-theme');
        units = window.localStorage.getItem('pyncd-page-units');
    } catch (error) {
        theme = null;
    }
    if (theme !== 'light' && theme !== 'dark') {
        theme = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
    root.dataset.theme = theme;
    root.dataset.units = units === 'binary' ? 'binary' : 'decimal';
})();

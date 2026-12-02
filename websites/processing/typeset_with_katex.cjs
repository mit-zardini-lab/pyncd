// Claude Opus 5.5, effort 40.
/*
 * Typesets a list of equations with KaTeX and writes the HTML of each.
 *
 *     node typeset_with_katex.cjs <katex package directory>
 *
 * Standard input holds a JSON list of `{latex, display}`, and standard output receives
 * a JSON list of the same length holding `{html}` for an equation KaTeX typeset and
 * `{error}` for one it refused. The equations share one table of macros, and a
 * `\newcommand` is global, so a macro defined in one equation of a notebook is known
 * to every equation after it. `websites/processing/typeset_equations.py` runs it.
 */
'use strict';

const path = require('path');

const katex = require(path.join(process.argv[2], 'dist', 'katex.js'));
const sharedMacros = {};

function typeset({latex, display}) {
    try {
        return {
            html: katex.renderToString(latex, {
                displayMode: display,
                throwOnError: true,
                strict: 'ignore',
                globalGroup: true,
                macros: sharedMacros,
            }),
        };
    } catch (error) {
        return {error: String(error && error.message ? error.message : error)};
    }
}

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => {
    input += chunk;
});
process.stdin.on('end', () => {
    process.stdout.write(JSON.stringify(JSON.parse(input).map(typeset)));
});

# Claude Fable 5.2, effort low.
'''The named constants of Amazon Ergo, with the value each has in the reference.

`term_utilities.generate_config.NumericConfig.assign_values` matches a symbol by the
body of its name, so every constant has a body no axis uses. A constant written with a
subscript holds the subscript inside its body, because `fd.DynamicName.from_str` cuts a
name at its first underscore and would leave two constants with one body.

Every RMS normalisation of the model adds `rms_norm_eps` to the mean of the squares.
The router adds a number written in its code to the sum of the eight kept gates, and
multiplies the normalised gates by `moe_routed_scaling_factor`. The configuration sets
`global_attention_scale` to `null`, so the attention of the layers that read the whole
context multiplies its queries and keys by nothing, and the expression holds no symbol
for it.
'''
from __future__ import annotations

from dataclasses import dataclass

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Term as fd

from notebooks.sota.AmazonErgo.reference_links import (
    checkpoint_config_lines, modeling_lines)

ROTARY_BASE = nm.FreeNumeric.named('\\beta')
NORM_EPSILON = nm.FreeNumeric.named('\\varepsilon')
ROUTER_EPSILON = nm.FreeNumeric.named(fd.DynamicName('\\varepsilon_{\\mathrm{r}}'))
ROUTED_SCALE = nm.FreeNumeric.named('\\lambda')


@dataclass(frozen=True)
class ReleasedConstant:
    '''The value a named constant has in the reference, with the line that sets it.'''
    symbol: nm.FreeNumeric
    released_value: str
    meaning: str
    reference: cat.CodeReference


RELEASED_CONSTANTS: tuple[ReleasedConstant, ...] = (
    ReleasedConstant(
        symbol=ROTARY_BASE, released_value='10^{6}',
        meaning='the rotary base of the sliding window layers, `rope_theta`, which '
                'sets how slowly the slowest pair of channels turns',
        reference=checkpoint_config_lines(34)),
    ReleasedConstant(
        symbol=NORM_EPSILON, released_value='10^{-12}',
        meaning='the number added under the square root of every RMS normalisation, '
                '`rms_norm_eps`',
        reference=checkpoint_config_lines(33)),
    ReleasedConstant(
        symbol=ROUTER_EPSILON, released_value='10^{-20}',
        meaning='the number added to the sum of the eight kept gates before each '
                'gate is divided by that sum',
        reference=modeling_lines(404)),
    ReleasedConstant(
        symbol=ROUTED_SCALE, released_value='\\sqrt{8}',
        meaning='the factor `moe_routed_scaling_factor`, 2.8284271247461903 in the '
                'configuration, which multiplies every normalised gate',
        reference=checkpoint_config_lines(21)),
)

RELEASED_CONSTANTS_TABLE_HEADER: tuple[str, str] = (
    '| symbol | value in the reference | meaning | line |',
    '|---|---|---|---|')


def released_constant_row(constant: ReleasedConstant) -> str:
    '''One markdown table row for `constant`, with its symbol and value set as
    mathematics and its line as a link.'''
    reference = constant.reference
    return (f'| ${constant.symbol.to_latex()}$ | ${constant.released_value}$ | '
            f'{constant.meaning} | [{reference.label}]({reference.url}) |')


def released_constants_table() -> str:
    '''The markdown table of every named constant of the model, for a notebook cell.'''
    return '\n'.join((*RELEASED_CONSTANTS_TABLE_HEADER,
                      *map(released_constant_row, RELEASED_CONSTANTS)))

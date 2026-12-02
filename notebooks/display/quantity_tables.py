# Claude Opus 5.5 (1M context), effort 40.
'''A table of quantities written in two systems of prefixes, which a notebook displays
and a page exported by `websites/` lets the reader switch between.

A quantity is a numeric times a unit of `data_structure/UnitsOfMeasure.py`, such as
`nm.Integer(6_512_640) * BYTE`, or a bare count with no unit. Every quantity cell is
written twice. The decimal form is scientific notation in the reference unit, a mantissa
between one and ten times a power of ten, as `6.51 × 10⁶ B`, and a number below a
thousand is written as it is. The binary form divides by the largest power of 1024 the
number reaches, named by its binary prefix, as `6.21 MiB`. Each form is read from the
quantity through `nm.convert_to_unit` into the reference unit or into the unit scaled
by the prefix, so the units numerics carry the conversion.

`show_quantity_table` displays a MIME bundle with `text/markdown`, the decimal form,
for a notebook, and `application/vnd.pyncd.quantity-table+json`, both forms, for the
page. A row marked as the reference is the row of standard attention every table
compares against. `obsidian/05-backends/Exporting Notebooks as Websites.md` states how
the page draws the table.
'''
from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass

from IPython.display import display

import data_structure.Numeric as nm
import data_structure.UnitsOfMeasure as UnitsOfMeasure
import performance_modeling.morphism_work as morphism_work

QUANTITY_TABLE_MIME_TYPE = 'application/vnd.pyncd.quantity-table+json'
SUPERSCRIPT_DIGITS = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
BINARY_PREFIXES_FROM_THE_LARGEST = tuple(
    sorted(UnitsOfMeasure.BinaryPrefix, key=lambda prefix: -prefix.value[1]))


class PrefixSystem(enum.Enum):
    '''Powers of ten written as scientific notation, or powers of 1024 written with
    the prefixes Ki, Mi, Gi, Ti and Pi.'''
    DECIMAL = 'decimal'
    BINARY = 'binary'


@dataclass(frozen=True)
class TextCell:
    '''A cell of markdown, which may hold inline `$...$` mathematics and links.'''
    text: str


@dataclass(frozen=True)
class QuantityCell:
    '''A cell holding `quantity` written in `unit`, or a bare count where `unit` is
    `None`, with `significant_digits` digits in either form.'''
    quantity: nm.Numeric
    unit: nm.UnitOfMeasure | None
    significant_digits: int = 3


type TableCell = TextCell | QuantityCell


@dataclass(frozen=True)
class TableRow:
    cells: tuple[TableCell, ...]
    is_reference: bool = False


@dataclass(frozen=True)
class QuantityTable:
    '''A table with a title in title case, the labels of its columns, its rows and an
    optional sentence under it.'''
    title: str
    columns: tuple[str, ...]
    rows: tuple[TableRow, ...]
    caption: str | None = None


class RowHasTheWrongWidth(ValueError):
    '''A row whose number of cells differs from the number of columns.'''


def value_in(quantity: nm.Numeric, unit: nm.UnitOfMeasure | None) -> float:
    '''The number `quantity` is in `unit`, through the units numerics.'''
    measured = quantity if unit is None else nm.convert_to_unit(quantity, unit)
    return float(morphism_work.numeric_value(measured, {}))


def rounded(value: float, significant_digits: int) -> str:
    '''`value` to `significant_digits` significant digits, with no trailing zeros.'''
    if value == 0:
        return '0'
    text = f'{value:.{significant_digits}g}'
    if 'e' in text:
        text = f'{value:.{max(significant_digits - 1, 0)}f}'
    return text


def with_unit(number: str, symbol: str) -> str:
    return f'{number} {symbol}' if symbol else number


def decimal_text(cell: QuantityCell) -> str:
    '''Scientific notation in the reference unit, as `6.51 × 10⁶ B`.'''
    value = value_in(cell.quantity, cell.unit)
    symbol = '' if cell.unit is None else cell.unit.symbol
    if value == 0 or abs(value) < 1000:
        return with_unit(rounded(value, cell.significant_digits), symbol)
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10 ** exponent
    if round(mantissa, cell.significant_digits - 1) >= 10:
        exponent += 1
        mantissa = value / 10 ** exponent
    power = f'10{str(exponent).translate(SUPERSCRIPT_DIGITS)}'
    return with_unit(f'{rounded(mantissa, cell.significant_digits)} × {power}', symbol)


def binary_prefix_reached(value: float) -> UnitsOfMeasure.BinaryPrefix | None:
    for prefix in BINARY_PREFIXES_FROM_THE_LARGEST:
        if abs(value) >= 2 ** prefix.value[1]:
            return prefix
    return None


def binary_text(cell: QuantityCell) -> str:
    '''The number divided by the largest power of 1024 it reaches, named by the binary
    prefix, as `6.21 MiB` or `4 Ki` for a count.'''
    value = value_in(cell.quantity, cell.unit)
    prefix = binary_prefix_reached(value)
    if prefix is None:
        symbol = '' if cell.unit is None else cell.unit.symbol
        return with_unit(rounded(value, cell.significant_digits), symbol)
    if cell.unit is None:
        scaled = value / 2 ** prefix.value[1]
        return with_unit(rounded(scaled, cell.significant_digits), prefix.symbol())
    scaled_unit = UnitsOfMeasure.prefixed(cell.unit, prefix)
    return with_unit(rounded(value_in(cell.quantity, scaled_unit),
                             cell.significant_digits), scaled_unit.symbol)


def cell_text(cell: TableCell, system: PrefixSystem) -> str:
    match cell:
        case TextCell(text=text):
            return text
        case QuantityCell() if system is PrefixSystem.DECIMAL:
            return decimal_text(cell)
    return binary_text(cell)


def check_the_widths(table: QuantityTable) -> None:
    for index, row in enumerate(table.rows):
        if len(row.cells) != len(table.columns):
            raise RowHasTheWrongWidth(
                f'row {index} of {table.title!r} has {len(row.cells)} cells for '
                f'{len(table.columns)} columns')


def markdown_of(table: QuantityTable, system: PrefixSystem) -> str:
    '''The table as markdown, its title in bold above it and the reference row marked
    with a dagger.'''
    check_the_widths(table)
    lines = [f'**{table.title}**', '',
             '| ' + ' | '.join(table.columns) + ' |',
             '|' + '---|' * len(table.columns)]
    for row in table.rows:
        texts = [cell_text(cell, system) for cell in row.cells]
        if row.is_reference:
            texts[0] = f'{texts[0]} †'
        lines.append('| ' + ' | '.join(texts) + ' |')
    if table.caption:
        lines += ['', table.caption]
    return '\n'.join(lines)


def cell_record(cell: TableCell) -> dict[str, str]:
    match cell:
        case TextCell(text=text):
            return {'text': text}
    return {'decimal': decimal_text(cell), 'binary': binary_text(cell)}


def table_record(table: QuantityTable) -> dict[str, object]:
    '''The element `websites/` reads: the title, the caption, the column labels, and
    every cell in its text or in both forms.'''
    check_the_widths(table)
    return {'title': table.title, 'caption': table.caption,
            'columns': list(table.columns),
            'rows': [{'cells': [cell_record(cell) for cell in row.cells],
                      'is_reference': row.is_reference} for row in table.rows]}


def show_quantity_table(table: QuantityTable) -> None:
    display({'text/markdown': markdown_of(table, PrefixSystem.DECIMAL),
             QUANTITY_TABLE_MIME_TYPE: table_record(table)}, raw=True)


def quantities(values: Sequence[int | float], unit: nm.UnitOfMeasure | None
               ) -> tuple[QuantityCell, ...]:
    '''One cell per value, each the value times `unit`.'''
    return tuple(QuantityCell(quantity=numeric_of(value) * unit if unit is not None
                              else numeric_of(value), unit=unit) for value in values)


def numeric_of(value: int | float) -> nm.Numeric:
    if isinstance(value, int) or float(value).is_integer():
        return nm.Integer(int(value))
    numerator, denominator = float(value).as_integer_ratio()
    return nm.Integer(numerator) / nm.Integer(denominator)

# Claude Fable 5.2, effort low.
'''The two attention modes of Amazon Ergo, full attention and sliding window attention.

`ErgoConfig.__post_init__` names layer `i` `full_attention` where `i + 1` is a multiple
of `global_attention_every_n_layers`, 4, and `sliding_attention` otherwise. The two
modes differ in two ways:

    full attention      every token at or before the query, and no rotary embedding,
                        so the layer reads no position
    sliding window      the 512 tokens ending at the query, with the normalised
                        queries and keys turned by the rotary embedding

Both modes hold the same numbers of heads and the same head size. Each mode reads the
normalised hidden state and returns the output of the attention on the hidden size,
and each is one box.

    FULL        full attention, the box `Full`
    WINDOW      sliding window attention, the box `SWA`
'''
from __future__ import annotations

import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat

from notebooks.sota.DeepSeekV41Flash.construction_idioms import boxed, route
from notebooks.sota.AmazonErgo.declared_axes import STATE, a, h
from notebooks.sota.AmazonErgo.grouped_query_attention import (
    BACK_VIEW_NAME, CORE, OUTPUT_REFERENCES, READ_BACK, READ_REFERENCES, READ_WINDOW,
    WINDOW_CORE, WINDOW_VIEW_NAME, keys, output_projection, queries, read_through,
    turned_keys, turned_queries, values)
from notebooks.sota.AmazonErgo.reference_links import (
    checkpoint_config_lines, configuration_lines, modeling_lines)
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

FULL_BOX = 'Full'
WINDOW_BOX = 'SWA'
FULL_COLOUR = '#C5BEDF'
WINDOW_COLOUR = '#B8D8CE'

MODE_REFERENCES = (modeling_lines(194, 272), configuration_lines(100, 105),
                   configuration_lines(113, 118), checkpoint_config_lines(8),
                   checkpoint_config_lines(13), *OUTPUT_REFERENCES)


def full_attention() -> cat.Block:
    '''Every query head attends to every token at or before its query.'''
    return cat.Block.template(
        route((0, 0, 0), (STATE,))
        @ (queries()
           * (keys() @ read_through(READ_BACK, BACK_VIEW_NAME, (h, a)))
           * (values() @ read_through(READ_BACK, BACK_VIEW_NAME, (h, a))))
        @ CORE.candidate
        @ output_projection(),
        title=text.FULL_TITLE, fill_color=FULL_COLOUR,
        description=text.FULL_ATTENTION_DESCRIPTION,
        references=(*MODE_REFERENCES, *READ_REFERENCES))


def sliding_window_attention() -> cat.Block:
    '''Every query head attends to the 512 tokens ending at its query.'''
    return cat.Block.template(
        route((0, 0, 0), (STATE,))
        @ (turned_queries()
           * (turned_keys() @ read_through(READ_WINDOW, WINDOW_VIEW_NAME, (h, a)))
           * (values() @ read_through(READ_WINDOW, WINDOW_VIEW_NAME, (h, a))))
        @ WINDOW_CORE.candidate
        @ output_projection(),
        title=text.WINDOW_TITLE, fill_color=WINDOW_COLOUR,
        description=text.WINDOW_ATTENTION_DESCRIPTION,
        references=(*MODE_REFERENCES, *READ_REFERENCES))


FULL = boxed(full_attention(), FULL_BOX)
WINDOW = boxed(sliding_window_attention(), WINDOW_BOX)

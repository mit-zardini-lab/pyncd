# Claude Opus 5.5 (1M context), effort 40.
'''The axes `SurveyingLinearAttention.ipynb` and its validator build every form over.

The tokens `x`, the heads `h`, the key channels `k` and the value channels `d` are the
axes of a recurrence over a whole sequence. The slots `w` read every earlier token, and
the key tokens `s` stand for the tokens of the keys of attention with no mask. A pass of
generation runs over the new tokens of `causal_linear_attention`, with its slots and its
kept token, so the pass of 2020 written by hand there and the passes built here share
their axes. A sequence divided into chunks has `|c|` chunks of `|x_new|` tokens.
'''
from __future__ import annotations

import data_structure.Category as cat
import data_structure.Term as fd
import linear_attention.algebra.loop_the_pass_over_chunks as loop_the_pass_over_chunks
from linear_attention.algebra.recurrence_variants import RecurrenceAxes

import notebooks.caching.linear_attention.causal_linear_attention \
    as causal_linear_attention

tokens = cat.RawAxis.named('x')
heads = cat.RawAxis.named('h')
key_channels = cat.RawAxis.named('k')
value_channels = cat.RawAxis.named('d')
slots = fd.DynamicName('w').capture(cat.RawAxis(_size=tokens.local_size()))
key_tokens = fd.DynamicName('s').capture(cat.RawAxis(_size=tokens.local_size()))
new_tokens = causal_linear_attention.new_tokens
new_slots = causal_linear_attention.new_slots
kept_token = causal_linear_attention.kept_token
chunks = cat.RawAxis.named('c')
chunked_tokens = loop_the_pass_over_chunks.tokens_divided_into_chunks(
    chunks, new_tokens, 'x')

AXES = RecurrenceAxes(tokens=tokens, heads=heads, key_channels=key_channels,
                      value_channels=value_channels)
PASS_AXES = AXES.over_other_tokens(new_tokens)
SMALL_SIZES = {'x': 10, 'h': 2, 'k': 3, 'd': 4}
TWELVE_TOKENS = {'x': 12, 'h': 2, 'k': 3, 'd': 4}
NEW_TOKENS_NAME = 'xnew'
CHUNK_COUNT_NAME = 'c'

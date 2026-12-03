# Claude Fable 5.2, effort low.
'''The axes and the arrays of Amazon Ergo.

Every structural axis is declared once here and passed to the constructions that need
it, because an axis is identified by its uid rather than by its name. No size read from
the configuration appears in an expression. Each axis carries a free symbol, and
`whole_model.RELEASED_SIZES` binds the symbols by the body of their names. A size fixed
by another is written from it:

    a = 2 t         the channels of a query head, a key head or a value head, 128, as
                    64 pairs, each pair two adjacent channels
    r = x           the distances a query counts back over, one per token

The axes stand for the sizes named in the configuration of the checkpoint: `m` is
`hidden_size`, `h` is `num_key_value_heads`, `g` is `num_attention_heads` divided by
`num_key_value_heads`, `a` is `head_dim`, `w` is `local_attention_window`, `e` is
`num_experts`, `f` is `moe_intermediate_size`, `s` is `shared_intermediate_size`,
`d` is `first_dense_intermediate_size`, `k` is `num_experts_per_tok`, `v` is
`vocab_size`, and `t` is half of `head_dim`.

The reference numbers its 64 query heads so that heads `8 i_h` to `8 i_h + 7` read
key-value head `i_h`, which is the pairing made by `repeat_kv`. The queries are written
over `(h, g)`, head `i_g` of group `i_h`, per the ruling on groupings in
`obsidian/06-practice/Representing Models.md`.
'''
from __future__ import annotations

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Term as fd

from notebooks.sota.DeepSeekV41Flash.declared_axes import selection_count

R = cat.Reals()

x = cat.RawAxis.named('x', code_form='tokens')
m = cat.RawAxis.named('m', code_form='hidden_size')
h = cat.RawAxis.named('h', code_form='key_value_heads')
g = cat.RawAxis.named('g', code_form='query_heads_per_key_value_head')
t = cat.RawAxis.named('t', code_form='rotary_pairs')
a = fd.DynamicName('a', code_form='head_size').capture(
    cat.RawAxis(_size=nm.Integer(2) * t.local_size()))
w = cat.RawAxis.named('w', code_form='window_slots')
r = fd.DynamicName('r', code_form='distances').capture(
    cat.RawAxis(_size=x.local_size()))
e = cat.RawAxis.named('e', code_form='experts')
f = cat.RawAxis.named('f', code_form='expert_size')
s = cat.RawAxis.named('s', code_form='shared_expert_size')
d = cat.RawAxis.named('d', code_form='dense_size')

selected_experts = selection_count('k', 'selected_experts_size')

vocab = fd.DynamicName(
    'v', settings=fd.DynamicNameSettings(overline=True), code_form='vocabulary')

STATE = cat.Array(R, (x, m))
TOKEN_STATE = cat.Array(R, (m,))
QUERIES = cat.Array(R, (x, h, g, a))

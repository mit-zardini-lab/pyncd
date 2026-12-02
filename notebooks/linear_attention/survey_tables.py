# Claude Opus 5.5 (1M context), effort 40.
'''The tables of `SurveyingLinearAttention.ipynb`, each a
`quantity_tables.QuantityTable` whose quantities carry their units and whose first row
is standard attention, against which the other rows are read.'''
from __future__ import annotations

import data_structure.UnitsOfMeasure as UnitsOfMeasure

import notebooks.display.quantity_tables as quantity_tables
import notebooks.linear_attention.released_hybrid_models as released_hybrid_models
import notebooks.linear_attention.survey_quantities as survey_quantities
from notebooks.display.quantity_tables import QuantityTable, TableRow, TextCell

BYTE = UnitsOfMeasure.BYTE
OPERATION = UnitsOfMeasure.OPERATION
UNMASKED_TOKEN_COUNTS = (128, 4096, 65536)
KIMI_K3_TOKEN_COUNTS = (1024, 32768, 131072, 1048576)
ONE_MEBI_TOKENS = 2 ** 20


def tokens_label(count: int) -> str:
    return f'{count:,} tokens'


def unmasked_operations_table() -> QuantityTable:
    counts = {count: survey_quantities.unmasked_operations(count)
              for count in UNMASKED_TOKEN_COUNTS}
    rows = tuple(
        TableRow(cells=(TextCell(form.value), *quantity_tables.quantities(
                     [counts[count][form] for count in UNMASKED_TOKEN_COUNTS],
                     OPERATION)),
                 is_reference=form is survey_quantities.UnmaskedForm.SOFTMAX)
        for form in survey_quantities.UnmaskedForm)
    return QuantityTable(
        title='Operations of Attention over Every Pair of Tokens',
        columns=('form', *map(tokens_label, UNMASKED_TOKEN_COUNTS)), rows=rows,
        caption=('One layer of 96 heads of 128 key channels and 128 value channels, '
                 'with no mask. From 129 tokens, `absorb_linear_maps` chooses the '
                 'order that multiplies the keys by the values first.'))


def kimi_k3_layer_table() -> QuantityTable:
    layer = survey_quantities.kimi_k3_layer_bytes()
    counts = (KIMI_K3_TOKEN_COUNTS[0], layer.latent_keeps_more_from(),
              *KIMI_K3_TOKEN_COUNTS[1:])
    return QuantityTable(
        title='Bytes Kept between Passes by One Layer of Kimi K3',
        columns=('layer', *map(tokens_label, counts)),
        rows=(
            TableRow(cells=(TextCell('multi-head attention, 96 heads of 128'),
                            *quantity_tables.quantities(
                                [layer.multi_head_per_token * count
                                 for count in counts],
                                BYTE)), is_reference=True),
            TableRow(cells=(TextCell('latent attention, a latent of 576'),
                            *quantity_tables.quantities(
                                [layer.latent_per_token * count for count in counts],
                                BYTE))),
            TableRow(cells=(TextCell('delta attention, a state of $96 \\times 128 '
                                     '\\times 128$'),
                            *quantity_tables.quantities(
                                [layer.delta_layer] * len(counts), BYTE)))),
        caption=('vLLM holds the state of delta attention in FP32. It holds the inputs '
                 'of the short convolutions, the latent, and the keys and the values '
                 'in BF16.'))


def form_cost_table(token_count: int) -> QuantityTable:
    costs = survey_quantities.form_costs(token_count)
    rows = []
    for label, cost in costs.items():
        operations_per_step = cost.total_operations() // cost.sequential_steps
        rows.append(TableRow(
            cells=(TextCell(label),
                   *quantity_tables.quantities(
                       [cost.matrix_operations, cost.scalar_operations], OPERATION),
                   *quantity_tables.quantities([cost.sequential_steps], None),
                   *quantity_tables.quantities([operations_per_step], OPERATION)),
            is_reference=label == survey_quantities.SOFTMAX_ATTENTION))
    return QuantityTable(
        title=(f'Operations and Steps in Sequence of One Layer at {token_count:,} '
               'Tokens'),
        columns=('form', 'tensor-core operations', 'scalar operations',
                 'steps in sequence', 'operations per step'),
        rows=tuple(rows),
        caption=('The forms below the first are gated linear attention, with 96 heads '
                 'of 128 key channels and 128 value channels.'))


def bytes_or_none(count: int) -> quantity_tables.TableCell:
    return (TextCell('none') if count == 0
            else quantity_tables.quantities([count], BYTE)[0])


def released_models_table() -> QuantityTable:
    rows = []
    for model in released_hybrid_models.RELEASED_MODELS:
        ratio = f'{model.linear_layers} : {model.softmax_layers}'
        every_layer_softmax = (
            model.bytes_kept_with_every_layer_softmax(ONE_MEBI_TOKENS)
            if model.softmax_layers else 0)
        rows.append(TableRow(
            cells=(TextCell(f'[{model.name}]({model.configuration})'),
                   TextCell(model.release), TextCell(model.linear_mechanism),
                   TextCell(ratio),
                   bytes_or_none(model.bytes_of_one_linear_layer()),
                   bytes_or_none(model.softmax_bytes_per_token),
                   bytes_or_none(model.bytes_kept(ONE_MEBI_TOKENS)),
                   bytes_or_none(every_layer_softmax)),
            is_reference=model.is_reference))
    return QuantityTable(
        title='Bytes Kept between Passes by One Sequence of a Released Model',
        columns=('model', 'release', 'linear attention layer', 'linear : softmax',
                 'one linear attention layer', 'one softmax attention layer per token',
                 'one sequence of $2^{20}$ tokens', 'with every layer softmax'),
        rows=tuple(rows),
        caption=('MiniMax-M2 uses softmax attention at every layer. MiniMax-M2 reads '
                 'at most 196,608 tokens and Granite 4.0-H-Small at most 131,072. '
                 'Their bytes at $2^{20}$ tokens are computed from the sizes of their '
                 'layers, at a length longer than either model reads.'))


MECHANISM_ROWS: tuple[tuple[str, ...], ...] = (
    ('Softmax attention, Vaswani et al.', '2017-06',
     'no state; the cache holds every key and value',
     '$k$ and $v$ appended to the cache', 'every token at once',
     'MiniMax-M2, and the softmax attention layers of every hybrid'),
    ('Linear attention, Katharopoulos et al.', '2020-06', 'identity',
     '$\\phi(k)\\, v^{\\top}$, with a running normaliser', 'token by token',
     'research models'),
    ('Performer', '2020-09', 'identity', 'positive random features of $k$',
     'token by token', 'research models'),
    ('Delta rule, Schlag et al.', '2021-02', '$I - \\beta k k^{\\top}$',
     '$\\beta k\\, v^{\\top}$', 'token by token', 'research models'),
    ('FLASH, Hua et al.', '2022-02', 'identity across chunks', 'sum over a chunk',
     'chunks of 256', 'research models'),
    ('Retention', '2023-07', '$\\gamma_h$, fixed per head', '$k\\, v^{\\top}$',
     'chunks', 'research models'),
    ('Lightning attention', '2023-07', '$\\lambda_h$, fixed per head and layer',
     '$k\\, v^{\\top}$', 'blocks of 256', 'MiniMax-Text-01, MiniMax-M1'),
    ('Gated linear attention', '2023-12', '$\\mathrm{diag}(\\alpha)$ per key channel',
     '$k\\, v^{\\top}$', 'chunks, with the decay split', 'research models'),
    ('Mamba-2', '2024-05', '$a$ per head', '$\\Delta\\, B\\, x^{\\top}$', 'chunks',
     'Nemotron 3, Granite 4.0-H'),
    ('DeltaNet, Yang et al.', '2024-06', '$I - \\beta k k^{\\top}$',
     '$\\beta k\\, v^{\\top}$', 'chunks, UT transform', 'research models'),
    ('Gated DeltaNet', '2024-12', '$\\alpha (I - \\beta k k^{\\top})$',
     '$\\beta k\\, v^{\\top}$', 'chunks, UT transform', 'Qwen3-Next, Qwen3.5, Qwen3.8'),
    ('RWKV-7', '2025-03',
     '$\\mathrm{diag}(w) - \\hat\\kappa^{\\top}(a \\odot \\hat\\kappa)$',
     '$v^{\\top} \\tilde k$', 'chunks', 'RWKV-7 G1'),
    ('Kimi Delta Attention', '2025-10',
     '$(I - \\beta k k^{\\top})\\, \\mathrm{diag}(\\alpha)$',
     '$\\beta k\\, v^{\\top}$', 'chunks, UT transform', 'Kimi Linear, Kimi K3'),
    ('Gated DeltaNet-2', '2026-05',
     '$(I - k\\, (b \\odot k)^{\\top})\\, \\mathrm{diag}(\\alpha)$',
     '$k\\, (w \\odot v)^{\\top}$', 'chunks', 'none verified'),
)


def mechanisms_table() -> QuantityTable:
    return QuantityTable(
        title='Mechanisms of Linear Attention beside Softmax Attention',
        columns=('mechanism', 'first version', 'transition of the state', 'write',
                 'trained in', 'models read for this survey'),
        rows=tuple(TableRow(cells=tuple(TextCell(text) for text in row),
                            is_reference=index == 0)
                   for index, row in enumerate(MECHANISM_ROWS)),
        caption=('The dates are those of the first version of each paper on arXiv. '
                 '`obsidian/06-practice/research/linear-attention-lineage.md` cites '
                 'every row against the reference code, pinned to a commit.'))

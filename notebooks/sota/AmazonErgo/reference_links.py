# Claude Fable 5.2, effort low.
'''The pinned links into the reference implementation of Amazon Ergo that the blocks
carry.

The checkpoint `Amazon-FMR/Ergo` ships no modelling code. Its `config.json` names the
architecture `ErgoForCausalLM`, which the Hugging Face `transformers` library holds
under `src/transformers/models/ergo/`, added by the pull request 51575. The model was
read at the commit `b5345886ab5a` of `huggingface/transformers`, which is the commit
that added it, on 2026-12-02. The attention masks, the cache and the activation are
read from the same commit. The checkpoint was read at the commit `746d7568105a` on
Hugging Face on the same date. `Amazon-FMR/Ergo` holds the MXFP4 weights, and
`Amazon-FMR/Ergo-mxfp8` and `Amazon-FMR/Ergo-bf16` hold the same model in two other
number formats. `Amazon-FMR/Ergo-bf16` was read at the commit `173c7520f36a` on
2026-12-03, for the quantised form of `quantised_whole_model`. `Amazon-FMR/Ergo-mxfp8`
was read at the commit `b6194d88041d` on the same date, for the quantisation levels of
`released_quantisation_levels`. The model card names SGLang and vLLM as the runtimes
of the MXFP4 and MXFP8 checkpoints. The page of the model in the cookbook of SGLang
was read at the commit `ae39f65932c2` of `sgl-project/sglang` on 2026-12-03. The main
branch of that repository held no modelling code for the model on that date, and the
cookbook says that the code is in the container image `lmsysorg/sglang:ergo`. The
recipe of the model in vLLM was read at the commit `d98eaeac8a03` of
`vllm-project/vllm` on the same date, and the main branch of that repository held no
modelling code for the model either. Both name DeepGEMM as the kernel of the routed
experts in most of their settings. `deepseek-ai/DeepGEMM` was read at the commit
`09e7d8e7edfb` on the same date. Its public code holds no kernel for the activation
and the per-expert normalisation of this model, and each runtime builds its own.

Every link is pinned to one of those seven commits, so a line number stays valid after
the repositories move on. `term_utilities.code_references.pinned_link` writes the
links, and each block of the model carries the links of its own mechanism in its
aesthetics.
'''
from __future__ import annotations

import data_structure.Category as cat
from term_utilities.code_references import pinned_link
from websocket_transfer.auxiliary_information import OperatorRole

CHECKPOINT_REPOSITORY = 'Amazon-FMR/Ergo'
CHECKPOINT_COMMIT = '746d7568105afa62f08e88f7632cef007897e1be'
TRANSFORMERS_REPOSITORY = 'huggingface/transformers'
TRANSFORMERS_COMMIT = 'b5345886ab5aeb7e58397a928ca225633a2f4b0c'
READ_ON = '2026-12-02'
CHECKPOINT_URL = (
    f'https://huggingface.co/{CHECKPOINT_REPOSITORY}/blob/{CHECKPOINT_COMMIT}/')
BF16_CHECKPOINT_REPOSITORY = 'Amazon-FMR/Ergo-bf16'
BF16_CHECKPOINT_COMMIT = '173c7520f36aca27fd694aeb5835c42b1a182827'
BF16_CHECKPOINT_READ_ON = '2026-12-03'
BF16_CHECKPOINT_URL = (
    f'https://huggingface.co/{BF16_CHECKPOINT_REPOSITORY}/blob/'
    f'{BF16_CHECKPOINT_COMMIT}/')
MXFP8_CHECKPOINT_REPOSITORY = 'Amazon-FMR/Ergo-mxfp8'
MXFP8_CHECKPOINT_COMMIT = 'b6194d88041d5270a533cafe46c3855cdc378edb'
MXFP8_CHECKPOINT_READ_ON = '2026-12-03'
MXFP8_CHECKPOINT_URL = (
    f'https://huggingface.co/{MXFP8_CHECKPOINT_REPOSITORY}/blob/'
    f'{MXFP8_CHECKPOINT_COMMIT}/')
SGLANG_REPOSITORY = 'sgl-project/sglang'
SGLANG_COMMIT = 'ae39f65932c26e5befab78be2cdc8b28239c18d9'
SGLANG_READ_ON = '2026-12-03'
SGLANG_URL = f'https://github.com/{SGLANG_REPOSITORY}/blob/{SGLANG_COMMIT}/'
SGLANG_COOKBOOK_FILE = 'docs/cookbook/autoregressive/Amazon/Ergo.mdx'
VLLM_REPOSITORY = 'vllm-project/vllm'
VLLM_COMMIT = 'd98eaeac8a03e3e65c104a96ac6f4c74bfddc8bc'
VLLM_READ_ON = '2026-12-03'
VLLM_URL = f'https://github.com/{VLLM_REPOSITORY}/blob/{VLLM_COMMIT}/'
VLLM_RECIPE_FILE = 'recipes/models/Amazon-FMR/Ergo.yaml'
DEEPGEMM_REPOSITORY = 'deepseek-ai/DeepGEMM'
DEEPGEMM_COMMIT = '09e7d8e7edfb12b84042526bff814844b2c1dbbf'
DEEPGEMM_READ_ON = '2026-12-03'
DEEPGEMM_URL = f'https://github.com/{DEEPGEMM_REPOSITORY}/blob/{DEEPGEMM_COMMIT}/'
DOCUMENTATION_FILE = 'docs/source/en/model_doc/ergo.md'
TRANSFORMERS_URL = (
    f'https://github.com/{TRANSFORMERS_REPOSITORY}/blob/{TRANSFORMERS_COMMIT}/')
LIBRARY_FOLDER = 'src/transformers/'
MODEL_FOLDER = 'models/ergo/'
MODELING_FILE = 'modeling_ergo.py'
CONFIGURATION_FILE = 'configuration_ergo.py'


def line_label(file: str, line: int, end_line: int | None) -> str:
    '''The file name and its lines, which is the label a link carries.'''
    lines = (f'L{line}' if end_line is None or end_line == line
             else f'L{line}-L{end_line}')
    return f'{file} {lines}'


def library_lines(
    path: str, line: int, end_line: int | None = None,
) -> cat.CodeReference:
    '''A file under `src/transformers/` at the pinned commit.'''
    file = path.rsplit('/', 1)[-1]
    return pinned_link(TRANSFORMERS_URL, LIBRARY_FOLDER + path, line, end_line,
                       label=line_label(file, line, end_line))


def modeling_lines(line: int, end_line: int | None = None) -> cat.CodeReference:
    '''`modeling_ergo.py` of `transformers` at the pinned commit.'''
    return library_lines(MODEL_FOLDER + MODELING_FILE, line, end_line)


def configuration_lines(line: int, end_line: int | None = None) -> cat.CodeReference:
    '''`configuration_ergo.py` of `transformers` at the pinned commit.'''
    return library_lines(MODEL_FOLDER + CONFIGURATION_FILE, line, end_line)


def checkpoint_config_lines(
    line: int, end_line: int | None = None,
) -> cat.CodeReference:
    '''The `config.json` of the checkpoint at the pinned commit.'''
    return pinned_link(CHECKPOINT_URL, 'config.json', line, end_line)


def bf16_checkpoint_lines(
    path: str, line: int | None = None, end_line: int | None = None,
) -> cat.CodeReference:
    '''A file of the checkpoint `Amazon-FMR/Ergo-bf16` at its pinned commit.'''
    return pinned_link(BF16_CHECKPOINT_URL, path, line, end_line,
                       label=f'Ergo-bf16 {path}' if line is None
                       else line_label(f'Ergo-bf16 {path}', line, end_line))


def checkpoint_lines(
    path: str, line: int | None = None, end_line: int | None = None,
) -> cat.CodeReference:
    '''A file of the checkpoint `Amazon-FMR/Ergo`, which holds the MXFP4 weights, at
    its pinned commit.'''
    return pinned_link(CHECKPOINT_URL, path, line, end_line,
                       label=f'Ergo {path}' if line is None
                       else line_label(f'Ergo {path}', line, end_line))


def mxfp8_checkpoint_lines(
    path: str, line: int | None = None, end_line: int | None = None,
) -> cat.CodeReference:
    '''A file of the checkpoint `Amazon-FMR/Ergo-mxfp8` at its pinned commit.'''
    return pinned_link(MXFP8_CHECKPOINT_URL, path, line, end_line,
                       label=f'Ergo-mxfp8 {path}' if line is None
                       else line_label(f'Ergo-mxfp8 {path}', line, end_line))


def sglang_cookbook_lines(
    line: int, end_line: int | None = None,
) -> cat.CodeReference:
    '''The page of the model in the cookbook of SGLang at its pinned commit.'''
    return pinned_link(SGLANG_URL, SGLANG_COOKBOOK_FILE, line, end_line,
                       label=line_label('SGLang Ergo.mdx', line, end_line))


def vllm_recipe_lines(line: int, end_line: int | None = None) -> cat.CodeReference:
    '''The recipe of the model in vLLM at its pinned commit.'''
    return pinned_link(VLLM_URL, VLLM_RECIPE_FILE, line, end_line,
                       label=line_label('vLLM Ergo.yaml', line, end_line))


def deepgemm_lines(
    path: str, line: int, end_line: int | None = None,
) -> cat.CodeReference:
    '''A file of DeepGEMM at its pinned commit.'''
    file = path.rsplit('/', 1)[-1]
    return pinned_link(DEEPGEMM_URL, path, line, end_line,
                       label=line_label(f'DeepGEMM {file}', line, end_line))


def documentation_lines(line: int, end_line: int | None = None) -> cat.CodeReference:
    '''The page of the model in the documentation of `transformers`, at the pinned
    commit.'''
    return pinned_link(TRANSFORMERS_URL, DOCUMENTATION_FILE, line, end_line,
                       label=line_label('model_doc/ergo.md', line, end_line))


def declared_at(role: str, line: int, end_line: int | None = None) -> OperatorRole:
    '''The role of a weight with the line of `modeling_ergo.py` that declares it.'''
    return OperatorRole(role=role, references=(modeling_lines(line, end_line),))


SLIDING_WINDOW_MASK_REFERENCES: tuple[cat.CodeReference, ...] = (
    library_lines('masking_utils.py', 74, 78),
    library_lines('masking_utils.py', 90, 99),
    library_lines('masking_utils.py', 132, 136),
    library_lines('masking_utils.py', 1210, 1215))
'''The causal mask, the window laid over it, which keeps key `k` for query `q` where
`k > q - sliding_window`, the two joined, and the lines reading the size of the window
from the configuration.'''

SLIDING_WINDOW_CACHE_REFERENCES: tuple[cat.CodeReference, ...] = (
    library_lines('cache_utils.py', 196, 247),
    library_lines('cache_utils.py', 1527),
    library_lines('cache_utils.py', 2050, 2053))
'''The cache layer of a sliding window, which keeps the last `sliding_window - 1`
tokens, the line that maps the layer type `sliding_attention` to that cache layer, and
the lines that pass it the size of the window.'''

RELU_SQUARED_REFERENCES: tuple[cat.CodeReference, ...] = (
    library_lines('activations.py', 206, 214),
    library_lines('activations.py', 340))
'''The activation `relu2`, which squares the rectified input.'''

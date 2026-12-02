# Claude Opus 5.5 (1M context), effort 40.
'''The released models that mix linear attention or state-space layers with softmax
attention, with the sizes that decide what one sequence keeps between passes.

Every size was read from the configuration of the checkpoint at the commit its link
pins, on 2026-10-08, and `obsidian/06-practice/research/linear-attention-models.md`
gives the line of each. The widths follow vLLM at the commit
`81198e97ba7eee2a22540caaa756b7fdddcb4d93`: a softmax cache in BF16, a recurrent state
in the width the configuration declares, FP32 for a state vLLM holds in FP32 unless told
otherwise, and the last `kernel - 1` inputs of each short convolution in BF16.
MiniMax-M1 holds its state in FP32 in its reference code. MiniMax-M2 uses softmax
attention at every layer and is the reference row.
'''
from __future__ import annotations

import math
from dataclasses import dataclass

HUGGING_FACE = 'https://huggingface.co/'
BF16_BYTES = 2
FP32_BYTES = 4


@dataclass(frozen=True)
class ReleasedModel:
    '''A model, its release month, the link to the lines of its configuration, the
    mechanism of its linear layers, the count of each kind of layer, the shape and
    width of the state of one linear layer, the entries of the inputs one linear layer
    carries for its short convolutions, and the bytes one softmax layer caches per
    token.'''
    name: str
    release: str
    configuration: str
    linear_mechanism: str
    linear_layers: int
    softmax_layers: int
    state_shape: tuple[int, ...]
    state_bytes_per_entry: int
    carried_input_entries: int
    softmax_bytes_per_token: int
    is_reference: bool = False

    def bytes_of_one_linear_layer(self) -> int:
        return (math.prod(self.state_shape) * self.state_bytes_per_entry
                + self.carried_input_entries * BF16_BYTES)

    def bytes_kept(self, token_count: int) -> int:
        '''The bytes one sequence of `token_count` tokens keeps between passes.'''
        return (self.softmax_layers * self.softmax_bytes_per_token * token_count
                + self.linear_layers * self.bytes_of_one_linear_layer())

    def bytes_kept_with_every_layer_softmax(self, token_count: int) -> int:
        return ((self.linear_layers + self.softmax_layers)
                * self.softmax_bytes_per_token * token_count)


def configuration_link(repository: str, commit: str, lines: str) -> str:
    return f'{HUGGING_FACE}{repository}/blob/{commit}/config.json#{lines}'


def key_value_bytes(key_value_heads: int, head_width: int) -> int:
    '''The bytes one softmax layer caches per token: a key and a value per head.'''
    return 2 * key_value_heads * head_width * BF16_BYTES


def convolution_inputs(channels: int) -> int:
    '''The inputs a short convolution of four taps carries between passes.'''
    return 3 * channels


RELEASED_MODELS: tuple[ReleasedModel, ...] = (
    ReleasedModel(
        name='MiniMax-M2', release='2025-10',
        configuration=configuration_link(
            'MiniMaxAI/MiniMax-M2', '757303d492a50514c312788b5247a4f696a4c6a3',
            'L6-L91'),
        linear_mechanism='none', linear_layers=0, softmax_layers=62, state_shape=(0,),
        state_bytes_per_entry=FP32_BYTES, carried_input_entries=0,
        softmax_bytes_per_token=key_value_bytes(8, 128), is_reference=True),
    ReleasedModel(
        name='Qwen3-Next-80B-A3B', release='2025-09',
        configuration=configuration_link(
            'Qwen/Qwen3-Next-80B-A3B-Instruct',
            '9c7f2fbe84465e40164a94cc16cd30b6999b0cc7', 'L9-L29'),
        linear_mechanism='Gated DeltaNet', linear_layers=36, softmax_layers=12,
        state_shape=(32, 128, 128), state_bytes_per_entry=BF16_BYTES,
        carried_input_entries=convolution_inputs(8192),
        softmax_bytes_per_token=key_value_bytes(2, 256)),
    ReleasedModel(
        name='Qwen3.5-397B-A17B', release='2026-02',
        configuration=configuration_link(
            'Qwen/Qwen3.5-397B-A17B', '8472618112abcbd45acbcdc58436aff4233c23f7',
            'L13-L101'),
        linear_mechanism='Gated DeltaNet', linear_layers=45, softmax_layers=15,
        state_shape=(64, 128, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=convolution_inputs(12288),
        softmax_bytes_per_token=key_value_bytes(2, 256)),
    ReleasedModel(
        name='Qwen3.8-2.4T-A95B', release='2026-08',
        configuration=configuration_link(
            'Qwen/Qwen3.8-2.4T-A95B', '207bd685a7e3696cfaff12ded7c6a7ea0f88c996',
            'L110-L125'),
        linear_mechanism='Gated DeltaNet', linear_layers=69, softmax_layers=23,
        state_shape=(128, 128, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=convolution_inputs(20480),
        softmax_bytes_per_token=key_value_bytes(4, 256)),
    ReleasedModel(
        name='MiniMax-M1', release='2025-06',
        configuration=configuration_link(
            'MiniMaxAI/MiniMax-M1-80k', '8d1494b1a260e22040d5b9b2eb332eb44500b34d',
            'L6-L110'),
        linear_mechanism='lightning attention', linear_layers=70, softmax_layers=10,
        state_shape=(64, 128, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=0, softmax_bytes_per_token=key_value_bytes(8, 128)),
    ReleasedModel(
        name='Kimi Linear 48B-A3B', release='2025-10',
        configuration=configuration_link(
            'moonshotai/Kimi-Linear-48B-A3B-Instruct',
            'e1df551a447157d4658b573f9a695d57658590e9', 'L19-L74'),
        linear_mechanism='Kimi Delta Attention', linear_layers=20, softmax_layers=7,
        state_shape=(32, 128, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=convolution_inputs(3 * 32 * 128),
        softmax_bytes_per_token=(512 + 64) * BF16_BYTES),
    ReleasedModel(
        name='Kimi K3', release='2026-07',
        configuration=configuration_link(
            'moonshotai/Kimi-K3', 'f831ab66814297da540d832a5235f8e904f29d06',
            'L59-L201'),
        linear_mechanism='Kimi Delta Attention', linear_layers=69, softmax_layers=24,
        state_shape=(96, 128, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=convolution_inputs(3 * 96 * 128),
        softmax_bytes_per_token=(512 + 64) * BF16_BYTES),
    ReleasedModel(
        name='Nemotron 3 Ultra', release='2026-06',
        configuration=configuration_link(
            'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
            '77df655d5e9f8362164ed14dd8b48f8bce657498', 'L13-L164'),
        linear_mechanism='Mamba-2', linear_layers=48, softmax_layers=12,
        state_shape=(256, 64, 128), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=convolution_inputs(18432),
        softmax_bytes_per_token=key_value_bytes(2, 128)),
    ReleasedModel(
        name='Granite 4.0-H-Small', release='2025-10',
        configuration=configuration_link(
            'ibm-granite/granite-4.0-h-small',
            'b8c0982bab7fde4eb48110f5a069527c008fab39', 'L12-L77'),
        linear_mechanism='Mamba-2', linear_layers=36, softmax_layers=4,
        state_shape=(128, 64, 128), state_bytes_per_entry=BF16_BYTES,
        carried_input_entries=convolution_inputs(8448),
        softmax_bytes_per_token=key_value_bytes(8, 128)),
    ReleasedModel(
        name='RWKV-7 G1k 13.3B', release='2026-09',
        configuration=configuration_link(
            'RWKV/RWKV7-G1k-13.3B-20260930', 'ce3630b854cedbd673569f4600c6cf744bca9dba',
            'L16-L30'),
        linear_mechanism='RWKV-7', linear_layers=61, softmax_layers=0,
        state_shape=(64, 64, 64), state_bytes_per_entry=FP32_BYTES,
        carried_input_entries=2 * 4096, softmax_bytes_per_token=0),
)


def released_model_named(name: str) -> ReleasedModel:
    return next(model for model in RELEASED_MODELS if model.name == name)

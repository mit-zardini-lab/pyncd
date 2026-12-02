# Claude Opus 5.5 (1M context), effort 40.
'''The prose an inspection box shows over a block of `linear_attention`, held in
`recurrence_wording.json` beside this module in the form `utilities/wording_json.py`
states, as `caching/registries/cache_wording.py` holds the prose of a cache. A
description holding the field `variant` is filled with the name of the mechanism the
block belongs to.'''
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import utilities.wording_json as wording_json

WORDING_FILE = pathlib.Path(__file__).with_suffix('.json')


@dataclass(frozen=True)
class RecurrenceWording:
    RECURRENT_FORM_DESCRIPTION: str
    ONE_TOKEN_DESCRIPTION: str
    RECURRENT_PASS_DESCRIPTION: str
    PARALLEL_FORM_DESCRIPTION: str
    CUMULATIVE_LOG_DECAY_DESCRIPTION: str
    MASKED_ATTENTION_DESCRIPTION: str
    EARLIER_TOKENS_DESCRIPTION: str
    STATE_AFTER_THE_PASS_DESCRIPTION: str
    PARALLEL_PASS_DESCRIPTION: str
    CHUNK_DESCRIPTION: str
    CHUNKWISE_DESCRIPTION: str
    SUMMARY_DESCRIPTION: str
    PRODUCT_DESCRIPTION: str
    APPLY_DESCRIPTION: str

    @classmethod
    def load(cls, path: pathlib.Path = WORDING_FILE) -> RecurrenceWording:
        return wording_json.load_dataclass(cls, path)


TEXT = RecurrenceWording.load()

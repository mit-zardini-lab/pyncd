# Claude Opus 5.5 (1M context), effort 40.
'''The reference implementation of each published recurrence, pinned to a commit and to
the lines that compute it, which the blocks of `linear_attention` carry so that an
inspection box links to the code a mechanism was read from.

Every link was read on 2026-10-08 and is cited with its paper in
`obsidian/06-practice/research/linear-attention-lineage.md`. `fla` is pinned at the tag
`v0.5.2`, the commit `notebooks/sota/KimiK3/reference_links.py` pins.
'''
from __future__ import annotations

from collections.abc import Callable

import data_structure.Category as cat
from term_utilities.code_references import pinned_link

from linear_attention.algebra.recurrence_variants import (
    DELTANET, GATED_DELTANET, GATED_LINEAR_ATTENTION, KIMI_DELTA_ATTENTION,
    LINEAR_ATTENTION, MAMBA_2, RETENTION, RecurrenceVariant)

FLA_URL = ('https://github.com/fla-org/flash-linear-attention/blob/'
           '9c8e42e762fce087c27b673af4922795d9edb85e/')
FAST_TRANSFORMERS_URL = ('https://github.com/idiap/fast-transformers/blob/'
                         '2ad36b97e64cb93862937bd21fcc9568d989561f/')
TORCHSCALE_URL = ('https://github.com/microsoft/torchscale/blob/'
                  '4d1e0e82e5adf86dd424f1463192635b73fc8efc/')
MAMBA_URL = ('https://github.com/state-spaces/mamba/blob/'
             'e9594ce1c732d97440f0332fdc43170a2294dbfa/')

RULES: dict[str, tuple[cat.CodeReference, ...]] = {}


def register(variant: RecurrenceVariant) -> Callable[
        [Callable[[], tuple[cat.CodeReference, ...]]],
        Callable[[], tuple[cat.CodeReference, ...]]]:
    def decorate(rule: Callable[[], tuple[cat.CodeReference, ...]]
                 ) -> Callable[[], tuple[cat.CodeReference, ...]]:
        RULES[variant.name] = rule()
        return rule
    return decorate


def references_of(variant: RecurrenceVariant) -> tuple[cat.CodeReference, ...]:
    '''The pinned reference code of `variant`, or no reference for a pair of a decay
    and a write that no published mechanism uses.'''
    return RULES.get(variant.name, ())


@register(LINEAR_ATTENTION)
def recurrent_linear_attention_of_fast_transformers() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(
        FAST_TRANSFORMERS_URL,
        'fast_transformers/recurrent/attention/self_attention/linear_attention.py',
        63, 90),)


@register(RETENTION)
def recurrent_retention_of_torchscale() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(TORCHSCALE_URL, 'torchscale/component/multiscale_retention.py',
                        89, 112),
            pinned_link(TORCHSCALE_URL, 'torchscale/architecture/retnet.py', 27))


@register(MAMBA_2)
def decoding_step_of_mamba_2() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(MAMBA_URL, 'mamba_ssm/modules/mamba2.py', 313, 319),
            pinned_link(MAMBA_URL, 'mamba_ssm/modules/ssd_minimal.py', 34, 78))


@register(GATED_LINEAR_ATTENTION)
def recurrent_gated_linear_attention_of_fla() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(FLA_URL, 'fla/ops/gla/naive.py', 15, 44),)


@register(DELTANET)
def recurrent_delta_rule_of_fla() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(FLA_URL, 'fla/ops/delta_rule/naive.py', 12, 37),
            pinned_link(FLA_URL, 'fla/ops/delta_rule/naive.py', 40, 70))


@register(GATED_DELTANET)
def recurrent_gated_delta_rule_of_fla() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(FLA_URL, 'fla/ops/gated_delta_rule/naive.py', 13, 64),
            pinned_link(FLA_URL, 'fla/ops/gated_delta_rule/naive.py', 67, 161))


@register(KIMI_DELTA_ATTENTION)
def recurrent_kimi_delta_attention_of_fla() -> tuple[cat.CodeReference, ...]:
    return (pinned_link(FLA_URL, 'fla/ops/kda/naive.py', 12, 66),
            pinned_link(FLA_URL, 'fla/ops/kda/gate.py', 58, 70))

---
tags: [layer/caching, concept]
code: notebooks/caching/linear_attention/
status: partly implemented
agent: Claude Opus 5.5 (1M context), effort 40, 2026-09-26
---

# Caching Linear Attention as a Running Sum

Causal linear attention replaces the softmax of attention by a feature map applied to the queries and to the keys. [[Deriving Caches by Dragging the New Tokens]] derives its cache from the model, and the derived cache holds the mapped keys and the values of every earlier token. The released code carries two running sums per head instead, whose size does not depend on the number of earlier tokens. This note states three steps of algebra that lead from the derived cache to the running sums. It places the running sums in the formalism of reads of the token axis, records how far the existing rewrites reach on each step, and compares the costs of the two caches. `notebooks/caching/linear_attention/` holds the code, and `notebooks/linear_attention/validate_surveying_linear_attention.py` runs its passes against the model.

[[Carrying the State of a Scan Between Passes]] reaches the same form of cache for the state of a Mamba layer from the other side, starting from a loop over the tokens. The two notes agree on the seeds and on the changes those seeds need.

## The model is attention with an L1 norm in place of the softmax

The reference is `CausalLinearAttention` of `fast-transformers`, the code released by Katharopoulos et al. (2020), at the commit `2ad36b97e64cb93862937bd21fcc9568d989561f`, read on 2026-09-26. The feature map is $\phi(x) = \mathrm{elu}(x) + 1$ ([feature_maps/base.py L71-L73](https://github.com/idiap/fast-transformers/blob/2ad36b97e64cb93862937bd21fcc9568d989561f/fast_transformers/feature_maps/base.py#L71-L73)), and the attention divides the weighted sum by the sum of the weights plus `eps = 1e-6` ([attention/causal_linear_attention.py L47 and L73-L104](https://github.com/idiap/fast-transformers/blob/2ad36b97e64cb93862937bd21fcc9568d989561f/fast_transformers/attention/causal_linear_attention.py#L73-L104)). Write $a \cdot b = \sum_{i_k \in k} a[i_k]\, b[i_k]$ for the product over the key channels. For one head, token $i_x$ returns the following.

$$\mathrm{out}[i_x] = \frac{\sum_{i_w \in w} \big(\phi(q)[i_x] \cdot \phi(k)[i_x - i_w]\big)\, v[i_x - i_w]}{\sum_{i_w \in w} \phi(q)[i_x] \cdot \phi(k)[i_x - i_w] + \varepsilon}$$

Slot $i_w$ reads token $i_x - i_w$ through `read_back_from_every_position`, and a slot before the first token reads the universal unit. The weights are positive, so the division is an `ops.L1Norm` over the slots carrying $\varepsilon$, per [[Representing Models]]. The model is the causal softmax attention of [[Deriving Caches by Dragging the New Tokens]] with that norm in place of the softmax and with $\phi$ after $W^{Q}$ and $W^{K}$. The package spells $\phi$ as $\mathrm{ReLU}(x) + e^{x - \mathrm{ReLU}(x)}$, since $x - \mathrm{ReLU}(x)$ is the smaller of $x$ and zero.

## The derived cache holds the mapped keys and the values of every earlier token

The mask composed with the read of the new tokens reads position $\lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}} - i_w$ of the cached axis $x_{\mathrm{old}} + x_{\mathrm{new}}$. The slot axis is as long as the sequence, so the reach of the read grows with the past and every earlier token is kept. `derive_cached_pass` places the caches on the two operands of the mask, $\phi(k)$ and $v$, which grow by $h(k + d)$ entries with every token. `placements_by_sliding_caches_back` finds six placements. Each moves a cache along the path from the copy to the mask. Every array on that path holds one entry per token, so every placement caches an array over $x_{\mathrm{old}} + x_{\mathrm{new}}$. At one new token the cheapest caches $\phi(k)$ and $v$, and the narrowest caches the hidden vector once.

## The reference carries two running sums

`RecurrentLinearAttention` holds `Si` of $k \times d$ entries and `Zi` of $k$ entries per head between calls. Each call adds the outer product of the mapped key and the value of its one token to `Si` and the mapped key to `Zi`, and returns $\phi(q) \cdot$ `Si` divided by $\phi(q) \cdot$ `Zi` plus `eps` ([recurrent/attention/self_attention/linear_attention.py L63-L90](https://github.com/idiap/fast-transformers/blob/2ad36b97e64cb93862937bd21fcc9568d989561f/fast_transformers/recurrent/attention/self_attention/linear_attention.py#L63-L90)). For several new tokens, `naive_chunk_linear_attn` of fla adds the queries against the running sum before a chunk to the causal attention within the chunk ([fla/ops/linear_attn/naive.py L47-L76](https://github.com/fla-org/flash-linear-attention/blob/2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d/fla/ops/linear_attn/naive.py#L47-L76), commit `2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d`, read 2026-09-26). The sums over the earlier tokens are these two arrays.

$$S[i_k, i_d] = \sum_{i_{\mathrm{old}} \in x_{\mathrm{old}}} \phi(k)[i_{\mathrm{old}}, i_k]\, v[i_{\mathrm{old}}, i_d], \qquad z[i_k] = \sum_{i_{\mathrm{old}} \in x_{\mathrm{old}}} \phi(k)[i_{\mathrm{old}}, i_k]$$

## Three steps lead from the derived cache to the running sums

Each step rewrites a pass into a pass that computes the same results at the new tokens. The forms are the boxes and the edges name the passes between them. The first edge is `derive_cached_pass`, and the dotted edge is performed by the existing rewrites. The other edges are written by hand in `notebooks/caching/linear_attention/fold_the_earlier_tokens.py`.

```mermaid
graph LR
    M[model over x] -->|derive_cached_pass| D[derived pass, phi of k and v cached over x_old + x_new]
    D -->|split the slots at the last earlier token| P[slots x_old + w']
    P -.->|expand_l1_norms then expand_concatenations| Q[earlier part and new part added]
    Q -->|sum the earlier tokens first| E[S and z computed from the caches]
    E -->|cache the prefix sum at the last earlier token| R[running sums on a kept axis of one token]
```

### Splitting the slots at the last earlier token

For new token $i_{\mathrm{new}}$, the slots with $i_w > i_{\mathrm{new}}$ read the earlier tokens and the slots with $i_w \le i_{\mathrm{new}}$ read the new token $i_{\mathrm{new}} - i_w$. When the reach of the read grows with the past, the first kind of slot reads each earlier token exactly once at every new token. The L1 norm and the weighted sum read the slots as a set, and their results do not change when the slots are reordered. The slots can therefore be read as every earlier token followed by the slots $w'$ among the new tokens, and the sum over the slots of an array $f$ that reads the universal unit before the first token splits in two.

$$\sum_{i_w \in w} f[\lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}} - i_w] = \sum_{i_{\mathrm{old}} \in x_{\mathrm{old}}} f[i_{\mathrm{old}}] + \sum_{i_{w'} \in w'} f[\lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}} - i_{w'}]$$

In the reads of the note on deriving caches, the causal read $\rho(i_{\mathrm{new}}, i_w) = \lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}} - i_w$ restricted to the slots whose position lies in $x_{\mathrm{old}}$ is a bijection onto $x_{\mathrm{old}}$ at every new token. A sum over those slots is a sum over $x_{\mathrm{old}}$, whatever the new token. The step needs two conditions. The reach must cover every earlier token, and every consumer of the slots up to the sum must read them as a set. A sliding window fails the first, because each new token reads another run of earlier tokens. Softmax attention meets both, and the split gives the two-branch core, which the note on deriving caches lists among the forms not yet derived.

`pass_with_the_slots_split` writes the pass with a view reading the cached keys and values whole at every new token, the causal mask among the new tokens, and an `aops.ConcatenateAxes` joining the two runs of slots into $x_{\mathrm{old}} + w'$. `concatenation_expansion` does not take the step. On the derived pass with its caches written out it raises `ConcatenatedAxisIsNotStreamed` at the mask, which reads the concatenated axis through a stride and a shift. Once the slots are split, `expand_l1_norms` followed by `expand_concatenations` writes the earlier part and the new part apart and adds the numerators and the normalisers, which `run_passes_in_torch` checks numerically. `expand_concatenations` keeps the tape since 2026-09-26. Before then `unread_concatenations_dropped` read `subgraph.cod[0]` of every root and raised `IndexError` at a `Para.CacheDrop`, which has no result.

### Summing the earlier tokens before the queries meet them

The weight of an earlier token at a new token is a contraction over the key channels of a factor reading the new token and a factor reading the earlier token. The numerator of the earlier tokens can therefore be summed in the other order, and so can the normaliser.

$$\sum_{i_{\mathrm{old}} \in x_{\mathrm{old}}} \big(\phi(q)[i_{\mathrm{new}}] \cdot \phi(k)[i_{\mathrm{old}}]\big)\, v[i_{\mathrm{old}}, i_d] = \sum_{i_k \in k} \phi(q)[i_{\mathrm{new}}, i_k]\, S[i_k, i_d]$$

The softmax fails this step, because $e^{q \cdot k}$ is not a contraction of a factor of $q$ and a factor of $k$. `absorb_linear_maps` performs the same reordering on multi-head latent attention. On the pass in two parts it does not perform it, for three reasons.

- The scores of the earlier tokens are read twice, by the sum of the normaliser and by the weighted sum, and `chains_in_scope` pairs a contraction only with a contraction that is its one reader.
- The normaliser contracts one operand, the cached keys, over the earlier tokens before the queries, and `contract_pair_first` contracts pairs of operands alone.
- `absorb_linear_maps` keeps the order with fewer operations in one pass. The written order takes $2 \lvert x_{\mathrm{old}} \rvert \lvert x_{\mathrm{new}} \rvert h (k + d)$ operations for the earlier tokens and the summed order $2 \lvert x_{\mathrm{old}} \rvert h k d$ and more, so the summed order is cheaper in one pass only above about $k d / (k + d)$ new tokens. At the sizes of fla the threshold is 256 new tokens, and 259 after 32,768 earlier tokens. The summed order is cheaper in every pass only once the third step loads $S$ in place of computing it.

At one new token `absorb_linear_maps` moves the reciprocal of the normaliser after the weighted sum over the earlier tokens and keeps one contraction scoring every new token against every earlier token.

### Caching the prefix sum at the last earlier token

After the second step the model can be written with the prefix sum $T$, where $\otimes$ keeps the key channels and the value channels apart.

$$T[i_x] = \sum_{i_w \in w} \phi(k)[i_x - i_w] \otimes v[i_x - i_w]$$

$S$ is $T[\lvert x_{\mathrm{old}} \rvert - 1]$. The note on deriving caches reads a cached wire through $\iota_C : C \to x$ with $i \mapsto i + \lvert x_{\mathrm{old}} \rvert - \lvert K \rvert$, for a cached axis $C = K + x_{\mathrm{new}}$ that keeps $\lvert K \rvert$ earlier tokens, and keeps as many earlier tokens as the reads of the wire reach back. $T$ is read by its own recurrence $T[i_x] = T[i_x - 1] + \phi(k)[i_x] \otimes v[i_x]$, whose reach is one token, so its cache keeps one earlier token, and the running sum is $T$ read through $\iota_C$ with $\lvert K \rvert = 1$. Every cache of the caching feature follows the one rule.

| wire | read of the wire across the tokens | earlier tokens kept |
|---|---|---|
| keys and values under the causal mask | slot $i_w$ reads $i_x - i_w$ for every earlier token | every earlier token |
| keys and values under a window of $\lvert w \rvert$ slots | slot $i_w$ reads $i_x - i_w$ for $i_w < \lvert w \rvert$ | $\lvert w \rvert - 1$ |
| input of the causal convolution of a Mamba layer | tap $i_w$ reads $i_x - i_w$ | $\lvert w \rvert - 1$ |
| prefix sum $T$ of linear attention | $T[i_x - 1]$ | 1 |
| state $H$ of the scan of a Mamba layer | $H[i_x - 1]$ | 1 |

A pass loads $T[\lvert x_{\mathrm{old}} \rvert - 1]$, computes $T$ at the new tokens by the recurrence, and appends $T$ at the last new token.

$$T[\lvert x_{\mathrm{old}} \rvert + \lvert x_{\mathrm{new}} \rvert - 1] = S + \sum_{i_{\mathrm{new}} \in x_{\mathrm{new}}} \phi(k)[\lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}}] \otimes v[\lvert x_{\mathrm{old}} \rvert + i_{\mathrm{new}}]$$

The sum over the tokens of the pass is the fold of the concatenation expansion of [[Advanced Axis Dynamics]], $F(\mathrm{Concat}(u, v)) = B_F(F(u), F(v))$, with $F$ the sum over the tokens and $B_F$ the addition, applied to $x_{\mathrm{old}} + x_{\mathrm{new}}$.

The theorem of the note on deriving caches carries over with $T$ in place of a wire of the model and a kept axis of one token. $T$ is a causal sum, so it is prefix-stable. A cache that holds $T$ at the last earlier token at the start of a pass holds $T$ at the last new token after it, and in the first pass the grab loads the universal unit of a sum, zero, which is $T[-1]$. `notebooks/linear_attention/validate_surveying_linear_attention.py` checks that the passes carry the state.

The step leaves the formalism in two places. $T$ is a wire of the model only after the second step, because the model sums the scores $\phi(q) \cdot \phi(k)$ against $v$ and never forms $\phi(k) \otimes v$, and `derive_cached_pass` carries reads of the wires of the model. A `Caching` cannot state the cache of $T$. Its operand is an array computed at the new tokens before the result, and $T$ at the new tokens is computed from the loaded entry, so the operand would read the result. The pass is written with a `Para.CacheGrab` and a `Para.CacheDrop` on the axis $x_{\mathrm{kept}}$ of one position.

## The passes agree with the model and with the reference

`run_passes_in_torch` compiles every pass with `torch_compile`, with its caches written out by their standard expansion, its weights grabbed by `show_grabbed_parameters` and its tape made operands and results by `detape`. It registers the rules `torch_compile` lacks, one for an `aops.ConcatenateAxes` and one for a view through a stride morphism, which reads zero outside its operand. A grab of a slot loads the last $\lvert K \rvert$ entries appended to it, with zero before the first. The model over ten tokens, the recurrence of the reference run one token at a time, and each of the four passes run over passes of 4, 3, 1 and 2 tokens agree to within $4 \times 10^{-15}$ in double precision, with $\varepsilon$ bound to zero. The last entry appended to $S$ and $z$ equals the sums held by the reference after the tenth token, and equals the sum of the outer products of the derived caches. The second pass run with no earlier tokens does not reproduce the model. The numerical check of a derived pass against its model, which the note on deriving caches lists as open, now holds for this model.

## The running sums cost the same in every pass

The sizes are those of the default `LinearAttentionConfig` of fla, $m = 2048$ and 4 heads with $k = d = 512$ ([fla/models/linear_attn/configuration_linear_attn.py L22-L29](https://github.com/fla-org/flash-linear-attention/blob/2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d/fla/models/linear_attn/configuration_linear_attn.py#L22-L29) and the head sizes of [fla/layers/linear_attn.py L56-L68](https://github.com/fla-org/flash-linear-attention/blob/2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d/fla/layers/linear_attn.py#L56-L68)), on an H100 SXM at two bytes per entry. `count_cache_traffic` reads the bytes off the cache seeds and the operations off the contractions, and on the derived pass it agrees with `cost_cache_placements.cost_of_a_pass`. One layer and one new token per pass give the following.

| earlier tokens | derived cache held | moved | operations | µs | running sums held | moved | operations | µs |
|---|---|---|---|---|---|---|---|---|
| 256 | 2.11 MB | 2.11 MB | 35.7 M | 0.66 | 2.10 MB | 4.20 MB | 37.8 M | 1.29 |
| 512 | 4.20 MB | 4.20 MB | 37.8 M | 1.29 | 2.10 MB | 4.20 MB | 37.8 M | 1.29 |
| 32,768 | 268 MB | 268 MB | 302 M | 80.4 | 2.10 MB | 4.20 MB | 37.8 M | 1.29 |
| 1,048,576 | 8.59 GB | 8.59 GB | 8.62 G | 2,573 | 2.10 MB | 4.20 MB | 37.8 M | 1.29 |

The derived caches hold more bytes than the running sums from 256 earlier tokens, a decode pass moves the same bytes with either cache at 512, and the derived pass is slower from 513. A pass of 2,048 new tokens with no earlier tokens takes 111.7 GFLOP with the running sums against 103.1 with the derived cache, because it also sums the outer products of every new token for the next pass. After 32,768 earlier tokens that pass takes 114 µs against 745 µs. The naive recurrence of fla keeps its running sum at four bytes per entry ([fla/ops/linear_attn/naive.py L29-L32](https://github.com/fla-org/flash-linear-attention/blob/2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d/fla/ops/linear_attn/naive.py#L29-L32)), which would double the bytes of the running sums, and the comparison uses two for both caches.

## Six changes to the package were proposed

The work that wrote this note changed no existing file. Changes 1 and 2 of [[Carrying the State of a Scan Between Passes]] apply here unchanged. The first was applied on 2026-09-26, and the docstrings of `Para.CacheGrab` and `Para.CacheDrop` state that a drop may append the last $\lvert K \rvert$ entries of a pass alone. The second is open: the cost should count every `CacheGrab` and `CacheDrop` outside a `Caching`. The running sums need no seed of their own, and the six changes below are further to those two. Change 1 was applied on 2026-09-26, and the others are open in [[Open Gaps]].

1. `advanced_axis_dynamics/algebra/concatenation_expansion.py`, `unread_concatenations_dropped`, should keep a root with no result, testing `not subgraph.cod or subgraph.cod[0].uid not in concatenations`.
2. A new module of `caching/algebra/`, `split_the_slots_at_the_last_earlier_token`, should take the first step on a derived pass. It finds a view of a cached axis $K + x_{\mathrm{new}}$ whose reach covers every earlier token and whose slot axis every consumer reads as a set up to a sum, replaces the view by the read of $K$ whole at every new token and the causal read of $x_{\mathrm{new}}$ over slots as many as the new tokens, joins the two with an `aops.ConcatenateAxes`, and writes the `Caching` as its grab and drop. `concatenation_expansion` then writes the rest.
3. `advanced_axis_dynamics/algebra/absorb_linear_maps.py` should copy a producer read by two contractions, once for each reader, which the product category allows because a copy of a result is the result computed twice. `contract_pair_first` should also contract a lone operand over an axis no other operand reads. The choice of order should compare the orders after a sum over the earlier tokens is cached, since the per-pass count never chooses the summed order at few new tokens.
4. A new module of `caching/algebra/`, `cache_the_prefix_sums`, should take the third step. It finds a sum over $x_{\mathrm{old}}$ of arrays read from caches alone, replaces the grabs of those caches and the sum by a `Para.CacheGrab` of the sum on a kept axis of one token, and appends that sum plus the same sum over the new tokens with a `Para.CacheDrop`. `cost_cache_placements.placements_by_sliding_caches_back` should offer the result as one more placement.
5. The rules of `run_passes_in_torch` for an `aops.ConcatenateAxes` and for a strided view, and the carrying of cache slots between passes, would check every derived pass of `caching/validate_caching.py` against its model, and belong in `caching/` or in `torch_compile/`.
6. `data_structure/Numeric.py` could hold an exponential linear numeric, since the rules of [[Representing Models]] write a function a reader knows with its own numeric, and $\phi$ is written with `nm.RectifiedLinear` and `nm.E` here.

## Open

- Steps 1, 2 and 3 are written by hand, and no rewrite derives the running sums from the model.
- A sliding window over linear attention fails the first step, and its cache stays the window of the keys and the values.
- A decay that multiplies each earlier token by a power of a constant, as retention does, changes the addition of the third step into a multiplication by the decay followed by an addition. [[Carrying the State of a Scan Between Passes]] states the Mamba form of it as a loop.
- The epsilon is a free symbol, which `torch_compile` evaluates as zero, so the checks hold at $\varepsilon = 0$.

## The modules

| name | what it is |
|---|---|
| `causal_linear_attention.causal_linear_attention` | the model, its feature map, and the axes of a pass |
| `fold_the_earlier_tokens.pass_with_the_slots_split`, `pass_with_the_earlier_tokens_summed_first`, `pass_carrying_running_sums` | the passes of the three steps |
| `count_cache_traffic.PassTally`, `CacheTraffic` | the bytes and the operations of a pass, read off its cache seeds |
| `run_passes_in_torch.run_passes`, `run_the_model`, `run_the_recurrent_reference` | the numerical checks |

## See also

[[Deriving Caches by Dragging the New Tokens]], [[Caching Between Passes]], [[Carrying the State of a Scan Between Passes]], [[Advanced Axis Dynamics]], [[Para Category]], [[Representing Models]]

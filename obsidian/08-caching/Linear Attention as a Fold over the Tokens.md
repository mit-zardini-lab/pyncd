---
tags: [layer/caching, concept]
code: linear_attention/, notebooks/linear_attention/SurveyingLinearAttention.ipynb
status: evolving
agent: Claude Opus 5.5 (1M context), effort 40, 2026-10-08
---

# Linear Attention as a Fold over the Tokens

The recurrences of linear attention and its successors, from the linear attention of Katharopoulos et al. (2020) to Kimi Delta Attention (2025), carry one matrix per head from each token to the next. This note states the family as pairs of a decay and a write, the three forms in which the package writes a member of the family, and the algebra that makes the three forms agree. The same algebra explains why the cache of a pass of generation holds one state and loses nothing, and why training can run the pass of generation over chunks of a sequence. `linear_attention/` holds the code and `notebooks/linear_attention/SurveyingLinearAttention.ipynb` asserts every claim below beside a survey of the mechanisms and the models that use them.

[[Caching Linear Attention as a Running Sum]] reaches the cached state of the 2020 model from the cache `derive_cached_pass` places, in three steps. [[Carrying the State of a Scan Between Passes]] writes the scan of Mamba as a loop and its cache as a state of one token. This note generalises both to the family and adds the chunkwise form.

## The family is a decay followed by a write

Every head holds a state $S$ with one row per key channel and one column per value channel. At token $t$ the state is multiplied by a decay, updated by a write, and read by the query.

$$S_t = \mathrm{write}_t(\mathrm{decay}_t(S_{t-1})), \qquad o_t = S_t^{\top} q_t$$

| decay | numbers carried | mechanisms |
|---|---|---|
| `NONE` | none | linear attention, DeltaNet |
| `CONSTANT_PER_HEAD` | one per head, fixed | retention, lightning attention |
| `PER_HEAD` | one per head and token | Mamba-2, Gated DeltaNet |
| `PER_KEY_CHANNEL` | one per key channel and token | gated linear attention, Kimi Delta Attention |

The additive write is $S' + k_t v_t^{\top}$ and the delta write is $S' + \beta_t k_t (v_t - S'^{\top} k_t)^{\top}$. Every decay is supplied as its logarithm $g_t$, because the parallel form sums log-decays over runs of tokens, and the loop takes $e^{g_t}$. `recurrence_variants.PUBLISHED_VARIANTS` names the seven pairs the literature uses, and `registries/state_decays.py` and `registries/state_writes.py` hold one rule per decay and per write, so a new decay is a registered rule and not an edit of the builders.

RWKV-7 and Gated DeltaNet-2 fall outside the pairs. RWKV-7 erases along a key that differs from the key it writes, and Gated DeltaNet-2 gates the erase and the write separately, so each needs a write rule of its own.

## Three forms compute one function

```mermaid
graph LR
    R[loop over the tokens] -->|unroll the sum| P[masked form over every pair of tokens]
    R -->|start from a cached state| CR[recurrent pass over new tokens]
    P -->|read the earlier tokens through the state| CP[parallel pass over new tokens]
    CR -->|caches as loop variables, repeat per chunk| K[chunkwise form]
    CP -->|caches as loop variables, repeat per chunk| K
```

| form | builder |
|---|---|
| loop over the tokens | `express_recurrent_form.recurrent_form` |
| masked form | `express_parallel_form.parallel_form` |
| recurrent pass | `express_recurrent_form.recurrent_pass_carrying_the_state` |
| parallel pass | `express_parallel_form.parallel_pass_carrying_the_state` |
| chunkwise form | `loop_the_pass_over_chunks.chunkwise_form` |

Every block a builder writes carries a description from `registries/recurrence_wording.json` and, for a published mechanism, the reference code pinned by `registries/reference_recurrences.py`, so an inspection box over the block states what it computes and links to the code it was read from.

The loop is a repeated `cat.Block` with the state and the output as loop variables on `Para.StreamGrab` and `Para.StreamDrop`, in the convention the tape uses for carried values. The masked form exists for the additive writes alone. With $L_t = \sum_{s \le t} g_s$ the cumulative log-decay, unrolling the recurrence gives

$$o_t = \sum_{j \le t} \big(q_t \cdot (e^{L_t - L_j} \odot k_j)\big)\, v_j$$

and the sum over $j \le t$ is the read back from every position, whose slot $i_w$ of token $i_x$ reads token $i_x - i_w$. A decay with one number per head multiplies the score after the product over the key channels, which is the state space duality of Mamba-2. A decay per key channel multiplies inside it. `DecayInTheScores.SPLIT_INTO_FACTORS` writes $e^{L_t - L_j} = e^{L_t} e^{-L_j}$, so the scores are a product of two matrices, which is how gated linear attention keeps the tensor cores busy. The factor $e^{-L_j}$ grows without bound along a run, so the split belongs inside a chunk.

## The state is a fold, and its summaries form a monoid

A run of tokens $u$ changes the state it starts from by an affine map. For an additive write it is $S \mapsto T_u S + W_u$ with

$$T_u = e^{G_u}, \qquad W_u = \sum_{j \in u} e^{G_u - L_j}\, k_j v_j^{\top}$$

where $L$ is cumulated from the first token of $u$ and $G_u$ is its value at the last. The summary of $u$ followed by $v$ is the product

$$(T_v, W_v) \cdot (T_u, W_u) = (T_v T_u,\ T_v W_u + W_v)$$

which is associative because composition of maps is, and has the unit $(1, 0)$, the summary of no token. The summaries form a monoid, and the summary is a homomorphism from the runs of tokens under concatenation into it. For a delta write the transition of one token is $(I - \beta_t k_t k_t^{\top})\,\mathrm{diag}(\alpha_t)$, a matrix, and the transition of a run of $C$ tokens is the diagonal of its decay minus a matrix of rank at most $C$, which the UT transform computes.

The summary of a run has three properties, and each licenses one way of computing the family.

| property of the fold | condition | what it licenses for linear attention |
|---|---|---|
| carried | the result over $x : y$ is a function of the result over $x$ and the raw $y$ | the pass of generation, with the state after the earlier tokens as its cache |
| associative | the results over $x$ and $y$ are combined by a product | chunks summarised side by side and combined in order, and a sequence split across processors |
| commutative | the product commutes | the summaries combined in any order, which holds only with no decay |

Softmax attention folds the keys of one query, which is what FlashAttention streams, and its partial result depends on the query. No partial serves the queries of a later pass, so its cache keeps every key and value. The state of the family depends on no query, and that independence is the difference between the two caches.

## A pass carrying the state computes the model

**Claim.** Let the passes append $x_{\mathrm{new}}^{(1)}, x_{\mathrm{new}}^{(2)}, \dots$ and let the cache be empty before the first, so that its grab reads the universal unit, zero. Then pass $k$ returns the outputs of the model at its tokens, and after it the cache holds the state after its last token.

*Proof.* The state after the earlier tokens is the summary of the earlier tokens applied to the zero state, by the homomorphism. The recurrent pass starts its loop from the loaded state and applies the summaries of its own tokens one at a time, which by induction on the tokens of the pass gives the model's state at each of them, and the read-out at each token is the model's. The parallel pass splits the sum over $j \le t$ at the first new token. The terms of the earlier tokens are $q_t \cdot (e^{L_t} \odot S_{\mathrm{in}})$ with $L$ cumulated from the first new token, and the terms of the new tokens are the masked form over the pass. Its state after the pass is $T S_{\mathrm{in}} + W$ for the summary of the pass. Both passes append the model's state after their last token, which is the base of the next pass. ∎

## The chunkwise form is the pass repeated over chunks

Divide $|c|\,|l|$ tokens into $|c|$ chunks of $|l|$ tokens and run the pass once per chunk with the chunk's tokens as its new tokens. The state the pass appends after chunk $i_c$ is the state the pass over chunk $i_c + 1$ loads. `caches_as_loop_variables` replaces every `Para.CacheGrab` of the pass by a `Para.StreamGrab` of one slot per cache, and every `Para.CacheDrop` by a `Para.StreamDrop`, keeping the arrays they carry, so the state stays over its kept token. `chunkwise_form` reads chunk $i_c$ of each operand through the row $i_x = |l|\, i_c + i_l$ and writes the output of the chunk through the covariant reading of the same row. A chunk of one token gives the recurrent form, and one chunk gives the masked form. The claim above with the passes as the chunks proves that every chunk size computes the model.

The rewrite reads nothing of attention. It turns the pass of the 2020 model written by hand in `notebooks/caching/linear_attention/fold_the_earlier_tokens.py`, with its projections and its two running sums, into its chunkwise form, which the notebook checks at four chunk sizes.

## The counts read off the forms

`count_operations_of_a_form` reads every operation through the rules of `performance_modeling.morphism_work`, separating the contractions of two operands that sum over an axis, which run on the tensor cores, from the rest, and counts the steps in sequence: a loop of $n$ iterations around a body of $m$ steps takes $nm$, the parts of a composition add and the factors of a product take the greatest. An addition into an output that a covariant write placed is counted at the entries written. At 4,096 tokens with 96 heads of 128 by 128, gated linear attention takes 32,769 steps one token at a time against 1,729 in chunks of 64 with the decay split, and each step of the chunks holds about 25 times the operations of a step of the loop.

## The rules

- An operand over the tokens of a pass holds them as its first axis, as a `Para.CacheGrab` does.
- A recurrence reads its operands in the order queries, keys, values, strengths, log-decays.
- A `cat.Block` built with `WiredComposition.then_in_a_block` groups a run of steps for the diagram, and the evaluator reads a block of repetition one as its body.
- A title of a block is a LaTeX string, so the backslash of `\text` is doubled in a Python literal. A single backslash makes `\t` a tab, and tsncd draws the title as `ext...`.

## Gaps

- The passes are written by hand. `derive_cached_pass` has no rule for a loop over the tokens, which [[Carrying the State of a Scan Between Passes]] proposes, and no rewrite takes the three steps of [[Caching Linear Attention as a Running Sum]].
- The chunk of a delta rule runs through the UT transform in PyTorch alone. As a morphism it needs the inverse of a unit lower triangular matrix, a loop over the rows of the chunk or a new operator, so `chunkwise_form` of a delta rule repeats the token loop inside each chunk.
- The accumulators of `algebra.registries.accumulator` combine their partial results in any order, and the product of summaries of a decayed recurrence does not commute. [[Design Space]] lists an accumulator that does not commute as outside. `state_monoid.combined_summaries` is the combination such an accumulator would carry.
- The count of operations reads no memory traffic, so it cannot state that the loop over tokens is bound by reading the state.

## See also

[[Caching Linear Attention as a Running Sum]], [[Carrying the State of a Scan Between Passes]], [[Deriving Caches by Dragging the New Tokens]], [[Design Space]], [[Para Category]], [[Exporting Notebooks as Websites]]

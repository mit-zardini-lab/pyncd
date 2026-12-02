# Claude Opus 5.5 (1M context), effort 40.
'''The chunkwise form of a recurrence, as the pass of generation repeated over the
chunks of a sequence.

A pass of generation over new tokens loads the state after the last earlier token from
a cache and appends the state after its own last token. Divide a sequence of
`|c| |l|` tokens into `|c|` chunks of `|l|` tokens, and run the pass once per chunk,
with the chunk's tokens as its new tokens. The state the pass appends after chunk `i_c`
is the state the pass over chunk `i_c + 1` loads, so the cache between passes is a
loop variable between chunks. `caches_as_loop_variables` replaces every
`Para.CacheGrab` of the pass by a `Para.StreamGrab` of one slot per cache, and every
`Para.CacheDrop` by a `Para.StreamDrop` of the same slot. The array a seed carries is
unchanged, so the state stays over its kept token.

`chunkwise_form` repeats the rewritten pass once per chunk. Iteration `i_c` reads the
tokens `|l| i_c` to `|l| i_c + |l| - 1` of every operand over the tokens through a view
whose row is `i_x = |l| i_c + i_l`, and writes its output at those tokens through the
covariant reading of the same row, adding it to an output over every token that is a
second loop variable. Each state starts at zero, which is the state a pass with no
earlier token loads.

A chunk of one token gives the recurrent form, and one chunk holding every token gives
the pass with no earlier token, which is the parallel form. The chunkwise form of the
parallel pass is the form `fla` trains in, with the new tokens of a chunk reading one
another through the masked attention and reading the earlier chunks through the state.
`obsidian/08-caching/Linear Attention as a Fold over the Tokens.md` states why every
chunk size computes the same output.
'''
from __future__ import annotations

import advanced_axis_dynamics.data_structure.Operators as aops
import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.StrideCategory as sc
import data_structure.Term as fd
import para.data_structure.Para as Para

from linear_attention.registries.recurrence_wording import TEXT as text

R = cat.Reals()
CHUNK_LOOP_COLOUR = '#F1F4C1'
CHUNKWISE_COLOUR = '#DBDFEF'
CHUNK_OUTPUT_SLOT_NAME = 'O'
CHUNK_VIEW_NAME = '\\mathrm{chunk}'


class OperandHoldsNoTokenAxisFirst(ValueError):
    '''A pass whose result does not hold the tokens of the pass as its first axis.'''


def array(shape: tuple[cat.Axis, ...]) -> cat.Array:
    return cat.Array(R, shape)


def hold(shape: tuple[cat.Axis, ...]) -> cat.Morphism:
    return cat.ProdObject((array(shape),)).identity()


def name_of_slot(seed: Para.ParaMorphism) -> str:
    return seed.tape.uid._name.to_bodies()


def caches_as_loop_variables(
    pass_over_new_tokens: cat.Morphism, slots: dict[str, Para.TapeSlot],
) -> cat.Morphism:
    '''`pass_over_new_tokens` with every cache seed replaced by the stream seed of the
    slot `slots` holds under the name of its cache, which is added to `slots` the first
    time a name is met.'''
    def rewrite(term: object) -> object:
        match term:
            case Para.CacheGrab():
                return Para.StreamGrab(tape=loop_slot_of(term), size=term.size)
            case Para.CacheDrop():
                return Para.StreamDrop(tape=loop_slot_of(term), size=term.size)
            case (cat.Composed() | cat.ProductOfMorphisms() | cat.Block()
                  | cat.BlockTag()):
                return fd.deep_reconstruct(term, rewrite)
            case tuple():
                return fd.deep_reconstruct(term, rewrite)
            case _:
                return term

    def loop_slot_of(seed: Para.ParaMorphism) -> Para.TapeSlot:
        name = name_of_slot(seed)
        if name not in slots:
            slots[name] = seed.tape.uid._name.capture(Para.TapeSlot())
        return slots[name]

    return rewrite(pass_over_new_tokens)  # type: ignore[return-value]


def cache_seeds_of(term: object) -> list[Para.CacheGrab]:
    '''Every `Para.CacheGrab` of `term`, in the order a walk of its parts meets them.'''
    match term:
        case Para.CacheGrab():
            return [term]
        case cat.Composed(content=parts) | cat.ProductOfMorphisms(content=parts):
            return [seed for part in parts for seed in cache_seeds_of(part)]
        case cat.Block(body=body):
            return cache_seeds_of(body)
    return []


def chunk_row(tokens: cat.Axis, chunk_tokens: cat.Axis, counter: nm.Numeric
              ) -> sc.StrideMorphism:
    '''The row `i_x = |l| i_c + i_l`, from the tokens of a chunk to the tokens of the
    sequence.'''
    return sc.StrideMorphism(
        _dom=(chunk_tokens,),
        _cod_stride_shift=((tokens, (nm.Integer(1),),
                            chunk_tokens.local_size() * counter),),
        name=fd.DynamicName(CHUNK_VIEW_NAME))


def read_the_chunk(tokens: cat.Axis, chunk_tokens: cat.Axis, counter: nm.Numeric,
                   rest: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return ops.View.template(
        reindexing=(chunk_row(tokens, chunk_tokens, counter),
                    cat.ProdObject(rest).identity()),
        name=CHUNK_VIEW_NAME)


def write_the_chunk(tokens: cat.Axis, chunk_tokens: cat.Axis, counter: nm.Numeric,
                    rest: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    '''An array over the tokens of a chunk written at those tokens of the sequence,
    holding the universal unit at every other token.'''
    tiled = (cat.WeaveMode.TILED,) * len(rest)
    return cat.Broadcasted(
        operator=aops.CovariantView(reindexing=chunk_row(tokens, chunk_tokens, counter),
                                    name=fd.DynamicName(CHUNK_VIEW_NAME)),
        input_weaves=(cat.Weave(R, (chunk_tokens, *tiled)),),
        output_weaves=(cat.Weave(R, (tokens, *tiled)),),
        reindexings=(cat.ProdObject(rest).identity(),))


def zeros_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return cat.Broadcasted(
        operator=ops.ConstantOp(value=nm.Integer(0)),
        input_weaves=(),
        output_weaves=(cat.Weave(R, (cat.WeaveMode.TILED,) * len(shape)),),
        reindexings=(), backup_degree=cat.ProdObject(shape))


def add_over(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum((shape, shape), shape, R, ops.AdditionOp())


def with_tokens_replaced(shape: tuple[cat.Axis, ...], tokens: cat.Axis
                         ) -> tuple[cat.Axis, ...]:
    '''`shape` with its first axis, the tokens of a chunk, replaced by `tokens`.'''
    return (tokens, *shape[1:])


def holds_the_chunk_tokens_first(array_of_the_pass: cat.Array, chunk_tokens: cat.Axis
                                 ) -> bool:
    shape = tuple(array_of_the_pass.shape())
    return bool(shape) and shape[0] == chunk_tokens


def chunkwise_form(
    pass_over_new_tokens: cat.Morphism, chunk_tokens: cat.Axis, chunks: cat.Axis,
    tokens: cat.Axis, title: str,
) -> cat.Block:
    '''`pass_over_new_tokens`, whose new tokens are `chunk_tokens`, repeated once per
    chunk of `tokens`, with `|tokens| = |chunks| |chunk_tokens|`.

    An operand of the pass holding `chunk_tokens` first is read chunk by chunk from an
    operand over `tokens`, and an operand holding no token axis is read whole by every
    chunk. Every result holds `chunk_tokens` first and is written into a result over
    `tokens`.'''
    counter_name = f'i_{{{chunks.uid._name.to_latex()}}}'
    counter = nm.FreeNumeric.named(counter_name)
    slots: dict[str, Para.TapeSlot] = {}
    looped_pass = caches_as_loop_variables(pass_over_new_tokens, slots)
    states = [(slots[name_of_slot(seed)], seed.size)
              for seed in unique_by_slot_name(cache_seeds_of(pass_over_new_tokens))]
    results = tuple(pass_over_new_tokens.cod())
    for result in results:
        if not holds_the_chunk_tokens_first(result, chunk_tokens):
            raise OperandHoldsNoTokenAxisFirst(
                f'the result {result} of the pass does not hold {chunk_tokens} first')
    output_slots = tuple(
        fd.DynamicName(CHUNK_OUTPUT_SLOT_NAME, fd.DynamicName(str(index))).capture(
            Para.TapeSlot()) if len(results) > 1
        else fd.DynamicName(CHUNK_OUTPUT_SLOT_NAME).capture(Para.TapeSlot())
        for index, _ in enumerate(results))
    outputs = tuple(array(with_tokens_replaced(tuple(result.shape()), tokens))
                    for result in results)
    operands = tuple(pass_over_new_tokens.dom())
    read_each_operand = product_of([
        read_the_chunk(tokens, chunk_tokens, counter, tuple(operand.shape())[1:])
        if holds_the_chunk_tokens_first(operand, chunk_tokens)
        else hold(tuple(operand.shape()))
        for operand in operands])
    loop_operands = tuple(
        array(with_tokens_replaced(tuple(operand.shape()), tokens))
        if holds_the_chunk_tokens_first(operand, chunk_tokens) else operand
        for operand in operands)
    grabs = product_of([Para.StreamGrab(tape=slot, size=output)
                        for slot, output in zip(output_slots, outputs)])
    write_each_result = product_of([
        write_the_chunk(tokens, chunk_tokens, counter, tuple(result.shape())[1:])
        for result in results])
    count = len(results)
    interleave = cat.Rearrangement(
        tuple(position for index in range(count)
              for position in (index, count + index)),
        (*outputs, *outputs))
    add_each = product_of([add_over(tuple(output.shape())) for output in outputs])
    copy_each = product_of([cat.Rearrangement((0, 0), (output,)) for output in outputs])
    drop_each = product_of([
        Para.StreamDrop(tape=slot, size=output) * hold(tuple(output.shape()))
        for slot, output in zip(output_slots, outputs)])
    body = ((read_each_operand @ looped_pass) * grabs
            @ (write_each_result * cat.ProdObject(outputs).identity())
            @ interleave @ add_each @ copy_each @ drop_each)
    loop = cat.Block.template(
        body, title='\\text{One Chunk}', fill_color=CHUNK_LOOP_COLOUR,
        repetition=chunks.local_size(), index_name=counter_name,
        description=text.CHUNK_DESCRIPTION)
    starting = product_of(
        [zeros_over(tuple(size.shape())) @ Para.Drop(tape=slot, size=size)
         for slot, size in states]
        + [zeros_over(tuple(output.shape())) @ Para.Drop(tape=slot, size=output)
           for slot, output in zip(output_slots, outputs)])
    return cat.Block.template(
        (starting * cat.ProdObject(loop_operands).identity()) @ loop,
        title=title, fill_color=CHUNKWISE_COLOUR,
        description=text.CHUNKWISE_DESCRIPTION)


def unique_by_slot_name(seeds: list[Para.CacheGrab]) -> list[Para.CacheGrab]:
    seen: dict[str, Para.CacheGrab] = {}
    for seed in seeds:
        seen.setdefault(name_of_slot(seed), seed)
    return list(seen.values())


def product_of(morphisms: list[cat.Morphism]) -> cat.Morphism:
    product = morphisms[0]
    for morphism in morphisms[1:]:
        product = product * morphism
    return product


def tokens_divided_into_chunks(chunks: cat.Axis, chunk_tokens: cat.Axis,
                               name: str) -> cat.Axis:
    '''The token axis of a sequence of `|chunks|` chunks of `|chunk_tokens|` tokens.'''
    return fd.DynamicName(name).capture(
        cat.RawAxis(_size=chunks.local_size() * chunk_tokens.local_size()))


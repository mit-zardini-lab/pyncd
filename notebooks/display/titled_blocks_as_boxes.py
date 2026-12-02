# Claude Opus 5.5 (1M context), effort 40.
'''Drawing chosen titled blocks of a term as named boxes.

A builder that groups a run of steps into a titled `cat.Block` draws the run as a
coloured region inside the figure. `titled_blocks_as_boxes` replaces every such block
whose title is a key of `box_names` by an `ops.BlockOperator` named by the value, which
draws as one box whose body opens in its inspection box. On a page exported by
`websites/`, the Expand button of that inspection box draws the body in place of the
figure, so the box stands for the algorithm of the block. The presentation follows
rule 14 of `obsidian/06-practice/Representing Models.md`, and the term the
evaluation reads keeps its blocks.

A block repeated more than once is a loop and stays a block, and so does a block
holding a tape seed, whose grabs and drops a plain box would hide. Blocks inside a
replaced block are replaced first, so boxes nest.
'''
from __future__ import annotations

from collections.abc import Mapping

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import graphs.processing.Hypergraph2Morphism as h2m
import para.data_structure.Para as Para
import term_utilities.term_utilities as tutil


def holds_a_tape_seed(block: cat.Block) -> bool:
    return any(True for _ in tutil.type_search(Para.ParaMorphism, block.body))


def title_of(block: cat.Block) -> str | None:
    aesthetics = block.block_tag.aesthetics
    return getattr(aesthetics, 'title', None)


def is_drawn_as_a_box(block: cat.Block, box_names: Mapping[str, str]) -> bool:
    return (block.block_tag.repetition == nm.Integer(1)
            and title_of(block) in box_names and not holds_a_tape_seed(block))


def boxed(block: cat.Block, name: str) -> cat.Broadcasted:
    '''`block` as a named box, with the wiring of its body normalised and its tag
    kept.'''
    return ops.BlockOperator.template(
        cat.Block(body=h2m.recycle(block.body), block_tag=block.block_tag), name)


def titled_blocks_as_boxes[T](term: T, box_names: Mapping[str, str]) -> T:
    '''`term` with every block titled by a key of `box_names` drawn as a box named by
    its value.'''
    def rewrite(part: object) -> object:
        match part:
            case cat.Block():
                rebuilt = fd.deep_reconstruct(part, rewrite)
                if is_drawn_as_a_box(rebuilt, box_names):
                    return boxed(rebuilt, box_names[title_of(rebuilt)])
                return rebuilt
            case cat.Composed() | cat.ProductOfMorphisms() | tuple():
                return fd.deep_reconstruct(part, rewrite)
        return part

    return rewrite(term)  # type: ignore[return-value]

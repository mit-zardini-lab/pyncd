# Claude Fable 5.2, effort low.
'''The feed-forward map of Amazon Ergo, which is the dense MLP of layer 0, the body of
every routed expert and the body of the shared expert.

The dense MLP is `ErgoMLP` of the reference, and `ErgoExpertProjections` and
`ErgoSharedExpert` hold the same three steps. The steps are an up projection of one
token's hidden state, the activation `relu2`, and a down projection back onto the
hidden size. The
activation rectifies its input and squares the result, `y = max(x, 0)^2`. The map
holds no gate projection and no bias. `num_dense_blocks` gives layer 0 this map at the
size `first_dense_intermediate_size`, 32768, in place of a mixture of experts.

Every operation of the map is the same at every token, so the dense MLP is one box
computed once per token, built by `discovering_broadcasts.broadcast_block_over_axes`
from the body of one token and confirmed against the body lifted over the tokens.
'''
from __future__ import annotations

import algebra.discovering_broadcasts as discovering_broadcasts
import construction_helpers as ch  # noqa: F401 - the @, * and >> overloads
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops

from notebooks.sota.DeepSeekV41Flash.construction_idioms import over
from notebooks.sota.AmazonErgo.declared_axes import d, m, x
from notebooks.sota.AmazonErgo.reference_links import (
    RELU_SQUARED_REFERENCES, checkpoint_config_lines, configuration_lines,
    modeling_lines)
from notebooks.sota.AmazonErgo.block_titles_and_descriptions import TEXT as text

DENSE_COLOUR = '#DFF0D8'
DENSE_BOX = 'MLP'
RELU_SQUARED_NAME = '\\mathrm{ReLU}^{2}'
FEED_FORWARD_REFERENCES = (modeling_lines(275, 285), *RELU_SQUARED_REFERENCES)


def rectify_and_square() -> cat.Broadcasted:
    '''The activation `relu2`: the rectified input, squared.'''
    return ops.Arithmetic.template(
        nm.Power.template(nm.RectifiedLinear(nm.x), nm.Integer(2)),
        name=RELU_SQUARED_NAME)


def up_and_down[A: cat.Axis](
    size: A,
    up_name: str,
    down_name: str,
) -> cat.BroadcastedCategory:
    '''One token's hidden state through an up projection onto `size`, the activation,
    and the down projection back onto the hidden size.'''
    return (ops.Linear.template((m,), (size,), up_name)
            @ rectify_and_square()
            @ ops.Linear.template((size,), (m,), down_name))


DENSE_BODY = cat.Block.template(
    up_and_down(d, 'W^{Ud}', 'W^{Dd}'),
    title=text.DENSE_MLP_TITLE, fill_color=DENSE_COLOUR,
    description=text.DENSE_MLP_DESCRIPTION,
    references=(*FEED_FORWARD_REFERENCES, modeling_lines(448),
                configuration_lines(106, 110), checkpoint_config_lines(7),
                checkpoint_config_lines(24)))
DENSE_MLP = discovering_broadcasts.broadcast_block_over_axes(
    DENSE_BODY, (x,), ((0,),), DENSE_BOX)
DENSE_MLP_CONFIRMATION = discovering_broadcasts.confirm_broadcast_expansion(
    over((x,), DENSE_BODY), DENSE_MLP)

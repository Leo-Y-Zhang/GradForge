"""A gradient belongs to the numbers of the forward pass, whatever is written afterwards.

Each case computes something, then writes into an array it was computed from, then goes
backwards. The answer has to be the slope at the old numbers."""
import numpy as np
import pytest

from gradforge.nn import Linear
from gradforge.optim import SGD
from gradforge.tensor import Tensor

OPS = {
    "mul": lambda x: x * x,
    "mul by a constant": lambda x: x * Tensor([[3.0, 1.0], [2.0, 5.0]]),
    "pow": lambda x: x ** 3.0,
    "matmul": lambda x: x @ x,
    "exp": lambda x: x.exp(),
    "log": lambda x: x.log(),
    "tanh": lambda x: x.tanh(),
    "relu": lambda x: (x - 2.0).relu(),
    "relu of a leaf": lambda x: x.relu(),
    "a view, then mul": lambda x: x.reshape(4) * x.reshape(4),
    "transposed, then mul": lambda x: x.transpose() * x,
    "a slice, then mul": lambda x: x[0:1] * x[1:2],
    "divide": lambda x: 1.0 / x,
    "sum, then mul": lambda x: x.sum(axis=0) * x,
}


@pytest.mark.parametrize("name", OPS)
@pytest.mark.parametrize("write", ["into", "another array"])
def test_a_write_after_the_forward_pass_does_not_reach_the_gradient(name, write):
    old = np.array([[3.0, 1.5], [0.5, 2.5]])
    still = Tensor(old, requires_grad=True)
    OPS[name](still).sum().backward()

    x = Tensor(old, requires_grad=True)
    loss = OPS[name](x).sum()
    if write == "into":
        x.data[...] = [[-4.0, -7.0], [9.0, -8.0]]
    else:
        x.data = np.array([[-4.0, -7.0], [9.0, -8.0]])
    loss.backward()
    np.testing.assert_array_equal(x.grad, still.grad)


@pytest.mark.parametrize("name", OPS)
def test_a_computed_value_takes_no_other_array(name):
    y = OPS[name](Tensor([[3.0, 1.5], [0.5, 2.5]], requires_grad=True))
    of_constants = OPS[name](Tensor([[3.0, 1.5], [0.5, 2.5]]))
    for value in (y, of_constants):
        with pytest.raises(ValueError, match="computed"):
            value.data = np.array(value.data)


def test_another_array_for_a_leaf_is_copied_as_float64_and_has_the_same_shape():
    x, new = Tensor([[3.0, 1.0], [2.0, 5.0]], requires_grad=True), np.array([[1, 2], [3, 4]])
    loss = (x[np.array([0, 0, 1])] * 0.5).sum()
    x.data = new
    loss.backward()
    np.testing.assert_array_equal(x.grad, [[1.0, 1.0], [0.5, 0.5]])
    assert x.data.dtype == np.float64
    x.data = new = np.array([[1.0, 2.0], [3.0, 4.0]])       # of the right type already, and copied all the same
    new[...] = 9
    np.testing.assert_array_equal(x.data, [[1.0, 2.0], [3.0, 4.0]])
    for wrong in ([1.0, 2.0], [[1.0]], 1.0, [[1.0, 2.0, 3.0, 4.0]]):
        with pytest.raises(ValueError, match="shape"):
            x.data = wrong


def test_a_constant_a_mask_and_an_index_may_be_reused_as_well():
    x = Tensor([[3.0, 1.0], [2.0, 5.0]], requires_grad=True)
    factor, mask, rows = np.array([[2.0, 4.0]]), np.array([[True, False]]), np.array([0, 0])
    loss = (x * factor).sum() + x.masked_fill(mask, 0.0).sum() + x[rows].sum()
    factor[...], mask[...], rows[...] = 100.0, True, 1
    loss.backward()
    np.testing.assert_array_equal(x.grad, [[2.0 + 0 + 2, 4.0 + 1 + 2], [2.0, 4.0 + 1]])


def test_a_training_step_between_forward_and_backward_changes_nothing():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 3))
    layer, twin = Linear(3, 2, np.random.default_rng(1)), Linear(3, 2, np.random.default_rng(1))
    sgd = SGD(layer.parameters(), lr=0.5)
    first, second = layer(Tensor(x)), layer(Tensor(x))
    (first * first).sum().backward()
    sgd.step()
    sgd.zero_grad()
    (second * second).sum().backward()
    y = twin(Tensor(x))
    (y * y).sum().backward()
    np.testing.assert_array_equal(layer.weight.grad, twin.weight.grad)


def test_a_computed_value_cannot_be_written_to():
    x = Tensor([3.0], requires_grad=True)
    for y in (x * 2.0, x.reshape(1, 1), x[0:1], x.tanh()):
        with pytest.raises(ValueError, match="read-only"):
            y.data[...] = 0.0
    x.data[...] = 4.0  # a leaf stays open: training writes to it


def test_a_trained_tensor_leaves_the_callers_array_alone():
    start = np.array([1.0, 2.0])
    p = Tensor(start, requires_grad=True)
    (p * p).sum().backward()
    SGD([p], lr=0.1).step()
    np.testing.assert_array_equal(start, [1.0, 2.0])
    np.testing.assert_allclose(p.data, [0.8, 1.6])

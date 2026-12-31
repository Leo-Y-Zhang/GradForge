"""The checker itself gets checked.

Every other proof in this suite is only as good as gradcheck, so the one
thing it must never do is report success without having actually perturbed
the tensor it claims to have verified.
"""
import numpy as np
import pytest

from gradforge.gradcheck import gradcheck
from gradforge.tensor import Tensor
from helpers import const

TOL = 1e-6


def test_gradcheck_perturbs_non_contiguous_tensors():
    # A Tensor made from a transposed array keeps that order in memory, and no
    # flattening reshape of it can be a view, so reshape(-1) returns a COPY.
    # Perturbing that copy never reaches the computation: the numeric
    # gradient comes out identically zero, which either raises a bogus
    # failure or -- where the true gradient is small -- passes while having
    # verified nothing at all.
    rng = np.random.default_rng(60)
    base = rng.normal(size=(3, 4))
    x = Tensor(base.T, requires_grad=True)
    assert not np.shares_memory(x.data.reshape(-1), x.data)  # the trap
    c = const(rng, (4, 3))
    assert gradcheck(lambda: (x * c).sum(), [x], tol=TOL) < TOL


def _scaled_exp(x, factor):
    """exp(x), with a backward rule that is off by `factor`."""
    out = x.exp()

    def backward():
        x._accum(out.grad * out.data * factor)

    out._backward = backward
    return out


def test_gradcheck_rejects_a_wrong_derivative():
    # The other half of the contract: every passing test in this suite means
    # something only if a wrong backward rule makes gradcheck raise. A
    # 1e-4 relative error is far below anything a sign or indexing bug
    # produces, and still two orders of magnitude over the tolerance.
    rng = np.random.default_rng(61)
    x = Tensor(rng.normal(size=(2, 3)), requires_grad=True)
    c = const(rng, (2, 3))
    assert gradcheck(lambda: (_scaled_exp(x, 1.0) * c).sum(), [x], tol=TOL) < TOL
    with pytest.raises(AssertionError, match="gradcheck failed"):
        gradcheck(lambda: (_scaled_exp(x, 1.0 + 1e-4) * c).sum(), [x], tol=TOL)


@pytest.mark.parametrize("size", [1e-3, 1e-5, 1e-7, 1e-9])
def test_gradcheck_rejects_a_tiny_gradient_with_the_wrong_sign(size):
    # Next to a gradient of ordinary size. The error used to be measured against at least 1,
    # so everything below half a millionth passed, whatever its sign.
    weights = np.array([1.0, size])
    x = Tensor(np.array([0.3, 0.7]), requires_grad=True)

    def fn(sign):
        out = x._make((weights * x.data).sum(), (x,), None)
        out._backward = lambda: x._accum(out.grad * weights * [1.0, sign])
        return out

    assert gradcheck(lambda: fn(1.0), [x], tol=TOL) < TOL
    with pytest.raises(AssertionError, match="gradcheck failed at element 1"):
        gradcheck(lambda: fn(-1.0), [x], tol=TOL)


def test_gradcheck_accepts_a_small_gradient_on_a_sharp_curve():
    # Two points alone miss this slope of 0.001 by h * h * 10,000, a thousandth of it.
    x = Tensor(np.array([0.0, 1e-6]), requires_grad=True)
    assert gradcheck(lambda: (x ** 3.0 * 1e4 + x * 1e-3).sum(), [x], tol=TOL) < TOL


def test_gradcheck_allows_for_the_rounding_of_a_large_loss():
    # With a loss of 10,000 a difference is only good to about a ten-millionth.
    x = Tensor(np.array([1e-3, 2e-3, 5e-3]), requires_grad=True)
    assert gradcheck(lambda: (x * x).sum() + 1e4, [x], tol=TOL) < TOL


@pytest.mark.parametrize("samples", [0, -1])
def test_gradcheck_rejects_non_positive_sample_counts(samples):
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    with pytest.raises(ValueError, match="max_elems must be positive"):
        gradcheck(lambda: _scaled_exp(x, 2.0).sum(), [x],
                  rng=np.random.default_rng(62), max_elems=samples)


@pytest.mark.parametrize("samples", [1, 3, 6])
def test_gradcheck_sampling_catches_a_wrong_derivative(samples):
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    with pytest.raises(AssertionError, match="gradcheck failed"):
        gradcheck(lambda: _scaled_exp(x, 2.0).sum(), [x],
                  rng=np.random.default_rng(62), max_elems=samples)


def test_gradcheck_refuses_a_gradient_of_the_wrong_shape():
    # A backward rule that forgets to sum over a broadcast axis leaves a (3,)
    # tensor holding a (2, 3) gradient. Here the first row is exactly the true
    # gradient and the second is zero, so a comparison by flat index -- which
    # only ever reads the first three entries -- would report a pass.
    x = Tensor(np.array([0.5, -1.0, 2.0]), requires_grad=True)

    def fn():
        out = x * 1.0

        def backward():
            g = np.zeros((2, 3))
            g[0] = out.grad
            x._accum(g)

        out._backward = backward
        return out.sum()

    with pytest.raises(AssertionError, match="shape"):
        gradcheck(fn, [x], tol=TOL)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_gradcheck_rejects_a_non_finite_gradient(bad):
    # NaN compares false with everything, so a check written as
    # `error >= tol` lets a NaN gradient through as a pass -- and an infinite
    # one too, since inf/inf is NaN. The loss here is finite everywhere.
    x = Tensor(np.array([0.5, -1.0, 2.0]), requires_grad=True)

    def fn():
        out = x * 1.0

        def backward():
            x._accum(out.grad * bad)

        out._backward = backward
        return out.sum()

    with pytest.raises(AssertionError, match="gradcheck failed"):
        gradcheck(fn, [x], tol=TOL)


def test_gradcheck_refuses_to_pass_when_there_is_nothing_to_compare():
    # Returning 0.0 here would read as perfect agreement.
    with pytest.raises(ValueError, match="nothing to compare"):
        gradcheck(lambda: Tensor(1.0), [])
    empty = Tensor(np.zeros((0, 3)), requires_grad=True)
    with pytest.raises(ValueError, match="nothing to compare"):
        gradcheck(lambda: empty.sum(), [empty])


def test_gradcheck_takes_a_one_element_loss_of_any_shape():
    # numpy no longer turns a (1, 1) array into a float.
    x = Tensor(np.full((1, 1), 0.7), requires_grad=True)
    assert gradcheck(lambda: x * x, [x]) < 1e-6

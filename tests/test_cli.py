"""The one-command proof has to fail when a gradient is wrong.

`gradforge gradcheck` is what the README points a sceptical reader at, so its
exit status is the claim: 0 only when every analytic gradient agrees with the
numerical one, non-zero as soon as one does not.
"""
import numpy as np
import pytest

from gradforge.__main__ import main
from gradforge.tensor import Tensor


def test_gradcheck_command_passes_on_the_real_engine(capsys):
    assert main(["gradcheck"]) == 0
    assert "FAILED" not in capsys.readouterr().out


def test_gradcheck_command_exits_nonzero_on_a_wrong_gradient(monkeypatch, capsys):
    def tanh_with_a_sign_error(self):
        out = self._make(np.tanh(self.data), (self,), None)

        def backward():
            self._accum(out.grad * (1.0 + out.data * out.data))

        out._backward = backward if out.requires_grad else None
        return out

    monkeypatch.setattr(Tensor, "tanh", tanh_with_a_sign_error)
    assert main(["gradcheck", "--skip-model"]) == 1
    out = capsys.readouterr().out
    assert "tanh" in out and "FAILED" in out


def test_gradcheck_command_checks_relu_on_both_sides_of_the_kink(monkeypatch, capsys):
    # relu checked only on positive inputs exercises the identity half, and
    # the model uses gelu, so a backward that never zeroes negative inputs
    # would pass the whole command.
    def relu_that_never_zeroes(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), None)

        def backward():
            self._accum(out.grad)

        out._backward = backward if out.requires_grad else None
        return out

    monkeypatch.setattr(Tensor, "relu", relu_that_never_zeroes)
    assert main(["gradcheck", "--skip-model"]) == 1
    out = capsys.readouterr().out
    assert "relu" in out and "FAILED" in out


@pytest.mark.parametrize("method, case", [
    ("__add__", "add"), ("__mul__", "mul"), ("__neg__", "neg"),
    ("__pow__", "pow (scalar exponents)"), ("__matmul__", "matmul"),
    ("exp", "exp"), ("log", "log"), ("tanh", "tanh"), ("relu", "relu"),
    ("sum", "sum(axis=1)"), ("reshape", "reshape"), ("transpose", "transpose"),
    ("__getitem__", "getitem (repeated rows)"), ("masked_fill", "masked_fill"),
])
def test_gradcheck_command_catches_a_gradient_sent_to_the_wrong_elements(
        monkeypatch, capsys, method, case):
    # Every value in this gradient is right and every one is in the wrong
    # place. Reduced with a plain .sum() the incoming gradient is all ones,
    # which looks the same in any order, so the mistake cannot be seen.
    real = getattr(Tensor, method)

    def misrouted(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        inner = out._backward

        def backward():
            grad = out.grad
            out.grad = np.flip(grad, 0) if grad.ndim else grad
            inner()
            out.grad = grad

        out._backward = backward if inner is not None else None
        return out

    monkeypatch.setattr(Tensor, method, misrouted)
    assert main(["gradcheck", "--skip-model"]) == 1
    line = next(ln for ln in capsys.readouterr().out.splitlines()
                if ln.startswith(f"  {case:<28} "))
    assert "FAILED" in line


def test_gradcheck_command_catches_a_transpose_undone_by_the_same_permutation(
        monkeypatch, capsys):
    # Swapping two axes is its own inverse, so a backward that reapplies the
    # permutation instead of inverting it is right for every such transpose.
    def transpose_reapplied(self, *axes):
        out = self._make(self.data.transpose(axes), (self,), None)

        def backward():
            self._accum(out.grad.transpose(axes))

        out._backward = backward if out.requires_grad else None
        return out

    monkeypatch.setattr(Tensor, "transpose", transpose_reapplied)
    assert main(["gradcheck", "--skip-model"]) == 1
    out = capsys.readouterr().out
    assert "transpose" in out and "FAILED" in out

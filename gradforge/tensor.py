"""Reverse-mode autograd over numpy arrays.

A Tensor wraps a float64 ndarray and records, for every operation, a closure
that knows how to push gradient back to the operation's inputs. backward()
topologically sorts the recorded graph and runs the closures in reverse.

numpy is used only for array arithmetic. Every derivative rule here is
hand-written and verified by central-difference tests in tests/.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

__all__ = ["Tensor"]


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum `grad` down to `shape`, undoing numpy broadcasting.

    If a forward op broadcast an input from `shape` up to grad.shape, the
    input's gradient is the sum of grad over every broadcast axis.
    """
    if grad.shape == shape:
        return grad
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, s in enumerate(shape) if s == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)


def _is_basic_index(idx) -> bool:
    """True if idx uses only ints/slices/Ellipsis/None (no duplicate risk)."""
    items = idx if isinstance(idx, tuple) else (idx,)
    return all(
        isinstance(i, (int, np.integer, slice)) or i is Ellipsis or i is None
        for i in items
    )


class Tensor:
    __slots__ = ("_data", "grad", "requires_grad", "_backward", "_prev")

    # Opt out of numpy's ufunc dispatch, so `ndarray * Tensor` returns
    # NotImplemented and Python falls through to Tensor.__rmul__, instead of
    # numpy building an object array of detached per-element Tensors.
    __array_ufunc__ = None

    def __init__(self, data, requires_grad: bool = False):
        if isinstance(data, Tensor):
            data = data.data
        # A tensor that is trained gets written to: not into the caller's array.
        self._data = (np.array if requires_grad else np.asarray)(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._backward = None
        self._prev: tuple = ()

    # ------------------------------------------------------------------ infra

    @property
    def data(self) -> np.ndarray:
        return self._data

    @data.setter
    def data(self, new):
        """Another array of the same shape, copied. Not for a computed value: a gradient may rest on it."""
        if new is self._data:       # `x.data -= step` has written into the array already
            return
        if not self._data.flags.writeable:      # see _make
            raise ValueError("a computed or read-only value takes no other array")
        new = np.array(new, dtype=np.float64)
        if new.shape != self._data.shape:
            raise ValueError(f"an array of shape {new.shape} for a tensor of shape {self._data.shape}")
        self._data = new

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    @staticmethod
    def _wrap(other) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other)

    def _accum(self, g: np.ndarray) -> None:
        self.grad = np.array(g) if self.grad is None else self.grad + g

    def _now(self) -> np.ndarray:
        """The numbers of this moment, for a backward rule or a view to keep.

        Training writes into its parameters, and a caller may reuse an array.
        A gradient belongs to the numbers of the forward pass, so those of a
        leaf are copied. Computed ones cannot be written to (see _make)."""
        return self.data if self._backward is not None else np.array(self.data)

    def _make(self, data, prev, backward) -> "Tensor":
        out = Tensor(data)
        out.data.flags.writeable = False
        if any(p.requires_grad for p in prev):
            out.requires_grad = True
            out._prev = tuple(prev)
            out._backward = backward
        return out

    def detach(self) -> "Tensor":
        return Tensor(self.data)

    def backward(self, grad=None) -> None:
        if grad is None:
            if self.data.size != 1:
                raise ValueError("backward() without an explicit grad needs a scalar")
            grad = np.ones_like(self.data)
        # iterative topological sort (no recursion-depth surprises)
        topo, visited, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in visited:
                    stack.append((child, False))
        # Gradient on an intermediate node is transient state from one pass.
        # Leaving it in place makes a second backward over the same graph
        # accumulate on top of the first and hand the leaves a larger number
        # than the derivative, so clear the interior before starting. Leaves
        # (no _backward) are untouched: accumulating there is the point.
        for node in topo:
            if node._backward is not None:
                node.grad = None
        self.grad = np.asarray(grad, dtype=np.float64).reshape(self.data.shape)
        for node in reversed(topo):
            if node._backward is not None and node.grad is not None:
                node._backward()

    # ------------------------------------------------------------- arithmetic

    def __add__(self, other):
        other = self._wrap(other)
        out = self._make(self.data + other.data, (self, other), None)

        def backward():
            if self.requires_grad:
                self._accum(_unbroadcast(out.grad, self.data.shape))
            if other.requires_grad:
                other._accum(_unbroadcast(out.grad, other.data.shape))

        out._backward = backward if out.requires_grad else None
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        a, b = self._now(), other._now()
        out = self._make(a * b, (self, other), None)

        def backward():
            if self.requires_grad:
                self._accum(_unbroadcast(out.grad * b, a.shape))
            if other.requires_grad:
                other._accum(_unbroadcast(out.grad * a, b.shape))

        out._backward = backward if out.requires_grad else None
        return out

    def __neg__(self):
        out = self._make(-self.data, (self,), None)

        def backward():
            self._accum(-out.grad)

        out._backward = backward if out.requires_grad else None
        return out

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __rsub__(self, other):
        return self._wrap(other) + (-self)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return self * (other ** -1.0)
        return self * (1.0 / other)

    def __rtruediv__(self, other):
        return (self ** -1.0) * other

    def __pow__(self, p):
        if not isinstance(p, (int, float)):
            raise TypeError("Tensor ** exponent must be a Python scalar")
        x = self._now()
        out = self._make(x ** p, (self,), None)

        def backward():
            if p == 0:
                # x ** 0 is constant. The general rule would evaluate
                # 0 * x ** -1, which is 0 * inf = NaN wherever x is 0.
                self._accum(np.zeros_like(x))
            else:
                self._accum(out.grad * p * x ** (p - 1))

        out._backward = backward if out.requires_grad else None
        return out

    __radd__ = __add__
    __rmul__ = __mul__

    def __matmul__(self, other):
        other = self._wrap(other)
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError("matmul needs tensors with ndim >= 2")
        a, b = self._now(), other._now()
        out = self._make(a @ b, (self, other), None)

        def backward():
            if self.requires_grad:
                ga = out.grad @ b.swapaxes(-1, -2)
                self._accum(_unbroadcast(ga, a.shape))
            if other.requires_grad:
                gb = a.swapaxes(-1, -2) @ out.grad
                other._accum(_unbroadcast(gb, b.shape))

        out._backward = backward if out.requires_grad else None
        return out

    # ------------------------------------------------------------ elementwise

    def exp(self):
        out = self._make(np.exp(self.data), (self,), None)

        def backward():
            self._accum(out.grad * out.data)

        out._backward = backward if out.requires_grad else None
        return out

    def log(self):
        x = self._now()
        out = self._make(np.log(x), (self,), None)

        def backward():
            self._accum(out.grad / x)

        out._backward = backward if out.requires_grad else None
        return out

    def tanh(self):
        out = self._make(np.tanh(self.data), (self,), None)

        def backward():
            self._accum(out.grad * (1.0 - out.data * out.data))

        out._backward = backward if out.requires_grad else None
        return out

    def relu(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), None)

        def backward():
            self._accum(out.grad * (out.data > 0.0))

        out._backward = backward if out.requires_grad else None
        return out

    # -------------------------------------------------------------- reduction

    def sum(self, axis=None, keepdims=False):
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), None)

        def backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.data.shape))

        out._backward = backward if out.requires_grad else None
        return out

    def mean(self, axis=None, keepdims=False):
        s = self.sum(axis=axis, keepdims=keepdims)
        # Count the reduced elements from the shape: size // s.size breaks
        # when either side is empty, e.g. (3, 0) averaged over axis 0.
        if axis is None:
            n = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            n = int(np.prod([self.data.shape[a] for a in axes]))
        # An empty reduction has no mean; numpy gives NaN there, not an error.
        return s * (1.0 / n if n else np.nan)

    # ------------------------------------------------------------------ shape

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._make(self._now().reshape(shape), (self,), None)

        def backward():
            self._accum(out.grad.reshape(self.data.shape))

        out._backward = backward if out.requires_grad else None
        return out

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        perm = axes if axes else tuple(range(self.data.ndim))[::-1]
        out = self._make(self._now().transpose(perm), (self,), None)
        # numpy has validated perm; normalise negative axes before inverting
        # it, or argsort puts -1 before 0 and backward permutes wrongly.
        inv = tuple(np.argsort([ax % self.data.ndim for ax in perm]))

        def backward():
            self._accum(out.grad.transpose(inv))

        out._backward = backward if out.requires_grad else None
        return out

    # --------------------------------------------------------------- indexing

    def __getitem__(self, idx):
        idx = deepcopy(idx)
        out = self._make(self._now()[idx], (self,), None)

        def backward():
            g = np.zeros_like(self.data)
            if _is_basic_index(idx):
                g[idx] += out.grad
            else:
                # scatter-add: duplicate indices must ACCUMULATE gradient,
                # plain assignment would silently keep only the last one
                np.add.at(g, idx, out.grad)
            self._accum(g)

        out._backward = backward if out.requires_grad else None
        return out

    def masked_fill(self, mask, value: float):
        # A Tensor is an opaque object to numpy, which would read the whole
        # of it as one truthy scalar and fill every element.
        if isinstance(mask, Tensor):
            mask = mask.data
        mask = np.array(mask, dtype=bool)
        out = self._make(np.where(mask, value, self.data), (self,), None)

        def backward():
            self._accum(_unbroadcast(np.where(mask, 0.0, out.grad), self.data.shape))

        out._backward = backward if out.requires_grad else None
        return out

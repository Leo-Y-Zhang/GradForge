"""The whole GPT against the same model written out in plain numpy, one position at a time.

A gradient check compares a formula with its own slope, so a wrong formula passes it. With GELU
off by a digit, without positions or without a shortcut the gradients stay right and the model
still learns; only a second, independent calculation of the output can tell."""
import numpy as np
import pytest

from gradforge.nn import GPT
from gradforge.optim import Adam
from gradforge.sample import generate
from gradforge.tensor import Tensor


def norm(x, layer):
    return (x - x.mean()) / np.sqrt(x.var() + 1e-5) * layer.gamma.data + layer.beta.data


def linear(x, layer):
    return x @ layer.weight.data + layer.bias.data


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))


def attend(rows, attn, heads):
    """The last of these rows looks at all of them, one head after another."""
    q, k, v = np.split(np.array([linear(r, attn.qkv) for r in rows]), 3, axis=1)
    size = q.shape[1] // heads
    out = []
    for h in range(heads):
        part = slice(h * size, (h + 1) * size)
        score = np.array([q[-1, part] @ key[part] for key in k]) / np.sqrt(size)
        weight = np.exp(score - score.max())
        out.append((weight / weight.sum()) @ v[:, part])
    return linear(np.concatenate(out), attn.proj)


def plain_gpt(model, ids):
    rows = [model.tok.weight.data[i] + model.pos.data[t] for t, i in enumerate(ids)]
    for block in model.blocks:
        seen = [norm(r, block.ln1) for r in rows]
        rows = [r + attend(seen[:t + 1], block.attn, model.config["n_head"])
                for t, r in enumerate(rows)]
        rows = [r + linear(gelu(linear(norm(r, block.ln2), block.mlp.fc)), block.mlp.proj)
                for r in rows]
    return np.array([norm(r, model.ln_f) @ model.head.weight.data for r in rows])


@pytest.mark.parametrize("length", [1, 4, 9])  # 9 is the longest; a sample starts with short ones
def test_the_gpt_computes_what_plain_numpy_computes(length):
    model = GPT(vocab_size=11, block_size=9, d_model=12, n_layer=2, n_head=3, seed=2)
    rng = np.random.default_rng(3)
    for p in model.parameters():  # weights of ordinary size, so that no term is too small to see
        p.data[...] = rng.normal(0.0, 0.5, p.data.shape)
    ids = rng.integers(0, 11, (2, length))
    want = np.array([plain_gpt(model, row) for row in ids])
    np.testing.assert_allclose(model.forward(ids).data, want, rtol=1e-9)


def test_adam_adds_eps_after_the_square_root():
    # a gradient as small as eps moves the weight by half the learning rate
    p = Tensor([0.0], requires_grad=True)
    opt = Adam([p], lr=0.01, eps=1e-8)
    (p * 1e-8).sum().backward()
    opt.step()
    np.testing.assert_allclose(p.data, [-0.005], rtol=1e-6)


class Fixed:
    """A model that always expects `b` after the last letter, and `a` everywhere before it."""
    block_size = 4

    def forward(self, idx):
        logits = np.zeros((1, idx.shape[1], 2))
        logits[0, :, 0] = 1.0
        logits[0, -1] = [0.0, 1.0]
        return Tensor(logits)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_letters_are_drawn_from_the_last_position_at_the_temperature_asked_for(temperature):
    text = generate(Fixed(), ["a", "b"], prompt="aaaa", tokens=4000, temperature=temperature)
    expected = 1 / (1 + np.exp(-1 / temperature))
    assert abs(text[4:].count("b") / 4000 - expected) < 0.03


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_a_temperature_that_means_nothing_is_refused(temperature):
    with pytest.raises(ValueError, match="temperature"):
        generate(Fixed(), ["a", "b"], prompt="a", tokens=1, temperature=temperature)

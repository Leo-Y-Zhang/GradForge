"""The training pipeline around the engine: batches in, checkpoints out.

Gradient checks cannot see either. A batch whose targets are not the inputs
shifted by one trains a model on the wrong task with perfectly correct
gradients, and a checkpoint that does not restore its weights makes the
README's sample irreproducible while every other test stays green.
"""
import json

import numpy as np
import pytest

from gradforge.data import get_batch
from gradforge.nn import GPT
from gradforge.sample import generate
from gradforge.train import load_checkpoint, save_checkpoint


def test_targets_are_the_inputs_shifted_one_character_ahead():
    ids = np.arange(200)  # id == position, so a window's contents name its offset
    x, y = get_batch(np.random.default_rng(0), ids, block_size=16, batch_size=64)
    assert x.shape == y.shape == (64, 16)
    assert (np.diff(x, axis=1) == 1).all()  # each row is one contiguous window
    assert (y == x + 1).all()               # and each target is the next id


def test_get_batch_with_exactly_one_window():
    ids = np.arange(5)
    x, y = get_batch(np.random.default_rng(0), ids, block_size=4, batch_size=3)
    assert np.array_equal(x, np.tile(ids[:-1], (3, 1)))
    assert np.array_equal(y, np.tile(ids[1:], (3, 1)))


def test_get_batch_can_reach_every_window_including_the_last():
    ids = np.arange(8)
    x, y = get_batch(np.random.default_rng(0), ids, block_size=4, batch_size=64)
    assert np.array_equal(np.unique(x[:, 0]), np.arange(4))
    assert x.shape == y.shape == (64, 4)
    assert np.array_equal(y, x + 1)


def test_checkpoint_round_trip_restores_every_parameter(tmp_path):
    chars = list("abcdefg")
    model = GPT(vocab_size=7, block_size=8, d_model=16, n_layer=2, n_head=2, seed=5)
    rng = np.random.default_rng(0)
    for p in model.parameters():
        # values no freshly initialised GPT(seed=5) could have, so a loader
        # that skipped the weights would be caught
        p.data[...] = rng.normal(size=p.data.shape)
    path = str(tmp_path / "model.npz")
    save_checkpoint(path, model, chars)

    loaded, loaded_chars = load_checkpoint(path)
    assert loaded_chars == chars
    assert loaded.config == model.config
    for a, b in zip(model.parameters(), loaded.parameters(), strict=True):
        assert np.array_equal(a.data, b.data)
    idx = rng.integers(0, 7, (2, 8))
    assert np.array_equal(loaded.forward(idx).data, model.forward(idx).data)


def test_a_checkpoint_is_written_to_the_exact_path_given(tmp_path):
    # np.savez adds ".npz" to a name without it, and training then reports a
    # checkpoint at a path where there is none.
    path = tmp_path / "model"
    save_checkpoint(str(path), GPT(2, 4, d_model=8, n_layer=1, n_head=2), ["a", "b"])
    assert [p.name for p in tmp_path.iterdir()] == ["model"]
    assert load_checkpoint(str(path))[1] == ["a", "b"]


def test_a_model_file_that_does_not_fit_is_refused(tmp_path):
    # numpy stretches a row of 4 over a weight of 3 by 4 without a word
    good = str(tmp_path / "good.npz")
    save_checkpoint(good, GPT(3, 4, d_model=8, n_layer=1, n_head=2), ["a", "b", "c"])
    with np.load(good) as z:
        weights = dict(z)
    last = max(int(k[1:]) for k in weights if k != "meta")
    row = {**weights, "p0": weights["p0"][:1]}
    more = {**weights, f"p{last + 1}": weights["p0"]}
    fewer = {k: v for k, v in weights.items() if k != f"p{last}"}
    letters = json.loads(bytes(weights["meta"]).decode("utf-8"))
    letters["chars"] = ["a", "b"]
    short = {**weights, "meta": np.frombuffer(json.dumps(letters).encode("utf-8"), np.uint8)}
    for name, content in (("row", row), ("more", more), ("fewer", fewer), ("short", short)):
        path = str(tmp_path / f"{name}.npz")
        np.savez(path, **content)
        with pytest.raises(ValueError, match="model file"):
            load_checkpoint(path)


@pytest.mark.parametrize("prompt, message", [("a2b", "'2'"), ("", "at least one")])
def test_generate_says_what_is_wrong_with_a_prompt_it_cannot_use(prompt, message):
    model = GPT(2, 4, d_model=8, n_layer=1, n_head=2)
    with pytest.raises(ValueError, match=message):
        generate(model, ["a", "b"], prompt=prompt, tokens=1)

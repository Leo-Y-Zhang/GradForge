# GradForge

A reverse-mode autograd engine written from scratch, a tiny GPT built on top
of it, and a test suite that checks the gradients numerically at sampled points.

The only runtime dependency is numpy, used strictly as array arithmetic --
every derivative rule is hand-written and checked numerically at sampled
points using central differences, which provide evidence rather than proof. (Why numpy at all?
Nested-list tensors were measured at 62.6 Mflop/s on the development machine
versus numpy's 15.1 Gflop/s; training the demo model would take about four and
a half hours instead of three minutes. The measurement is in
[docs/DESIGN.md](docs/DESIGN.md).)

## What the tests check

The suite compares analytic gradients with numerical estimates and checks
concrete behavior:

| Claim | Test |
|---|---|
| Primitive gradients agree with numerical estimates at sampled points | Central-difference check on each primitive op (normalized error < 1e-6, float64), including broadcast operands reduced over negative axes, batched matmul, duplicate fancy indices, reused nodes, non-contiguous views and zero-size axes |
| Layer gradients agree with numerical estimates at sampled points | Same check through Linear, LayerNorm, Embedding (with repeated tokens), causal self-attention, MLP, a full block, and the whole GPT end to end |
| The whole model computes what it should | Its output equals a second version written in plain numpy, one position at a time (rtol=1e-9), for short and full-length texts, which sees a wrong formula whose gradient is right |
| Attention is causal in the tested cases | Perturb the last position, assert exact equality of earlier outputs, including with scores of magnitude > 1e12; gradients remain finite |
| A gradient belongs to the numbers of its forward pass | A write into a parameter, a constant, a mask or an index between forward and backward must not change the gradient; a computed value refuses the write, and giving it another array of the same shape changes nothing |
| Softmax/cross-entropy are stable | Logits of +-1e4 must give finite outputs and finite gradients (log-softmax's matches its closed form); the test also shows the naive formula overflowing there; `-inf` logits get exactly zero gradient |
| Training is deterministic | Same seed, two independent runs, exact float equality of every loss value |
| The gradients can actually learn | A 1-layer GPT must memorize a fixed batch to loss < 0.1 |
| Adam learns and uses bias correction in the tested cases | Reaches loss < 1e-6 on a seeded regression; separate tests check the bias-corrected first-step size, including a parameter that starts late |
| SGD+momentum matches a hand trace | Two steps match a hand-computed trace with rtol=0, atol=1e-12 |

## Run the checks yourself

Run the test suite with `python -m pytest -q` to check the table above.
The `gradforge gradcheck` command checks primitive gradients and sampled
model parameter gradients against central-difference estimates, and exits
non-zero if a checked gradient exceeds the tolerance:

```
pip install -e .

gradforge gradcheck      # checks gradients numerically at sampled points
gradforge train          # train the demo GPT; loss falls from ~4.9
gradforge sample         # generate from the checkpoint
gradforge bench          # the matmul throughput quoted above, on your machine
```

The command checks eighteen primitive cases and the full GPT loss at sampled
parameter elements, with a normalized error tolerance of `1e-6`. A wrong
gradient is seen down to about a billionth, where the rounding of the loss begins.

The suite also injects deliberately wrong derivatives and checks that both
`gradcheck` and the CLI reject them. For each of the fourteen hand-written
backward rules it also sends the right values to the wrong elements, and the
CLI has to notice.

## The demo model

A character-level GPT (2 layers, 4 heads, d_model 64, block size 64, ~113k
parameters) trained for 1500 Adam steps on a bundled 47 KB public-domain
excerpt of *Alice's Adventures in Wonderland* (Project Gutenberg ebook #11).
Training takes about three minutes on an ordinary CPU:

```
python -m gradforge.train --steps 1500 --out gradforge_model.npz
python -m gradforge.sample --checkpoint gradforge_model.npz --prompt "Alice " --tokens 320 --temperature 0.8 --seed 0
```

The run behind the sample below went from loss 4.8732 at step 1 to
**1.4440 at step 1500** (cross-entropy, nats/char; uniform over the 66-char
vocabulary would be 4.19), in 137 to 240 seconds on GitHub's Linux and
Windows runners. The two commands above gave the sample below character for
character on both systems, with numpy 2.2.1 and with 2.5.5 (shown
re-wrapped; the raw output ends in one long line). This is what ~113k
honest parameters buy you at that loss -- word-shaped Carroll pastiche,
not sense, and the README won't pretend otherwise:

```
Alice shad to it,
the she Mouse wore inticed little fillies get hand in and it were was or
soon to
try with to its that
think her hand herself, the was am teain so the lose to hooked to the
them she bot to her off it. "We this _I wonder, jull tho the
minisimtther sit, and a 'longet. Would you're _________________n_
am_______
```

(One more honest note: prompted with a bare newline instead, the model gave
the excerpt's `*  *  *  *` scene-divider rows rather than prose for 2 seeds
out of 20 -- it memorized the typography of its corpus along with the
words.)

## Layout

```
gradforge/tensor.py      the engine: Tensor, backward graph, every gradient rule
gradforge/functional.py  softmax, log_softmax, gelu, cross_entropy (composed)
gradforge/nn.py          Linear, LayerNorm, Embedding, attention, MLP, GPT
gradforge/optim.py       SGD with momentum, Adam
gradforge/gradcheck.py   the central-difference checker the tests are built on
gradforge/__main__.py    the gradforge command: gradcheck, train, sample, bench
gradforge/data.py        char codec + batching over the bundled excerpt
gradforge/train.py       bounded demo training (python -m gradforge.train)
gradforge/sample.py      text generation      (python -m gradforge.sample)
tests/                   numerical and behavioral checks (170 tests)
docs/DESIGN.md           architecture and the measured numpy decision
PRINCIPLES.md            promises, design rules, and what could be wrong unnoticed
```

## Install and run

```
pip install -e .[dev]
python -m pytest
```

Python 3.10+. Tests take a few seconds.

## What this deliberately is not

A real framework has a float32/mixed-precision path, GPU kernels, graph
memory management, operator fusion, a stable public API, and years of edge
cases. This has none of that: float64 on CPU, basic-plus-integer-array
indexing only, scalar exponents only, and a Tensor API just big enough for
the model it trains. The point is a numerically checked core that one person
can read end to end: 352 lines for the engine, 69 for the composed math,
161 for the layers, 65 for the optimizers, 95 for the gradient checker --
742 lines of source for a working, gradient-checked transformer.

## License

Proprietary source-available — see [LICENSE](LICENSE). You may read it, run it, and publish what you find, including a refutation. No reuse, modification, redistribution, or use as machine-learning training data.

The bundled Alice excerpt is public domain (typography normalized,
Project Gutenberg boilerplate removed).

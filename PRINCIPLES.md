# Principles
Checked: 2026-12-31

One page for the next person who changes this code, and for anyone asked to explain it.

## Product principles
- A small engine that computes gradients backwards through a calculation, and a small GPT built on it, short enough for
  one person to read from end to end.
- `gradforge gradcheck` compares every hand-written gradient rule with a measured slope and exits non-zero when one is
  off. That is evidence at sampled points, not a proof.
- The same seed gives the same losses, bit for bit, on the same machine and numpy version.
- numpy does the arithmetic and is the only thing needed at run time. No gradient is taken from a library.
- It is not a framework: 64-bit numbers on the processor only, no saving of memory, only the operations the model needs.
- The loss 1.4440 and the sample text in the README come from one long run by hand. No test compares them.

## Design principles
- A gradient rule is written by hand only for the basic operations in `gradforge/tensor.py`. Softmax, GELU, the layers
  and the loss are put together from them and get their gradients from the engine, `gradforge/functional.py`.
- Broadcasting is undone in one place, `_unbroadcast` in `gradforge/tensor.py`, not in every operation.
- An operation is checked with a different random weight on each output. With equal weights, right values in the wrong
  places would pass, `_weighted` in `gradforge/__main__.py`.
- The checker refuses when it has nothing to compare, when no gradient arrives, when the shape differs and when a number
  is not finite, `gradforge/gradcheck.py`.
- Chance comes only from a generator made from the seed and handed on, `gradforge/nn.py`, `gradforge/train.py`.

## Threat model
Worth protecting: the claim that the gradients are right. A network with a wrong gradient still learns, only worse, so a
falling loss proves little. Nobody attacks this. A model file is read without pickle, so it cannot bring code along; one
from a stranger can still ask for any amount of memory. Left out on purpose: speed, and safety for running as a service.

| What could go wrong | What stops it | Proof |
| :-- | :-- | :-- |
| A letter that comes twice in a text gets the gradient of only one of its places | Gradients are added up per index. Seen red with a plain `+=` on the index | `tests/test_ops_gradcheck.py::test_getitem_duplicate_fancy_indices`, `tests/test_layers_gradcheck.py::test_embedding_with_repeated_tokens` |
| The model sees the letter it has to guess. The loss gets very good and every gradient check stays right | The last letter is changed, and the earlier outputs must not move by one bit. Seen red with the mask one place too wide | `tests/test_layers_gradcheck.py::test_attention_is_causal`, `tests/test_pipeline.py::test_targets_are_the_inputs_shifted_one_character_ahead` |
| The checker itself lets a wrong gradient through: right values in wrong places, or NaN, which is never larger than a limit | Each of the 14 rules is given wrong places on purpose and the command has to notice; an error has to be below the limit, not just "not above" it. Seen red with that comparison turned round | `tests/test_cli.py::test_gradcheck_command_catches_a_gradient_sent_to_the_wrong_elements`, `tests/test_gradcheck.py::test_gradcheck_rejects_a_non_finite_gradient` |
| A layer computes the wrong thing and the gradient of that wrong thing is right, so every gradient check passes | Attention and LayerNorm are compared with plain numpy. Seen red with another scale in attention | `tests/test_layers_forward.py::test_causal_attention_matches_numpy`, `tests/test_layers_forward.py::test_layernorm_matches_numpy` |
| The same mistake in GELU, in the positions or in the shortcut past the MLP. All 106 earlier tests stayed green with each of them | The output of the whole GPT is compared with a second version in plain numpy, one position at a time, for texts of one letter, of a few and of the full length | `tests/test_whole_model.py::test_the_gpt_computes_what_plain_numpy_computes` |
| A gradient below one millionth has the wrong sign. The error was measured against at least 1, so the check passed it | It is measured against the gradient itself, and at least a thousandth. That needs a slope from four values instead of two. Seen red with the old measure. Below a billionth nothing is seen: that is the rounding of the loss | `tests/test_gradcheck.py::test_gradcheck_rejects_a_tiny_gradient_with_the_wrong_sign` |
| Numbers are changed between the calculation and `backward()`: x times x at 3, x then set to 4, gave 8 for 6. A training step changed the array the caller had made the tensor from | A backward rule keeps the numbers of the forward pass: those of a parameter, a constant, a mask or an index are copied, computed ones are read-only and take no other array. A tensor that is trained has its own array, and another one given to it has to have its shape and is copied as float64: an array of whole numbers turned the gradient of an index into zeros without a word. Seen red for 18 of 28 cases, and for all 15 about another array | `tests/test_moments.py` |
| A model file whose weight has the wrong shape is stretched to fit and loaded without a word: 3 by 4 filled from a row of 4 | A file with a weight missing, left over or of another shape is refused | `tests/test_pipeline.py::test_a_model_file_that_does_not_fit_is_refused` |

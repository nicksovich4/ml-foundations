# ml-foundations

Rebuilding core machine learning components from scratch, with tests and notes of what I learn along the way.

I use ML frameworks every day. For my own understanding, I am rebuilding them under the hood.

## Rules
- I hand write the code. No AI-generated code (except boilerplate is ok) and no copy/pasting from tutorials. 
- Every folder has a test.
- Every folder has a "What I got wrong" section.

## Log
| # | Built | Result | Folder |
|---|-------|--------|--------|
| 01 | A scalar autograd engine with backpropagation via topological sort, plus a small neural-net library (Neuron, Layer, MLP) and a gradient-descent training loop. | Gradients match PyTorch to within 1e-6, and an MLP trained on the two-moons dataset reaches 99% training accuracy and 100% accuracy on 50 held-out test points. | [01-micrograd](01-micrograd) |
| 02 | A character-level bigram language model trained on names, built two ways: by counting, and as a one-layer neural net trained with gradient descent. | Both reach a loss of about 2.45 (vs. 3.30 for uniform guessing); the neural net converges to the counting model, and held-out loss is within 0.004 of training loss. | [02-makemore](02-makemore) |
| 03 | Error bars for eval results: standard errors, confidence intervals, and paired tests for comparing two models. | Tested against scipy. 72% vs. 68% on 200 shared questions is not significant (exact McNemar p = 0.115); "100% on 50 test points" really means 93–100%. | [03-eval-stats](03-eval-stats) |
| 04 | A character-level MLP language model (Bengio et al., 2003): learned character embeddings, a tanh hidden layer, and 3 characters of context, trained with minibatches and proper train/dev/test splits. | Dev loss 2.264 ± 0.011 over 10 seeds (2.435 for the first version). A 10-dimensional embedding and learning-rate decay helped; a bigger hidden layer hurt at a fixed step budget. Test set not yet evaluated. | [04-makemore-mlp](04-makemore-mlp) |

## Run
```bash
uv sync
uv run pytest
```


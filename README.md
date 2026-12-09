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

## Run
```bash
uv sync
uv run pytest
```


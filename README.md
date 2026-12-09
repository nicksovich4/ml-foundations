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
| 01 | micrograd: scalar autograd + MLP | grads match PyTorch; moons 99% train / 100% test | [01-micrograd](01-micrograd) |

## Run
```bash
uv sync
uv run pytest
```


# Bigram model: counting

## Data
32,033 names; shortest 2 characters, longest 15.

## Counting bigrams
- Pad each name with a start/end token `.` (e.g. `.emma.`) and count consecutive pairs with `itertools.pairwise`, keyed by the pair, across the whole dataset.
- The start token lets the model learn which letters begin names (row `.`); the end token lets it learn when to stop (column `.`). Without it, sampling would never end.
- One token for both start and end → 27 symbols (26 letters + `.`), so a 27×27 count matrix: rows are the current character, columns the next. `.` sits at index 0.

Checks that passed:
- Tensor total = dict total = 228,146.
- `N[0, 0] == 0` (no empty names).
- Every one of the 729 cells matches the dict (`itertools.product(range(27), repeat=2)`, `counts.get(pair, 0)` for pairs never seen).

## Counts → probabilities (broadcasting)
`P = N.float(); P = P / P.sum(1, keepdim=True)`
- `P.sum(1, keepdim=True)` has shape (27, 1), a column, which broadcasts across each row: each row is divided by its own sum. ✓
- `P.sum(1)` has shape (27,); against a 27×27 matrix it lines up as (1, 27), a row, so column j is divided by row j's sum. No error, just wrong numbers.
- Rule: compare shapes from the right; size-1 or missing dimensions get stretched.

Example: C = [[1, 3], [2, 6]], row sums 4 and 8. With keepdim: [[1/4, 3/4], [2/8, 6/8]], rows sum to 1. Without: [[1/4, 3/8], [2/4, 6/8]], rows sum to 0.625 and 1.25.

## Sampling
- Start at index 0, draw the next index from that row with `torch.multinomial` and a seeded `torch.Generator`, stop when the draw is 0.
- My samples differ from Karpathy's despite the same seed. `torch.rand` matched him exactly, so the generator is fine; `multinomial` appears to differ between PyTorch versions. Seeds only reproduce within the same library version.
- Statistical check instead: 100,000 draws from row 0; biggest gap between empirical frequency and P = 0.0013. Expected noise for the most common first letter (p ≈ 0.14) is √(0.14·0.86/100,000) ≈ 0.0011, so this is consistent with correct sampling.
- Samples: cexze, momasurailezitynn, konimittain, llayn, ka. Each letter is plausible after the previous one, but the model has no memory beyond one character, so it can't track length or structure.

## What I got wrong
- Tried to subtract strings (`c - 'a'`); characters → numbers needs `ord()`.
- Used `c1` where I meant `c2`, and indexed the tensor with characters instead of integers.
- Panicked that `N[26, 26] = 45` meant a bug; after moving `.` to index 0, that cell is just `z`→`z`. Know your layout before diagnosing.
- `row.sum` without `()`, and assigned to the whole tensor instead of row `r` in the normalize loop.
- Said `P.sum(1)` has shape 1×27; it's (27,), which only acts like 1×27 when broadcast.
- Called a dict like a function (`itos(i)`), used `zip(range(27), range(27))` (only the diagonal), and would have hit KeyErrors for unseen pairs.
- Passed the whole matrix `P` to `multinomial` instead of row `P[0]`.
- Sampling loop drew a sample but never used it, so it stopped after one step.

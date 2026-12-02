# Nonogram solver — make.fun nonogram-solver-01-run-20261202

A nonogram (paint-by-numbers) solver in a single TypeScript file, run by
Node 22 as `node main.ts`. It reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` for every instance of a set.

Method: exact line solving by forward/backward dynamic programming,
propagated to a fixed point, then depth-first search settled at every
node by cell probing (try each unknown cell both ways; a value that
contradicts is ruled out, cells both trials agree on are set). Work is
budgeted in line solves, never by the clock, so two executions write
the same bytes.

Measured (grade-local on the kit's practice set + two freshly generated
sets from the published generator): 600,000–700,000 of 1,000,000
(6–7 of 10 puzzles solved), against the house baseline's 200,000–400,000
on the same sets. Whole-set wall time ~16 s of the 60 s budget.

# Plan: when does reuse break even if both sides use the same solver?

English translation of the plan that was locked on 2026-12-23 at 11:00 UTC, before the seed was drawn from the system's random source.

## Why
In the earlier experiments the per-law control was either too weak (stage 4: 31% solved within 256,000 evaluations) or too strong
(factorial experiment: its enumeration happened to try all 18 correct variables first). Neither shows what reuse itself is worth.

## Solver S* (`sstar.py`)
1. Find variables: enumerate combinations z of the raw variables from short to long and fit free smooth functions g(z) and r*g(z),
   single variables first, then pairs. A least-squares fit with k columns is charged k^2/36 evaluations. Limit: 150,000.
2. Run ordinary search with the raw variables plus the z found. Everything is charged.
3. With a library there is one extra step: the library's variables are tried first. They are accepted if they fit well enough, or if they
   clearly beat 10 random sets of the same kind. Otherwise the solver continues from scratch. Everything is charged.

Per-law solving = S* without a library. Reuse = S* with a library. Grammar, enumeration order, thresholds and search seeds are
the same. S* was tuned only on development laws, several times. The last change fixed a threshold that kept the reuse side from
recognising library variables. Nothing was changed after locking.

## Library and its cost
- Library = union of all variables accepted in step 1 on the 3 training laws. Acceptance looks only at the fit to data. It neither uses the
  true law nor requires that the equation is finally solved. Order: most frequent first, then shortest.
- If nothing is accepted, the library is empty and reuse equals per-law solving. C_b is still charged.
- The full cost of the 3 training laws is C_b. Trying the library on a test law, including failed trials, is part of C_r.

## Laws (all newly drawn)
- Generator of the factorial experiment: 24 blocks x 4 cells x 6 laws (3 training, 3 test).
- Generator of stage 4: 3 types, each with 15 training laws (5 sets of 3) and 12 test laws.
- Generation and rejection rules are unchanged and never look at search results.

## Arms and budget
Reuse, per-law solving, tuned ordinary search. At most 1,000,000 evaluations per law, reported at caps of 64,000, 256,000 and 1,000,000.
Success requires the law itself, not an approximation.

## Cost accounting
- C_b: cost of solving the 3 training laws with S*; unsolved laws are charged the cap.
- Accounting A (training is extra): N* = C_b / (C_d - C_r).
- Accounting B (the training laws are wanted anyway): compare the total cost of solving N laws in sequence.
- Both accountings and both metrics (truncated cost; mean success rate over budgets) are reported.

## Tests
1. Primary 1: saving per law, C_d - C_r at the 256,000 cap, averaged over the two shared cells.
2. Primary 2: difference of that saving between shared and unshared cells.

Unit: block (n = 24), paired differences, exact sign flips, two-sided, Holm correction, alpha = 0.05. The caps of 64,000 and
1,000,000 are sensitivity reports without tests. The three stage-4 types get estimates and intervals only.
- N* and its 95% bootstrap interval for every cell and type. Resamples with no positive saving count as "never breaks even"; they are not dropped.
- Prediction written beforehand: reuse can save only the cost of finding variables, not the search after they are found,
  so N* is about C_b / (difference in variable-finding cost).
- Threshold of 36 laws: the number of laws that shared the construction cost in stage 4. It is a convention, so N* and the full
  interval are always given.
- Verdict: "pays" if the upper limit of N* is at most 36; "does not pay" if the lower limit is above 36 or the saving is
  significantly not positive; otherwise "undecided". All three outcomes are published.

## Trial run
The pipeline was tried once with a discarded seed (1) to find errors and estimate time. Those laws are not part of the results.

## Stopping rule
One run only. Whatever the result, the solver is not changed, no difficulty is added and no laws are added.

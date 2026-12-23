# Earlier experiments

These experiments were run before the same-solver experiment. Each main round was locked before its searches. The break-even analysis in
`analysis/` was done afterwards, on stored results. Differences are in percentage points of success rate averaged over budgets.

| Experiment | Design | Outcome |
| --- | --- | --- |
| Stage 4, round 1 | 24 hand-picked laws, 3 system types | Did not beat warm starting (-2.8, p = 0.49) |
| Stage 4, round 2 | 36 generated laws, changed constructor | Beat all five controls; its per-law control was weak |
| Stage 5, round 1 | 40 laws from 8 textbook models | Old variables transferred to new types were 10 to 12 points worse than ordinary search; the constructor saved nothing |
| Stage 5, round 2 | 48 laws from 11 new textbook models, new constructor | Primary tests not passed (+0.5 against tuned ordinary search, p = 0.82) |
| Factorial | 24 blocks, shared or not x 1 or 2 variables | Sharing matters (+40.0, 28.1 to 51.8); no cell beat the strong per-law solver |

Round 2 of stage 4 changed the constructor, the laws and the budget range at once, after round 1 had been seen.
It is an extended validation, not an independent replication.

## Break-even numbers at a cap of 256,000 evaluations

| Data | Against ordinary search | Against per-law solving |
| --- | --- | --- |
| Stage 4, round 2 | 10.8 (8.5 to 14.5) | 9.5 (7.6 to 12.4) |
| Factorial, shared, 1 variable | 2.6 (2.0 to 3.3) | none |
| Factorial, shared, 2 variables | 19.2 (8.5 to 149) | none found (lower limit 237) |
| Factorial, not shared, 1 variable | none found (lower limit 257) | none |
| Factorial, not shared, 2 variables | none found (lower limit 59) | none |
| Stage 5, round 2 | 2.8 (1.1 to 24) | none found (lower limit 6.6) |

All numbers are in `analysis/breakeven.txt`. The controls differ in strength between experiments, which is why the same question gets
opposite answers here and why the same-solver experiment was run.

## Files
- `data/`: runs (`*.jsonl`), constructed libraries (`libraries*.json`, converted from pickle) and the original analysis outputs.
- `lock/`: hashes recorded before each round. They refer to the original files and include plans that are not in this repository.
- The source is in `../src/`: `stage4_scripts/` (with `stage5/s4/` as its engine), `stage5/`, `stage5_round2/` and `factorial/`.
  These scripts are kept as a record. Only the parts used by `experiment/` were tested in this layout.
- Stages 1 to 3 (search over several representations; noise) are not part of this study and are not included.

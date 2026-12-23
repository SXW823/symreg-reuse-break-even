# The same-solver experiment

| File | Purpose |
| --- | --- |
| `PLAN.md` | Plan, fixed before the seed was drawn (English translation) |
| `AMENDMENT1.md` | The one change made after locking, before any solving |
| `lock/` | Hashes of the locked files |
| `sstar.py` | The solver S*, used on both sides |
| `gen8.py`, `gen8b.py` | Draw the laws |
| `run8.py` | Run the solver (`solo`: without a library, `reuse`: with a library) |
| `analyze8.py` | The locked analysis |
| `recheck8.py` | Recomputation of the main numbers that shares no code with `analyze8.py` |
| `posthoc_types.py` | Checks added after the results were known: intervals with resampled libraries, and wall time |
| `derived_numbers.py` | Figures quoted in the paper that `analyze8.py` does not print |
| `rerun8.py` | Repeats a random sample of stored runs |
| `figure8.py` | Figure 1 |

`results/runs.jsonl` holds one line per run. Main fields: `sys` law, `arm` (`alone`, `reuse`, `rawbest` = tuned ordinary search),
`set` training set of the library, `hit` evaluations until the solution (-1 = none), `ok` accurate solution found, `exact` the solution
is the law itself, `fcost` cost of finding variables, `z` variables found, `raw` terms of the solution, `wall` seconds.
`fac.json` holds the laws of the 24 blocks. `s4.json` holds the laws of the chain, central-force and phase systems.

Names: `S1`, `S2` = shared, 1 or 2 variables per law; `U1`, `U2` = not shared; `b0` to `b23` = block; the last digit is the law
(0 to 2 training, 3 to 5 test).

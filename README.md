# When does reusing constructed variables pay off in symbolic regression?

An algorithm can construct helpful variables from a few laws and reuse them on other laws. How many laws must share those
variables before the cost of constructing them is recovered? This repository holds the code, data and analysis of a
break-even study on noise-free, synthetic dynamical laws. Failed constructions are counted, and negative results are included.

## Main result

Both sides use the same solver. The only difference is whether variables left by other laws are available.
Costs are counted in evaluations (one candidate equation fitted by least squares) and truncated at 256,000 per law (the main setting, fixed in advance).

| Laws | Break-even number of laws (95% interval) | Verdict |
| --- | --- | --- |
| Shared, 1 variable per law | 11.2 (6.2 to 24.5) | pays |
| Shared, 2 variables per law | 15.5 (10.5 to 24.4) | pays |
| Not shared, 1 variable | none found (lower limit 267) | does not pay |
| Not shared, 2 variables | none; reuse costs more | does not pay |
| Central-force systems | 12.3 (7.1 to 34.6) | pays, narrowly |
| Chain systems | 19.1 (6.9 to 492) | undecided |
| Phase systems | 9.1 (3.1 to no upper limit) | undecided |

"Pays" means that the upper limit is at most 36 laws. That threshold is a convention carried over from an earlier experiment.

Both primary tests passed. Averaged over the two shared cells, reuse was cheaper in all 24 paired blocks
(exact sign flips, two-sided, Holm-adjusted p = 2.4e-7).

![Net saving per law](figures/fig1_same_solver.png)

### Read this before quoting the numbers

- The break-even number is not a constant. It changes with the control, the budget cap and the metric. At a cap of
  1,000,000 evaluations the two shared cells are both undecided: 6.9 (2.3 to 37.1) and 26.9 (16.8 to 45.2).
- The mean saving depends on a few blocks. With one shared variable, 3 of 24 blocks give about 60% of it.
- Ordinary search is a misleading control. Against it, even laws that share nothing appear to break even
  (1.4 and 3.8 laws), because the solver finds variables by itself.
- One solver, written for this study, and synthetic laws without noise. No real data.
- Break-even analysis itself is not new. See, for example, the utility problem in explanation-based learning (Minton) and
  [Learning Amortization](https://github.com/jacksonjp0311-gif/learning-amortization).

## Layout

| Path | Content |
| --- | --- |
| `experiment/` | The locked experiment: plan, solver, runner, analysis, independent recomputation, all 1,449 runs |
| `src/` | Search engine, law generators and the source of the earlier experiments |
| `earlier/` | Data and break-even analysis of the earlier experiments, including the rounds that failed |
| `paper/` | The paper: LaTeX source, bibliography and PDF. `paper/make_assets.py` computes its tables and Figure 2 |
| `figures/` | All figures of the paper |

Start with `experiment/PLAN.md` and `experiment/results/analysis8.txt`. Earlier rounds are described in `earlier/README.md`.

## Reproduce

Python 3.13 on Linux x86-64, with `pip install -r requirements.txt`.

Analysis only, from the stored runs (about a minute):

```bash
cd experiment
python analyze8.py results res.json          # all numbers
python recheck8.py results                   # independent recomputation
python figure8.py results fig1.png
python rerun8.py results 24                  # re-run 24 random stored runs and compare
cd ..
python paper/make_assets.py                  # tables and Figure 2 of the paper
python earlier/analysis/breakeven.py earlier/data breakeven.json
python earlier/analysis/figure.py breakeven.json fig3.png
```

Full run (about one hour on 4 cores):

```bash
cd experiment && mkdir -p new
S=1675355987                                 # the seed of the study; choose another one for a replication
python gen8.py $S new 24 27                  # writes fac.json, then stops with a division by zero (see AMENDMENT1.md)
python gen8b.py $S new 27                    # writes s4.json
python run8.py solo $S new 100000            # resumable; ends with "ALL DONE"
python run8.py reuse $S new 100000
python analyze8.py new new/res.json
```

**Bit-for-bit reproduction needs the shipped `libsearch.so`**, which was compiled for a specific CPU family. The code refuses to run
with another build. If your machine reports an illegal instruction, delete the two `libsearch.so` files under
`src/stage5/s4/`, set `ALLOW_RECOMPILE=1` and run again (needs `g++`). Results are then valid but not identical run by run.

## Differences from the locked files

`experiment/lock/locked8_sha256.txt` lists the hashes taken before the seed was drawn. The files here differ from
the locked ones only in import paths (absolute paths replaced by relative ones), the optional `ALLOW_RECOMPILE` switch, the wording of a few comments, figure labels (including the names of the earlier experiments in Figure 3), and `PLAN.md`,
which is an English translation. After these changes, 24 randomly chosen stored runs were repeated and all were identical.

## Use of AI tools

The code, experiments and analysis were produced with the help of AI assistants (mainly Claude) under the author's direction.
The text of the paper was also written with their help. No AI system is an author.
The textbook model families of stage 5 were proposed by a separate AI assistant so that the constructor would be tested on families
it had not been tuned on.

## License

Code: MIT (`LICENSE`). Text, figures and data: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).

Shixiang Wang

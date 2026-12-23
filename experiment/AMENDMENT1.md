# Amendment 1 (2026-12-23, before any solving)

`gen8.py` crashed while drawing the laws of the stage-4 types: the force of one candidate phase law divides by zero at 0.
The locked rules already reject laws with a pole, but the program did not catch the exception.

Change: `gen8b.py` rejects such a candidate and is otherwise the same. Seed, generator and random stream are unchanged.
`fac.json` (24 blocks) had been written completely before the crash and was kept
(sha256 2d73b36750922bb1e02cb50b14cec6fb034ab105d39a8f688cb8278ea4f7d998).
The solver, the runner, the analysis and the plan were not changed.

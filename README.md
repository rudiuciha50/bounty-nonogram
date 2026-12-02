# bounty-nonogram

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rudiuciha50/bounty-nonogram/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/rudiuciha50/bounty-nonogram/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver. For each line it counts every layout its clue allows with two tables of
counts — one built left to right, one right to left — so a line costs cells x blocks instead of
the number of layouts. A cell filled in every layout is filled, one filled in none is empty. Rows
and columns are swept until the board stops changing, then the search branches on the line with
the fewest layouts left and undoes exactly what it wrote on the way back.

## Run it

```sh
node main.ts
```

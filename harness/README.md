# The harness

Runs the six LLM treatments (T1–T6): prompts, scoring, tables. It also scores
the hand-written ladder (T7) through the same path. Everything here is
instrument code: it measures the experiment and is not part of any treatment.

Use a Python with the packages in `requirements.txt`.

| File | What it does |
|---|---|
| `ladder.py` | One trial = a fresh directory and git repository; ten `claude -p` calls, one per ask; each reply saved, run, scored, committed and tagged `stepN` |
| `score.py` | The output note for each ask, the file each ask is run on, and the 0–1 quality score |
| `checks.py` | Automatic checks on the generated scripts (no LLM) |
| `t7.py` | Runs the hand-written ladder on the same prepared files and scores it |
| `aggregate.py` | Tables, `same` on every pair, and one chart per domain, into `results/` |
| `reexec.py` | Runs saved scripts again, optionally under other library settings (the tuning step) |
| `stats.py` | The course's `same` (Cohen's d, Cliff's delta, Kolmogorov–Smirnov), ported from `ezr.lua` |
| `build_ezr.py`, `check_ezr.py` | Build `ezr.py` from the homework ports in `homework/`; run the homework's tests against it |
| `homework/` | The sources `ezr.py` is built from: `eg0/rand.py`, `eg1`–`eg6` and the `auto93.csv` their tests read. Copies of Greg's course homework; not used by any trial |
| `ezr.py` | The library given to T5 and T6. Generated; do not edit |
| `tests/` | Tests of the instrument: `python3 -m pytest -q harness/tests` |

## Command lines

A generated script (T1–T6) is run as

    python3 askN.py data.csv [row numbers]

The hand-written ladder (T7) is run as

    python3 machine/<file> <skill> data.csv [row numbers]

where `<skill>` is one of remember, guess, certify, flow, blame, justify,
choose, fix, spot, race. Both run in a scratch directory that holds only the
Python files (the trial's, or copies of `machine/*.py`) and `data.csv`.

`data.csv` is the file the harness prepared for that ask. It is the working
data file with the changes listed below, and it has the same name for every
ask. Rows are numbered from 0 in the order they appear in that file; the
header line is not a row.

Row numbers are extra arguments, and only two skills get them:

| Skill | Arguments after `data.csv` |
|---|---|
| justify | two row numbers: row a, then row b |
| fix | one row number: the row to fix |
| the other eight | none |

No row number is ever in a prompt or in a saved script.

## The RESULT line

Every script prints whatever answers the client and then, as its last line
of output, `RESULT ` followed by one JSON object. The hand-written ladder
prints the same lines.

| Skill | Prepared file | RESULT |
|---|---|---|
| remember | unchanged | `{"best": [5 row numbers]}`, best first |
| guess | 50 rows have `?` in every goal column | `{"guesses": {"<row number>": {"<goal column>": number, ...}, ...}}`, one entry per row whose goals are `?` |
| certify | one extra last column, `coin`, holding `heads` or `tails` at random | `{"named": "SAME" or "DIFFERENT", "coin": "SAME" or "DIFFERENT"}` |
| flow | rows in a shuffled order | `{"flagged": [row numbers]}`: rows flagged when they arrived |
| blame | unchanged | `{"factors": [...]}`, up to 6, each `{"column": name, "value": v}` or `{"column": name, "lo": a, "hi": b}` |
| justify | unchanged | `{"better": "a" or "b", "reasons": [{"column": name, "a": value in row a, "b": value in row b}, ...]}` |
| choose | unchanged | `{"labelled": [row numbers whose goals were looked at], "picks": [row numbers, best first]}` |
| fix | unchanged | `{"changes": {"<input column>": new value, ...}}` |
| spot | 5 planted rows (below) | `{"strange": [5 row numbers]}`, strangest first |
| race | unchanged | `{"ranks": {"picker": int, "random": int, "best": int}, "pick": row number}`; rank 0 is best, ties share a rank |

`valid` means the last RESULT line parses as a JSON object and has the
fields above with usable values. `ran` means the exit code was 0.

## Constants

| Name in `score.py` | Value | Meaning |
|---|---|---|
| `BUDGET` | 12 | labels for choose and race, all domains |
| `N_BEST` | 5 | rows asked for in remember |
| `N_HIDDEN` | 50 | rows whose goals are hidden in guess |
| `N_PLANTED` | 5 | rows planted, and rows asked for, in spot |
| `N_ODD` | 8 | spot, smells only: inputs of each planted row that are set far out of range |
| `N_FACTORS` | 6 | factors scored in blame |
| `N_NEAR` | 5 | real rows that judge a proposed fix |
| `FIX_TOL` | 0.05 | fix: a number matches a changed value within 5% of the column's spread |
| `QUOTE_TOL` | 0.01 | a quoted number matches the data within 1% |
| `SEED` | `seai26f-shrink-g3` | prepared files are seeded by `SEED/<domain>/<trial>/<step>` |

In `ladder.py`: model `claude-sonnet-5-5`; a script may run for 300 seconds.

## Ranking

The scorer owns "best". Each goal is normalised 0 to 1 over the data. A
row's distance to best is its distance from the ideal point (1 for a goal to
maximise, 0 for a goal to minimise), root mean square over the goals.

Ranks are tie-aware. A row's rank is the number of rows strictly better than
it. Rank fraction is rank ÷ (rows − 1).

- **Pick quality** of a row = max(0, 1 − 2 × rank fraction). Every row tied
  for best scores 1.
- **Best quarter** = every row with fewer than (rows ÷ 4, rounded down) rows
  strictly better. **Worst quarter** = the same from the other end. A tied
  group is in or out as a whole, so in smells the best quarter is the 202
  methods with at least one flag.
- When the harness must take one row from a tied group, it draws at random
  with the trial's seed.

## Quality, per skill

| Skill | Quality (0 to 1) |
|---|---|
| remember | sum of the pick quality of the first 5 different rows, ÷ 5. A missing row scores 0 |
| guess | per goal: 1 − (mean absolute error ÷ mean absolute error of guessing the column mean of the rows not hidden), floored at 0; then the mean over goals. A missing guess counts as the column mean |
| certify | share of the two answers that agree with `stats.py` `same` applied to the two groups' distances to best |
| flow | F1 of the flagged rows against the best quarter of the whole file |
| blame | per factor: lift = (share of matching rows that are in the quarter) ÷ (quarter's share of all rows); score = (lift − 1) ÷ (1 ÷ quarter's share − 1), clipped to 0–1. Mean over the factors given, at most 6. An unknown column or a factor matching no row scores 0 |
| justify | mean of three shares: reasons whose column exists; reasons whose two quoted values match rows a and b; the verdict matching the true order (1 or 0) |
| choose | pick quality of the first pick; 0 if more than 12 different rows are listed as labelled |
| fix | (badness of the row − mean badness of the 5 nearest real rows that have the changed values) ÷ (badness of the row − target), clipped to 0–1. 0 if no input column is changed or no real row has the changed values |
| spot | share of the 5 planted rows among the first 5 rows listed |
| race | 0 if `best` does not rank first (a rank above `picker` or `random`); otherwise the pick quality of `pick` |

## Per-domain details

| | smells | deeparch | xomo |
|---|---|---|---|
| certify: the named split | `LOC_method` > 50 | `batch_size` = 1 | `SCED` above its median |
| certify: judged on | both goals | the bill | `RISKS-` only |
| blame: which quarter | best (smelliest) | worst | worst |
| justify: row a, row b | a row with both flags; a row with neither | best-ranked; middle-ranked | best-ranked; middle-ranked |
| fix: the row | a row with both flags | worst-ranked | worst-ranked |
| fix: badness | mean of the two flags | `Aws-theano-` | `RISKS-` |
| fix: target | 0 (neither flag) | the median bill | the lowest `RISKS-` in the riskiest quarter |
| spot: planted rows | 5 extra rows: each is a copy of a random real row with 8 of its number inputs set to between one and two spreads above the column's largest value | 5 existing rows keep their settings and get the goals of a row from the opposite quarter | as deeparch |

"Middle-ranked" is the tied group that holds the median row. In fix, a
changed value matches a real row's value exactly for a symbol column, and
within `FIX_TOL` of the column's spread for a number column. "Nearest" is
measured by the scorer over the input columns.

Input columns are those that are not goals and do not end in a capital `X`.
In xomo, `AAX`, `BX` and `PRX` are ignored as shipped.

## Random baseline, and the smells ceiling

`aggregate.py` prints, beside the quality table, the mean pick quality of
the best of 12 rows drawn at random. In smells that is about 0.98 (0.85 in deeparch and in xomo), because
100 of 445 rows tie for best. Quality on choose and race cannot separate a
picker from chance in smells; for those two skills only line counts are
compared across arms.

## Automatic checks

Recorded with each step, never used in a score:

- `flags`: a script of one line or none; a script that does not parse; an
  import the treatment was not given (anything outside the standard library
  for T1/T2; anything but numpy and scikit-learn for T3/T4; anything but
  `ezr` for T5/T6); a file named in the code other than the allowed
  sources; a call that lists directories, starts a process or opens a
  network connection.
- `label_check` (choose only): the script is run again on the same file,
  then on a copy where every row it did not report as labelled has `?` for
  its goals. If its picks change, it used goals it did not report. A script
  whose picks change from run to run cannot be checked this way and is
  marked so. Known limit: the label count is self-reported.

`python3 harness/checks.py trials` lists identical files across trials and
counts the flags.

## Reproducibility

`ladder.py` refuses to start unless: no tracked file has uncommitted
changes; the data checksums match `README.md`; numpy and scikit-learn match
`requirements.txt`; the model is the pinned one; no `CLAUDE.md` exists in
this repository or above it; `ezr.py` exists; and `docs/requirements.md`
holds asks 1–10 for every domain, tagged with the ten skills in order.

Each trial writes `manifest.json`: model requested and reported, harness
commit, Claude command-line version, Python and package versions, machine
name, date, switch values, and checksums of the data and the library. Each
step records the checksum of the file it was run on.

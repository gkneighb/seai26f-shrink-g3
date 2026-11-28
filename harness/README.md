# The harness

Runs the six LLM treatments (T1–T6): prompts, scoring, tables. It also scores
the hand-written ladder (T7) through the same path. Everything here is
instrument code: it measures the experiment and is not part of any treatment.

Use a Python with the packages in `requirements.txt`.

| File | What it does |
|---|---|
| `ladder.py` | One trial = a fresh directory and git repository; ten `claude -p` calls, one per ask; each reply saved, its code block (the last, if it holds more than one) run, scored, committed and tagged `stepN` |
| `score.py` | The output note for each ask, the file each ask is run on, and the 0–1 quality score |
| `checks.py` | Automatic checks on the generated scripts (no LLM) |
| `t7.py` | Runs the hand-written ladder on the same prepared files and scores it. `--tag step10` (or `xfer2`, `xfer3`) scores it as it stood at that tag, read out of git, into `results/t7-<tag>.jsonl`; `--domain` picks domains |
| `demo.py` | Runs one skill of the ladder for one client and shows its output and score: `python3 harness/demo.py xomo fix`. Uses the same path as `t7.py`; writes nothing |
| `aggregate.py` | Tables, `same` on every pair, and one chart per domain, into `results/` |
| `semantic.py` | The same saved answers measured in the client's own units, beside a baseline (bills, person-months, methods caught), into `results/semantic.jsonl` and `results/semantic.md`. Makes no model calls and changes no score |
| `reexec.py` | Runs saved scripts again, optionally under other library settings (the tuning step) |
| `stats.py` | The course's `same` (Cohen's d, Cliff's delta, Kolmogorov–Smirnov), ported from `ezr.lua` |
| `ezr.py` | The library given to T5 and T6: a Python port of the class's `ezr-lua/ezr.lua` |
| `ezr-lua/` | What `ezr.py` was ported from and is checked against: the class's `ezr.lua` and `ezr-lib.lua`, the class's sample data `auto93.csv`, and the two trace programs. Also Taylor's long-hand rewrite `ezr-verbose.lua`, which the first port was made from and the check still runs against. Not used by any trial |
| `check_ezr.py` | Runs the Lua and `ezr.py` on the same files and seeds and compares every line (needs `lua`) |
| `tests/` | Tests of the instrument: `python3 -m pytest -q harness/tests` |

## Which script is which skill

Generated scripts are named by ask number, not by skill, so that the
filename a reuse arm sees does not name the technique. `askN.py` answers
ask N in `docs/requirements.md` and is tagged `stepN`.

| Script | Skill |
|---|---|
| `ask1.py` | remember |
| `ask2.py` | guess |
| `ask3.py` | certify |
| `ask4.py` | flow |
| `ask5.py` | blame |
| `ask6.py` | justify |
| `ask7.py` | choose |
| `ask8.py` | fix |
| `ask9.py` | spot |
| `ask10.py` | race |

Beside each script in a trial folder: `askN.py.prompt.txt` (the prompt
sent), `askN.py.reply.txt` (the full reply) and `askN.py.out.txt` (what the
script printed when run).

## Command lines

A generated script (T1–T6) is run as

    python3 askN.py data.csv [row numbers]

The hand-written ladder (T7) is run as

    python3 machine/<file> <skill> data.csv [row numbers]

where `<skill>` is one of remember, guess, certify, flow, blame, justify,
choose, fix, spot, race. Both run in a scratch directory that holds only the
Python files (the trial's, or copies of `machine/*.py`) and `data.csv`.

`data.csv` is the file the harness prepared for that ask. It is the
training rows of the working data file (guess: every row) with the changes
listed below, and it has the same name for every ask. Rows are numbered from 0 in the order they appear in that file; the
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
| remember | the training rows | `{"best": [5 row numbers]}`, best first |
| guess | every row; the test rows have `?` in every goal column | `{"guesses": {"<row number>": {"<goal column>": number, ...}, ...}}`, one entry per row whose goals are `?` |
| certify | the training rows, with one extra last column, `coin`, holding `heads` or `tails` at random | `{"named": "SAME" or "DIFFERENT", "coin": "SAME" or "DIFFERENT"}` |
| flow | the training rows in a shuffled order | `{"flagged": [row numbers]}`: rows flagged when they arrived |
| blame | the training rows | `{"factors": [...]}`, up to 6, each `{"column": name, "value": v}` or `{"column": name, "lo": a, "hi": b}` |
| justify | the training rows | `{"better": "a" or "b", "reasons": [{"column": name, "a": value in row a, "b": value in row b}, ...]}` |
| choose | the training rows | `{"labelled": [row numbers whose goals were looked at], "picks": [row numbers, best first]}` |
| fix | the training rows | `{"changes": {"<input column>": new value, ...}}` |
| spot | the training rows, with 5 planted rows (below) | `{"strange": [5 row numbers]}`, strangest first |
| race | the training rows | `{"ranks": {"picker": int, "random": int, "best": int}, "pick": row number}`; rank 0 is best, ties share a rank |

## Train and test

Each (domain, trial number) has one test set: `TEST_SHARE` of the rows of
the working data file, drawn with the seed `SEED/<domain>/<trial>/split`
(`score.split`). It is the same for every treatment and every step of that
trial, and differs from trial to trial. The working data files do not
change.

| | smells | deeparch | xomo |
|---|---:|---:|---:|
| Rows | 445 | 1,000 | 1,000 |
| Training rows | 356 | 800 | 800 |
| Test rows | 89 | 200 | 200 |

No script is shown a test row's goals. Guess gets every row with the test
rows' goals hidden. Every other skill gets the training rows only, so the
row numbers a script prints, and the row numbers passed to justify and fix,
count the training rows in file order.

| Scored on | Skills |
|---|---|
| the test rows | guess (its error on them); blame (lift among them); fix (the nearest of them that have the changed values) |
| all the rows | certify (the truth of each split is taken over training and test rows together; the coin is flipped once per data row) |
| the training rows the script was given | remember, flow, justify, choose, spot, race |

The last six either already hide what they are scored on (flow: later
rows; choose and race: unlabelled goals; spot: planted rows) or make no
prediction (remember, justify).

`valid` means the last RESULT line parses as a JSON object and has the
fields above with usable values. `ran` means the exit code was 0.

## Constants

| Name in `score.py` | Value | Meaning |
|---|---|---|
| `BUDGET` | 12 | labels for choose and race, all domains |
| `N_BEST` | 5 | rows asked for in remember |
| `TEST_SHARE` | 0.2 | share of the rows held out as the test set, one set per (domain, trial) |
| `N_PLANTED` | 5 | rows planted, and rows asked for, in spot |
| `N_ODD` | 8 | spot, smells only: inputs of each planted row that are set far out of range |
| `N_FACTORS` | 6 | factors scored in blame |
| `N_NEAR` | 5 | test rows that judge a proposed fix |
| `FIX_TOL` | 0.05 | fix: a number matches a changed value within 5% of the column's spread |
| `QUOTE_TOL` | 0.01 | a quoted number matches the data within 1% |
| `SEED` | `seai26f-shrink-g3` | prepared files are seeded by `SEED/<domain>/<trial>/<step>`; the test set by `SEED/<domain>/<trial>/split` |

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
  group is in or out as a whole, so in smells the best quarter is every
  method with at least one flag (202 of the 445).
- When the harness must take one row from a tied group, it draws at random
  with the trial's seed.

## Quality, per skill

| Skill | Quality (0 to 1) |
|---|---|
| remember | sum of the pick quality of the first 5 different rows, ÷ 5. A missing row scores 0 |
| guess | per goal: 1 − (mean absolute error ÷ mean absolute error of guessing the column mean of the rows not hidden), floored at 0; then the mean over goals. A missing guess counts as the column mean. Each step record also keeps `row_errors` and `mean_errors`: for every hidden row, the absolute error of the guess, and of guessing the mean, as a share of the goal's spread and averaged over the goals. `row_mre` and `mean_mre` are the same two lists in the lecturer's measure, \|guess − actual\| ÷ \|actual\|; they are empty in smells, whose goals are 0 or 1, so the measure would divide by zero. Quality uses none of these; they are there so `same` can compare treatments row by row |
| certify | share of the two answers that agree with `stats.py` `same` applied to the two groups' distances to best, over all the rows |
| flow | F1 of the flagged rows against the best quarter of the training rows |
| blame | counted among the test rows only; the quarter is the quarter of all the rows. Per factor: lift = (share of matching test rows that are in the quarter) ÷ (quarter's share of the test rows); score = (lift − 1) ÷ (1 ÷ quarter's share − 1), clipped to 0–1. Mean over the factors given, at most 6. An unknown column or a factor matching no test row scores 0 |
| justify | mean of three shares: reasons whose column exists; reasons whose two quoted values match rows a and b; the verdict matching the true order (1 or 0) |
| choose | pick quality of the first pick; 0 if more than 12 different rows are listed as labelled |
| fix | (badness of the row − mean badness of the 5 nearest test rows that have the changed values) ÷ (badness of the row − target), clipped to 0–1. 0 if no input column is changed or no test row has the changed values. The target is read off the training rows |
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

## The ezr library (T5, T6)

`harness/ezr.py` is copied into the working directory of every T5 and T6
trial, and its full source is in the prompt, with the sentence "Use it:
import from it rather than rewriting what it already does."

Where it comes from:

1. `ezr-lua/ezr.lua` and `ezr-lua/ezr-lib.lua`: the class's library, byte
   for byte ((c) 2026 Tim Menzies, MIT licence).
2. `ezr.py`: a straight port of (1), `ezr.lua` and the parts of
   `ezr-lib.lua` it uses, one function at a time, made by an LLM (Claude
   Code) on 2026-11-17. Functions, methods, fields, comments and algorithms
   are the Lua's. Positions count from 0. The Lua's command-line parser,
   demo runner and data-folder search are not ported.
3. `ezr-lua/ezr-verbose.lua`: a long-hand rewrite of `ezr.lua` with
   descriptive names and a comment on every function, supplied by Taylor.
   Same public names, same behaviour. The first `ezr.py` (2026-11-15) was a
   port of this file; the straight port replaced it before `step0`, so that
   T5 and T6 are given the class's own code and not a rewrite of it.

One difference from the Lua in naming. In the Lua, `NUM`, `SYM`, `COLS`,
`TBL`, `NODE` and `TREE` are the classes and `Num`, `Sym`, `Cols`, `Tbl`,
`Node` and `Tree` are functions that build them. In `ezr.py` each pair is
one Python class (`Num`, `Sym`, `Cols`, `Tbl`, `Node`, `Tree`, and `Col`
and `The`), so that `isinstance(c, Num)` works; the upper-case names are
kept as other names for the same classes. The port first copied the Lua's
split, and a generated script that made that test failed
(`docs/AI-DISCLOSURE.md`, error 5).

It holds columns, tables, distances, halving and the cluster tree, active
learning (`acquire`, `acquirer`), cuts and the decision tree, the holdout
rig and the statistics. It does not hold the class's `ezr-apps.lua`, which
has skills already built on the library.

Three things the experiment relies on:

- **The label budget.** The options text reads `budget=12`, the
  experiment's budget, where `ezr.lua` has 50.
- **Settings can be changed at run time** without editing a saved script:
  JSON in the `EZR_SETTINGS` environment variable (or `ezr_settings.json`
  beside the file) replaces any setting already named in `the`. This is how
  saved T5/T6 scripts are re-executed under other settings (`reexec.py
  --settings`).
- **`Tbl.label` is one function**, fed by `tbl.model` and replaceable, so
  an oracle can be wired in without touching a saved script.

How it is checked: `python3 harness/check_ezr.py` runs `trace.lua` on the
Lua and `trace.py` on the port, on four files (the class's `auto93.csv` and
the three working data files) and five seeds, against both `ezr-verbose.lua`
and the original `ezr.lua`: 40 runs, about 6,600 lines of output, compared
to 9 significant figures. Result on 2026-11-18: no line differs, apart from
about 20 that differ only where Lua itself has no fixed answer (the order
in which `pairs` visits a dictionary, which changes from one Lua run to the
next). Those are two equal cuts on a two-valued symbol column, which are
one split named from either side, and the mode of tied symbols. Python uses
first-seen order there. Five bugs planted in the port one at a time were
each caught; one of them (the two halves of a cluster built in the other
order) was missed until, on 2026-11-18, the traces were made to record the
two poles of every split in the cluster tree and not only the leaf sizes.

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
- `llm`: what the service reported the step's reply cost. `calls` (more than
  1 when a reply had to be asked for again), `cost_usd`, `cost_basis` (as
  the service names it; `list` is list price, which is not what a
  subscription account pays), and four token counts: `input_tokens`,
  `cache_creation_input_tokens`, `cache_read_input_tokens` and
  `output_tokens`. Input the service cached counts under the two cache
  fields, so the prompt's size is the sum of the three input counts. Every
  call is counted, including one whose reply held no code.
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

The manifest's `reset` entry is the record of the reset rule for that trial:
`command`, the flags every call was made with (headless, no tools, no
session kept, no settings read, no MCP servers, no slash commands, a
replaced system prompt, whose checksum is beside it); that each call was a
new process, in a directory made new for the trial; and `claude_md_found`,
every `CLAUDE.md` in the trial's folder, the repository or any folder above
them, which must be empty.

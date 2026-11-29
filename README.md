# seai26f-shrink-g3
CSC 591 shrinking-code project, group G3: Greg Neighbors and Taylor Brown.

The question: does each new skill need less new code? Ten skills are built
seven ways (T1 to T7) for three clients (smells, deeparch, xomo). T1 to T6
are written by a language model, ten trials each. T7 is written by hand.
The claim and the win conditions are in `PREREG.md`; the results are in
`results/summary.md`.

## What is where

| Path | What it holds |
|---|---|
| `PREREG.md` | The claim, the treatments and the win conditions, fixed before the trials |
| `GOALPOSTS.md` | Every change to the design or the instrument since, with its date and reason |
| `docs/` | The client asks (`requirements.md`), the AI disclosure, the T7 design notes |
| `data/` | The three working data files and the untouched originals |
| `harness/` | The instrument: prompts, scoring, statistics, tables. See `harness/README.md` |
| `machine/` | T7, the hand-written ladder: `main.py` and `lib.py` |
| `tests/` | Behavior tests of the ladder, 30 |
| `trials/` | Everything the model wrote: 180 trials, 1,800 scripts, with each prompt, reply and output |
| `results/` | Generated tables and charts. Not edited by hand |
| `report/` | The final report (`G3-report.pdf`, with its LaTeX source `paper.tex` and figures) and the final slides (`G3-slides.pdf`, and the same deck as `G3-slides.pptx`) |

Tags `step0` to `step10` mark the ladder after each rung; `xfer2` and
`xfer3` mark it after the transfer to deeparch and to xomo. T7's new lines
for a rung are the lines added between two tags:

    git diff --numstat step4 step5 -- machine/

## Demos

One command runs one skill of the ladder for one client:

    python3 harness/demo.py deeparch guess
    python3 harness/demo.py xomo fix
    python3 harness/demo.py smells all

The first word is the client: smells, deeparch or xomo. The second is the
skill: remember, guess, certify, flow, blame, justify, choose, fix, spot,
race, or all for the ten in turn. One skill takes under 20 seconds.

It prints what the ladder prints, then the harness's 0-to-1 quality for
that answer:

    --- xomo fix, trial 1
    Change SCED from 1.214 to 2.179.
    RESULT {"changes": {"SCED": 2.179}}
    --- ran; valid; quality 1.00 (1 columns changed)

The demo runs the skill the way a scored step is run: on the file the
harness prepares, with a fifth of the rows held back. `--trial 2` (up to
10) picks another of the prepared files. Nothing is written.

The ladder also runs on its own, on any csv file:

    python3 machine/main.py choose data/deeparch.csv
    python3 machine/main.py fix data/xomo.csv 5

justify takes two row numbers and fix one, counted from 0. On a raw file
guess has no hidden values to guess and prints an empty answer; use the
demo for guess, certify and spot.

## Reproduce

Needs Python 3.10 or later (we used 3.12) and, for one check, `lua`. No command here calls a
model or costs anything. Run each from the repository root.

    pip install -r requirements.txt pytest

| Command | What it does | Time |
|---|---|---|
| `python3 -m pytest -q tests harness/tests` | 115 tests: 30 of the ladder, 85 of the instrument | 1 min |
| `python3 harness/check_ezr.py` | Checks the Python port of ezr against the Lua, line by line | 1 min |
| `python3 harness/t7.py` | Scores the ladder on all three clients, into `results/t7.jsonl` | 10 min |
| `python3 harness/t7.py --tag step10` | Scores the ladder as it stood at a tag. Also `--tag xfer2` and `--tag xfer3` | 2 to 10 min each |
| `python3 harness/aggregate.py` | Rebuilds `results/summary.md` and the three charts from the saved trials | under 1 min |
| `python3 harness/semantic.py --ladder machine/main.py` | Rebuilds the client-measure tables, `results/semantic.md` | 10 min |

The scoring commands print nothing until they finish. Afterwards
`git status` should show no change in `results/`, except that one record
in `results/semantic.jsonl` can differ in its fourteenth decimal place.

Running the model trials again (`harness/ladder.py`) is not needed for any
of this and does cost money: the saved trials cost about $72.

## Data

Three datasets from MOOT (https://github.com/timm/moot, MIT licence),
downloaded 2026-11-12. Untouched copies are in `data/raw/`.

| Working file | Source in MOOT | Rows used |
|---|---|---|
| `data/smells.csv` | `optimize/misc/multiLabel.csv` | all 445 |
| `data/deeparch.csv` | `optimize/systems/deeparch.csv` | 1,000 of 4,096 |
| `data/xomo.csv` | `optimize/process/xomo_osp2.csv` | 1,000 of 10,000 |

The two large files are reduced to fixed random samples (seed 20261113) so
that every generated script can finish within the time limit. Whitespace
around names and values is stripped. No values are changed.

Rebuild with: `python3 data/make_samples.py`

SHA-256:

    3ffa8993e106f59b9f2850a6da323e687cae5b651115e8d4dcddedcb612ccfd3  data/raw/deeparch.csv
    cc4db768009e0e197c0d5f509be1aa2159359f3c888cb8a42cf332871b9cfbd5  data/raw/multiLabel.csv
    47e398c8cb68ddf6ed3cb7216275191d63da2ce5d6d4ffe456aa3bb5ae75bf6f  data/raw/xomo_osp2.csv
    7f76889aabf20abba5f2f93f6bde001c7da500a4db57aba20160ee81533a9375  data/deeparch.csv
    cc4db768009e0e197c0d5f509be1aa2159359f3c888cb8a42cf332871b9cfbd5  data/smells.csv
    6ce7628d705cb091cccf566bb8da7796f944ee2fd71dfed05a1dc85016da7b32  data/xomo.csv

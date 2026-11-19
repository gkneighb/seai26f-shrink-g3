# Goalpost moves

Every change to the instrument or to the design of the experiment, with the
date and the reason. The claim (the hypotheses, what is counted, the win
conditions) is fixed in `PREREG.md`; the instrument under `harness/` is
allowed to change, and this file is the record of how. From 2026-11-19 each
entry is made in the same commit as the change it describes. Nothing is
edited out of this file.

The entries dated before 2026-11-19 were written on that day from
`PREREG.md` and the merged pull requests, which hold the detail. All of them
were made before any trial that counts: the only runs so far are a
shakedown, two pilots and one labelled sample.

| date | change | why | run again |
|---|---|---|---|
| 2026-11-15 | Section 7 gains a second verdict, the library test (T6 against T2), and its win condition (#44, #53) | see #4 and #12 | nothing; no trial yet |
| 2026-11-15 | T5 and T6 are given a new `ezr.py`, ported from `ezr-verbose.lua`, in place of one merged from Greg's homework (#46) | see #11 | pilot |
| 2026-11-15 | The prompt for T5 and T6 says "Use it: import from it rather than rewriting what it already does." It said "You may import it" (#46) | in a pilot T5 imported nothing from the library in ten steps | pilot |
| 2026-11-15 | The system prompt, for all six arms, asks for the work in functions, run only under `if __name__ == "__main__":` (#52) | in the shakedown all 60 scripts ended with a bare `main()`, so importing one ran it again | pilot: T2 and T6 on smells |
| 2026-11-15 | Each step records cost and tokens; each trial's manifest records the reset rule (#47, #48) | see #17 | nothing |
| 2026-11-17 | `ezr.py` is a straight port of the class's `ezr.lua`, replacing the port from `ezr-verbose.lua` (#57) | so that T5 and T6 are given the class's own code and not a rewrite of it | the labelled sample used this port |
| 2026-11-17 | Guess hides the goals of one row in five. It hid 50 rows (#55) | the lecturer asked for an 80% train, 20% test split | all 180 sample scripts, re-executed 2026-11-18; the six smells guess steps moved by 0.02 or less |
| 2026-11-18 | In `ezr.py` each of the Lua's class and constructor pairs is one Python class (#57) | in the sample a T5 script tested `isinstance(c, Num)` and crashed, because the port had copied the Lua's split into `NUM` and `Num` | all 180 sample scripts, re-executed; the failed step passes |
| 2026-11-18 | `check_ezr.py` compares the two poles of every split in the cluster tree, not only the leaf sizes (#57) | a bug planted in the port, the two halves built in the other order, passed the check | the check: 40 runs, no line differs beyond Lua's own dictionary order |
| 2026-11-18 | When a reply holds more than one code block the harness runs the last. It ran the first (#58) | in the sample one reply in 180 held a two-line false start and then the corrected script; the two lines were run | all 180 sample scripts, re-executed; the failed step passes |
| 2026-11-19 | The harness is no longer frozen at `step0`. The claim is fixed; the instrument may change under the three rules at the top of `PREREG.md`. `step0` marks only an empty `machine/`. The rule against commits outside `machine/` between `step1` and `xfer3` is dropped | the course expects every team to fix and rerun; the sample alone exposed four faults. The count uses `-- machine/`, so it never needed the rule | nothing |
| 2026-11-19 | Each trial has one test set, one row in five, shared by all ten skills and all treatments. Nine skills are given the training rows only; blame, fix and certify are scored on rows the script was not shown. Before, only guess held rows back | the lecturer asked for an 80% train, 20% test split; and five skills were given the identical file in every trial, so repeats differed only by what the model wrote | the 180 sample scripts, re-executed under both harnesses for two trial numbers: 720 runs, all valid; mean quality 0.77 with and without the split (table in `PREREG.md`, section 5) |

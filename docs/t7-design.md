# T7 design note

Greg Neighbors, 2026-11-15. Written before any code exists under `machine/`
and before the tag `step0`.

## Plan

The hand-written ladder starts empty. At `step0` there is no code under
`machine/`. I build it one skill at a time, in the experiment's order:
remember, guess, certify, flow, blame, justify, choose, fix, spot, race.
One tag per skill, `step1` to `step10`.

Skill 1 is where all the code starts. Each skill after it adds what it
needs to the shared code, and later skills reuse what earlier ones added.
The shared machine is not written in advance; it grows as each skill
unlocks more of it.

## Prediction

I expect more new code in the early steps and less in the later ones.
The first 5 skills have more than the last 5

## Files

Shared code and skill code are kept in separate files, directly in
`machine/`:

## Where the code comes from

I write the ladder by hand, adapting code I wrote for the course homework.

## Domains

Starting with Smells, then test the transfers

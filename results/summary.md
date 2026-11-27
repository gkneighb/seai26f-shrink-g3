# Results (from results/trials.jsonl; instrument: harness/aggregate.py)


## deeparch

Mean new lines per step (N = trials per treatment; T7 is the hand-written ladder, one observation).

| treatment | N | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | total | mean 2-10 | slope 2-10 | failed | no valid RESULT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 python, no reuse | 10 | 67 | 127 | 131 | 78 | 97 | 94 | 124 | 136 | 120 | 114 | 1087 | 113.3 | +1.0 | 0 | 0 |
| T2 python, reuse | 10 | 66 | 98 | 108 | 60 | 118 | 97 | 102 | 120 | 56 | 83 | 908 | 93.6 | -1.9 | 0 | 0 |
| T3 sklearn, no reuse | 10 | 49 | 82 | 111 | 81 | 96 | 102 | 116 | 124 | 99 | 96 | 956 | 100.7 | +2.1 | 0 | 0 |
| T4 sklearn, reuse | 10 | 51 | 90 | 92 | 71 | 101 | 90 | 102 | 122 | 61 | 74 | 854 | 89.2 | -0.9 | 0 | 0 |
| T5 ezr, no reuse | 10 | 29 | 59 | 60 | 47 | 82 | 59 | 49 | 75 | 60 | 56 | 577 | 60.8 | +0.2 | 0 | 0 |
| T6 ezr, reuse | 10 | 29 | 47 | 56 | 55 | 86 | 76 | 43 | 96 | 46 | 45 | 580 | 61.2 | +0.0 | 0 | 0 |
| T7 human, reuse | - | built on smells only; see the transfer table |

% of the treatment's total new code, per step (what the histogram plots).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 6.1 | 11.7 | 12.0 | 7.2 | 8.9 | 8.6 | 11.4 | 12.5 | 11.0 | 10.5 |
| T2 | 7.2 | 10.7 | 11.9 | 6.6 | 13.0 | 10.7 | 11.3 | 13.3 | 6.1 | 9.1 |
| T3 | 5.1 | 8.6 | 11.6 | 8.5 | 10.0 | 10.7 | 12.1 | 13.0 | 10.4 | 10.0 |
| T4 | 6.0 | 10.6 | 10.8 | 8.4 | 11.8 | 10.5 | 11.9 | 14.3 | 7.1 | 8.7 |
| T5 | 5.1 | 10.2 | 10.3 | 8.1 | 14.3 | 10.3 | 8.6 | 13.0 | 10.5 | 9.7 |
| T6 | 5.0 | 8.1 | 9.7 | 9.5 | 14.8 | 13.0 | 7.5 | 16.6 | 8.0 | 7.8 |

Mean quality per skill (0..1, harness/score.py).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 0.99 | 0.65 | 0.50 | 0.58 | 0.18 | 1.00 | 0.88 | 0.96 | 0.58 | 0.89 | 0.72 |
| T2 | 0.99 | 0.57 | 0.50 | 0.67 | 0.17 | 1.00 | 0.86 | 0.92 | 0.52 | 0.90 | 0.71 |
| T3 | 0.99 | 0.90 | 0.50 | 0.84 | 0.16 | 1.00 | 0.90 | 1.00 | 0.62 | 0.92 | 0.78 |
| T4 | 0.99 | 0.89 | 0.50 | 0.82 | 0.18 | 1.00 | 0.87 | 1.00 | 0.60 | 0.88 | 0.77 |
| T5 | 0.99 | 0.65 | 1.00 | 0.78 | 0.15 | 1.00 | 0.85 | 0.86 | 0.56 | 0.89 | 0.77 |
| T6 | 0.99 | 0.63 | 1.00 | 0.69 | 0.13 | 1.00 | 0.85 | 0.92 | 0.64 | 0.86 | 0.77 |
| T7 | 0.99 | 0.85 | 1.00 | 0.69 | 0.15 | 1.00 | 0.94 | 0.97 | 0.68 | 0.94 | 0.82 |

Random baseline for choose and race: the best of 12 rows drawn at random scores 0.85 on average.

`same` on every pair, new lines (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 2-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 90,90 | 113.31 | 93.63 | 0.77 | 0.39 | 1.94 | **DIFFERENT** |
| T1 vs T3 | 90,90 | 113.31 | 100.74 | 0.57 | 0.29 | 2.09 | **DIFFERENT** |
| T1 vs T4 | 90,90 | 113.31 | 89.21 | 1.01 | 0.52 | 2.61 | **DIFFERENT** |
| T1 vs T5 | 90,90 | 113.31 | 60.83 | 2.57 | 0.94 | 5.52 | **DIFFERENT** |
| T1 vs T6 | 90,90 | 113.31 | 61.22 | 2.20 | 0.87 | 4.77 | **DIFFERENT** |
| T2 vs T3 | 90,90 | 93.63 | 100.74 | 0.32 | 0.14 | 1.27 | **SAME** |
| T2 vs T4 | 90,90 | 93.63 | 89.21 | 0.18 | 0.14 | 1.34 | **SAME** |
| T2 vs T5 | 90,90 | 93.63 | 60.83 | 1.56 | 0.70 | 4.25 | **DIFFERENT** |
| T2 vs T6 | 90,90 | 93.63 | 61.22 | 1.35 | 0.65 | 3.50 | **DIFFERENT** |
| T3 vs T4 | 90,90 | 100.74 | 89.21 | 0.55 | 0.32 | 1.94 | **DIFFERENT** |
| T3 vs T5 | 90,90 | 100.74 | 60.83 | 2.39 | 0.91 | 5.22 | **DIFFERENT** |
| T3 vs T6 | 90,90 | 100.74 | 61.22 | 1.93 | 0.80 | 4.47 | **DIFFERENT** |
| T4 vs T5 | 90,90 | 89.21 | 60.83 | 1.49 | 0.71 | 3.73 | **DIFFERENT** |
| T4 vs T6 | 90,90 | 89.21 | 61.22 | 1.25 | 0.62 | 3.28 | **DIFFERENT** |
| T5 vs T6 | 90,90 | 60.83 | 61.22 | 0.02 | 0.06 | 1.04 | **SAME** |

`same` on every pair, quality (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 1-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 100,100 | 0.72 | 0.71 | 0.04 | 0.05 | 0.71 | **SAME** |
| T1 vs T3 | 100,100 | 0.72 | 0.78 | 0.22 | 0.10 | 1.48 | **DIFFERENT** |
| T1 vs T4 | 100,100 | 0.72 | 0.77 | 0.19 | 0.09 | 1.41 | **DIFFERENT** |
| T1 vs T5 | 100,100 | 0.72 | 0.77 | 0.18 | 0.13 | 1.27 | **SAME** |
| T1 vs T6 | 100,100 | 0.72 | 0.77 | 0.18 | 0.12 | 0.99 | **SAME** |
| T1 vs T7 | 100,100 | 0.72 | 0.82 | 0.36 | 0.19 | 1.70 | **DIFFERENT** |
| T2 vs T3 | 100,100 | 0.71 | 0.78 | 0.27 | 0.14 | 1.84 | **DIFFERENT** |
| T2 vs T4 | 100,100 | 0.71 | 0.77 | 0.24 | 0.13 | 1.70 | **DIFFERENT** |
| T2 vs T5 | 100,100 | 0.71 | 0.77 | 0.22 | 0.18 | 1.56 | **DIFFERENT** |
| T2 vs T6 | 100,100 | 0.71 | 0.77 | 0.23 | 0.17 | 1.13 | **SAME** |
| T2 vs T7 | 100,100 | 0.71 | 0.82 | 0.42 | 0.25 | 2.05 | **DIFFERENT** |
| T3 vs T4 | 100,100 | 0.78 | 0.77 | 0.03 | 0.02 | 0.64 | **SAME** |
| T3 vs T5 | 100,100 | 0.78 | 0.77 | 0.03 | 0.03 | 0.71 | **SAME** |
| T3 vs T6 | 100,100 | 0.78 | 0.77 | 0.04 | 0.03 | 0.99 | **SAME** |
| T3 vs T7 | 100,100 | 0.78 | 0.82 | 0.15 | 0.09 | 0.99 | **SAME** |
| T4 vs T5 | 100,100 | 0.77 | 0.77 | 0.00 | 0.04 | 0.71 | **SAME** |
| T4 vs T6 | 100,100 | 0.77 | 0.77 | 0.00 | 0.03 | 0.78 | **SAME** |
| T4 vs T7 | 100,100 | 0.77 | 0.82 | 0.18 | 0.10 | 1.27 | **SAME** |
| T5 vs T6 | 100,100 | 0.77 | 0.77 | 0.00 | 0.01 | 0.49 | **SAME** |
| T5 vs T7 | 100,100 | 0.77 | 0.82 | 0.18 | 0.05 | 0.92 | **SAME** |
| T6 vs T7 | 100,100 | 0.77 | 0.82 | 0.18 | 0.07 | 1.27 | **SAME** |

Early (steps 2-5) vs late (steps 6-10) new lines within each treatment: does the line fall?

| treatment | mean 2-5 | mean 6-10 | verdict | falling? |
|---|---|---|---|---|
| T1 | 108.1 | 117.5 | DIFFERENT | no |
| T2 | 96.0 | 91.7 | SAME | no |
| T3 | 92.5 | 107.4 | DIFFERENT | no |
| T4 | 88.5 | 89.8 | SAME | no |
| T5 | 61.9 | 60.0 | SAME | no |
| T6 | 61.1 | 61.3 | SAME | no |

Did the reuse arms reuse? Share of steps 2-10 whose script imports an earlier step's file (PREREG section 5, known limit 8). A reuse arm that seldom reuses will look like its twin.

| treatment | steps 2-10 | import an earlier file | share |
|---|---|---|---|
| T2 python, reuse | 90 | 90 | 1.00 |
| T4 sklearn, reuse | 90 | 90 | 1.00 |
| T6 ezr, reuse | 90 | 21 | 0.23 |

The reuse test on new lines (PREREG section 7): each reuse arm against its twin, steps 2-10, one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 90,90 | 93.6 | 113.3 | DIFFERENT | for Timm |
| T4 vs T3 | 90,90 | 89.2 | 100.7 | DIFFERENT | for Timm |
| T6 vs T5 | 90,90 | 61.2 | 60.8 | SAME | - |

Reuse test on lines in deeparch: **Timm wins** (2 for, 0 against, of 3 pairs).

Quality for the section 8 verdict: steps 2-10, 9 skills; one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 90,90 | 0.68 | 0.69 | SAME | - |
| T4 vs T3 | 90,90 | 0.75 | 0.76 | SAME | - |
| T6 vs T5 | 90,90 | 0.75 | 0.75 | SAME | - |

Reuse test on quality in deeparch: **neither** (0 for, 0 against, of 3 pairs).
Library test on quality, reported and not counted: T6 0.75 vs T2 0.68, SAME.

Verdict in deeparch, lines and quality together (PREREG section 8): **Timm wins**.

Library test on lines in deeparch (PREREG section 7, a second verdict; steps 2-10): T6 61.2 vs T2 93.6 (n = 90, 90), DIFFERENT, T6 lower: **Timm wins**.

![deeparch](deeparch.svg)


## smells

Mean new lines per step (N = trials per treatment; T7 is the hand-written ladder, one observation).

| treatment | N | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | total | mean 2-10 | slope 2-10 | failed | no valid RESULT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 python, no reuse | 10 | 79 | 118 | 115 | 93 | 106 | 94 | 73 | 170 | 103 | 103 | 1053 | 108.2 | +0.4 | 0 | 0 |
| T2 python, reuse | 10 | 83 | 111 | 95 | 86 | 98 | 65 | 60 | 140 | 69 | 63 | 870 | 87.5 | -3.4 | 0 | 0 |
| T3 sklearn, no reuse | 10 | 79 | 94 | 100 | 76 | 92 | 85 | 73 | 151 | 90 | 95 | 937 | 95.3 | +1.7 | 0 | 0 |
| T4 sklearn, reuse | 10 | 77 | 83 | 90 | 64 | 90 | 74 | 61 | 130 | 56 | 56 | 782 | 78.3 | -1.8 | 0 | 0 |
| T5 ezr, no reuse | 10 | 42 | 61 | 73 | 38 | 64 | 52 | 58 | 90 | 34 | 58 | 569 | 58.5 | -0.5 | 0 | 0 |
| T6 ezr, reuse | 10 | 40 | 52 | 64 | 54 | 99 | 54 | 70 | 111 | 69 | 55 | 668 | 69.8 | +1.9 | 0 | 0 |
| T7 human, reuse | 1 | 189 | 27 | 124 | 28 | 98 | 28 | 51 | 35 | 19 | 46 | 645 | 50.7 | -4.5 | - | - |

% of the treatment's total new code, per step (what the histogram plots).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 7.5 | 11.2 | 10.9 | 8.9 | 10.0 | 8.9 | 7.0 | 16.1 | 9.8 | 9.8 |
| T2 | 9.5 | 12.7 | 10.9 | 9.9 | 11.3 | 7.4 | 6.8 | 16.1 | 8.0 | 7.2 |
| T3 | 8.5 | 10.1 | 10.7 | 8.1 | 9.8 | 9.1 | 7.8 | 16.1 | 9.6 | 10.1 |
| T4 | 9.9 | 10.7 | 11.5 | 8.2 | 11.5 | 9.5 | 7.8 | 16.6 | 7.1 | 7.1 |
| T5 | 7.5 | 10.7 | 12.8 | 6.7 | 11.2 | 9.0 | 10.2 | 15.8 | 6.0 | 10.1 |
| T6 | 6.0 | 7.7 | 9.6 | 8.1 | 14.9 | 8.1 | 10.5 | 16.6 | 10.4 | 8.2 |
| T7 | 29.3 | 4.2 | 19.2 | 4.3 | 15.2 | 4.3 | 7.9 | 5.4 | 2.9 | 7.1 |

Mean quality per skill (0..1, harness/score.py).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 1.00 | 0.86 | 1.00 | 0.70 | 0.84 | 1.00 | 1.00 | 0.55 | 0.40 | 1.00 | 0.84 |
| T2 | 1.00 | 0.84 | 1.00 | 0.74 | 0.88 | 1.00 | 1.00 | 0.54 | 0.58 | 1.00 | 0.86 |
| T3 | 1.00 | 0.88 | 1.00 | 0.67 | 0.73 | 1.00 | 1.00 | 0.60 | 0.74 | 1.00 | 0.86 |
| T4 | 1.00 | 0.92 | 1.00 | 0.68 | 0.64 | 1.00 | 1.00 | 0.93 | 0.64 | 1.00 | 0.88 |
| T5 | 1.00 | 0.88 | 1.00 | 0.71 | 0.69 | 1.00 | 1.00 | 0.68 | 0.14 | 1.00 | 0.81 |
| T6 | 1.00 | 0.87 | 1.00 | 0.72 | 0.80 | 1.00 | 1.00 | 0.40 | 0.44 | 1.00 | 0.82 |
| T7 | 1.00 | 0.93 | 1.00 | 0.73 | 0.83 | 1.00 | 1.00 | 0.78 | 1.00 | 1.00 | 0.93 |

Random baseline for choose and race: the best of 12 rows drawn at random scores 0.98 on average. That is the ceiling: quality on these two skills cannot separate a picker from chance in this domain; only their line counts are compared.

`same` on every pair, new lines (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 2-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 90,90 | 108.24 | 87.46 | 0.71 | 0.44 | 2.53 | **DIFFERENT** |
| T1 vs T3 | 90,90 | 108.24 | 95.31 | 0.49 | 0.33 | 2.09 | **DIFFERENT** |
| T1 vs T4 | 90,90 | 108.24 | 78.32 | 1.10 | 0.59 | 3.13 | **DIFFERENT** |
| T1 vs T5 | 90,90 | 108.24 | 58.52 | 2.06 | 0.90 | 5.14 | **DIFFERENT** |
| T1 vs T6 | 90,90 | 108.24 | 69.78 | 1.43 | 0.73 | 4.17 | **DIFFERENT** |
| T1 vs T7 | 90,9 | 108.24 | 50.67 | 1.96 | 0.72 | 2.22 | **DIFFERENT** |
| T2 vs T3 | 90,90 | 87.46 | 95.31 | 0.29 | 0.22 | 1.79 | **DIFFERENT** |
| T2 vs T4 | 90,90 | 87.46 | 78.32 | 0.33 | 0.17 | 1.04 | **SAME** |
| T2 vs T5 | 90,90 | 87.46 | 58.52 | 1.16 | 0.61 | 2.98 | **DIFFERENT** |
| T2 vs T6 | 90,90 | 87.46 | 69.78 | 0.64 | 0.39 | 2.16 | **DIFFERENT** |
| T2 vs T7 | 90,9 | 87.46 | 50.67 | 1.20 | 0.64 | 2.03 | **DIFFERENT** |
| T3 vs T4 | 90,90 | 95.31 | 78.32 | 0.68 | 0.41 | 2.53 | **DIFFERENT** |
| T3 vs T5 | 90,90 | 95.31 | 58.52 | 1.70 | 0.82 | 4.55 | **DIFFERENT** |
| T3 vs T6 | 90,90 | 95.31 | 69.78 | 1.03 | 0.61 | 3.50 | **DIFFERENT** |
| T3 vs T7 | 90,9 | 95.31 | 50.67 | 1.75 | 0.65 | 2.22 | **DIFFERENT** |
| T4 vs T5 | 90,90 | 78.32 | 58.52 | 0.88 | 0.46 | 2.31 | **DIFFERENT** |
| T4 vs T6 | 90,90 | 78.32 | 69.78 | 0.34 | 0.24 | 1.49 | **DIFFERENT** |
| T4 vs T7 | 90,9 | 78.32 | 50.67 | 1.04 | 0.57 | 1.88 | **DIFFERENT** |
| T5 vs T6 | 90,90 | 58.52 | 69.78 | 0.51 | 0.24 | 1.27 | **DIFFERENT** |
| T5 vs T7 | 90,9 | 58.52 | 50.67 | 0.38 | 0.38 | 1.24 | **DIFFERENT** |
| T6 vs T7 | 90,9 | 69.78 | 50.67 | 0.73 | 0.51 | 1.56 | **DIFFERENT** |

`same` on every pair, quality (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 1-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 100,100 | 0.84 | 0.86 | 0.09 | 0.05 | 0.78 | **SAME** |
| T1 vs T3 | 100,100 | 0.84 | 0.86 | 0.11 | 0.07 | 0.57 | **SAME** |
| T1 vs T4 | 100,100 | 0.84 | 0.88 | 0.21 | 0.08 | 0.71 | **SAME** |
| T1 vs T5 | 100,100 | 0.84 | 0.81 | 0.09 | 0.03 | 0.57 | **SAME** |
| T1 vs T6 | 100,100 | 0.84 | 0.82 | 0.05 | 0.01 | 0.42 | **SAME** |
| T1 vs T7 | 100,100 | 0.84 | 0.93 | 0.46 | 0.17 | 1.48 | **DIFFERENT** |
| T2 vs T3 | 100,100 | 0.86 | 0.86 | 0.02 | 0.02 | 0.35 | **SAME** |
| T2 vs T4 | 100,100 | 0.86 | 0.88 | 0.11 | 0.03 | 0.42 | **SAME** |
| T2 vs T5 | 100,100 | 0.86 | 0.81 | 0.18 | 0.07 | 0.99 | **SAME** |
| T2 vs T6 | 100,100 | 0.86 | 0.82 | 0.14 | 0.06 | 0.49 | **SAME** |
| T2 vs T7 | 100,100 | 0.86 | 0.93 | 0.36 | 0.11 | 0.92 | **DIFFERENT** |
| T3 vs T4 | 100,100 | 0.86 | 0.88 | 0.09 | 0.00 | 0.28 | **SAME** |
| T3 vs T5 | 100,100 | 0.86 | 0.81 | 0.20 | 0.10 | 0.78 | **SAME** |
| T3 vs T6 | 100,100 | 0.86 | 0.82 | 0.16 | 0.09 | 0.71 | **SAME** |
| T3 vs T7 | 100,100 | 0.86 | 0.93 | 0.34 | 0.09 | 0.99 | **SAME** |
| T4 vs T5 | 100,100 | 0.88 | 0.81 | 0.30 | 0.11 | 0.85 | **SAME** |
| T4 vs T6 | 100,100 | 0.88 | 0.82 | 0.25 | 0.09 | 0.85 | **SAME** |
| T4 vs T7 | 100,100 | 0.88 | 0.93 | 0.28 | 0.09 | 0.85 | **SAME** |
| T5 vs T6 | 100,100 | 0.81 | 0.82 | 0.04 | 0.02 | 0.64 | **SAME** |
| T5 vs T7 | 100,100 | 0.81 | 0.93 | 0.54 | 0.19 | 1.70 | **DIFFERENT** |
| T6 vs T7 | 100,100 | 0.82 | 0.93 | 0.49 | 0.18 | 1.27 | **DIFFERENT** |

Early (steps 2-5) vs late (steps 6-10) new lines within each treatment: does the line fall?

| treatment | mean 2-5 | mean 6-10 | verdict | falling? |
|---|---|---|---|---|
| T1 | 108.0 | 108.5 | SAME | no |
| T2 | 97.7 | 79.3 | DIFFERENT | yes |
| T3 | 90.8 | 98.9 | SAME | no |
| T4 | 81.9 | 75.4 | DIFFERENT | yes |
| T5 | 58.9 | 58.2 | SAME | no |
| T6 | 67.2 | 71.8 | SAME | no |
| T7 | 69.2 | 35.8 | DIFFERENT | yes |

Did the reuse arms reuse? Share of steps 2-10 whose script imports an earlier step's file (PREREG section 5, known limit 8). A reuse arm that seldom reuses will look like its twin.

| treatment | steps 2-10 | import an earlier file | share |
|---|---|---|---|
| T2 python, reuse | 90 | 90 | 1.00 |
| T4 sklearn, reuse | 90 | 90 | 1.00 |
| T6 ezr, reuse | 90 | 14 | 0.16 |

The reuse test on new lines (PREREG section 7): each reuse arm against its twin, steps 2-10, one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 90,90 | 87.5 | 108.2 | DIFFERENT | for Timm |
| T4 vs T3 | 90,90 | 78.3 | 95.3 | DIFFERENT | for Timm |
| T6 vs T5 | 90,90 | 69.8 | 58.5 | DIFFERENT | against Timm |

Reuse test on lines in smells: **mixed** (2 for, 1 against, of 3 pairs).

Quality for the section 8 verdict: steps 2-10, without choose and race (at chance here), 7 skills; one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 70,70 | 0.80 | 0.76 | SAME | - |
| T4 vs T3 | 70,70 | 0.83 | 0.80 | SAME | - |
| T6 vs T5 | 70,70 | 0.75 | 0.73 | SAME | - |

Reuse test on quality in smells: **neither** (0 for, 0 against, of 3 pairs).
Library test on quality, reported and not counted: T6 0.75 vs T2 0.80, SAME.

Verdict in smells, lines and quality together (PREREG section 8): **mixed**.

Library test on lines in smells (PREREG section 7, a second verdict; steps 2-10): T6 69.8 vs T2 87.5 (n = 90, 90), DIFFERENT, T6 lower: **Timm wins**.

![smells](smells.svg)


## xomo

Mean new lines per step (N = trials per treatment; T7 is the hand-written ladder, one observation).

| treatment | N | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | total | mean 2-10 | slope 2-10 | failed | no valid RESULT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 python, no reuse | 10 | 81 | 110 | 121 | 127 | 137 | 100 | 146 | 153 | 122 | 128 | 1224 | 127.1 | +2.3 | 0 | 0 |
| T2 python, reuse | 10 | 84 | 105 | 116 | 56 | 96 | 111 | 88 | 132 | 58 | 71 | 918 | 92.6 | -2.8 | 0 | 0 |
| T3 sklearn, no reuse | 10 | 69 | 89 | 118 | 103 | 117 | 100 | 116 | 130 | 101 | 123 | 1065 | 110.6 | +2.3 | 0 | 0 |
| T4 sklearn, reuse | 10 | 72 | 81 | 99 | 68 | 93 | 92 | 91 | 126 | 59 | 75 | 857 | 87.3 | -0.5 | 0 | 0 |
| T5 ezr, no reuse | 10 | 26 | 55 | 59 | 38 | 84 | 71 | 41 | 88 | 63 | 51 | 577 | 61.3 | +0.9 | 0 | 0 |
| T6 ezr, reuse | 10 | 27 | 56 | 60 | 49 | 79 | 77 | 69 | 100 | 54 | 57 | 629 | 66.9 | +1.3 | 0 | 0 |
| T7 human, reuse | - | built on smells only; see the transfer table |

% of the treatment's total new code, per step (what the histogram plots).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 6.6 | 9.0 | 9.9 | 10.4 | 11.2 | 8.2 | 11.9 | 12.5 | 10.0 | 10.5 |
| T2 | 9.2 | 11.4 | 12.7 | 6.1 | 10.4 | 12.1 | 9.6 | 14.4 | 6.3 | 7.7 |
| T3 | 6.5 | 8.4 | 11.1 | 9.6 | 11.0 | 9.4 | 10.8 | 12.2 | 9.5 | 11.5 |
| T4 | 8.3 | 9.5 | 11.6 | 7.9 | 10.9 | 10.7 | 10.7 | 14.7 | 6.9 | 8.8 |
| T5 | 4.5 | 9.5 | 10.3 | 6.6 | 14.6 | 12.3 | 7.2 | 15.2 | 10.9 | 8.9 |
| T6 | 4.3 | 8.9 | 9.6 | 7.8 | 12.6 | 12.3 | 10.9 | 15.9 | 8.6 | 9.0 |

Mean quality per skill (0..1, harness/score.py).

| treatment | remember | guess | certify | flow | blame | justify | choose | fix | spot | race | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 0.99 | 0.27 | 1.00 | 0.39 | 0.11 | 0.97 | 0.90 | 0.74 | 0.34 | 0.91 | 0.66 |
| T2 | 0.99 | 0.27 | 1.00 | 0.38 | 0.14 | 1.00 | 0.65 | 0.84 | 0.36 | 0.65 | 0.63 |
| T3 | 0.99 | 0.48 | 1.00 | 0.62 | 0.12 | 1.00 | 0.93 | 1.00 | 0.70 | 0.90 | 0.77 |
| T4 | 0.99 | 0.33 | 1.00 | 0.61 | 0.14 | 1.00 | 0.90 | 1.00 | 0.62 | 0.91 | 0.75 |
| T5 | 0.99 | 0.27 | 1.00 | 0.46 | 0.12 | 1.00 | 0.83 | 1.00 | 0.42 | 0.87 | 0.70 |
| T6 | 0.99 | 0.28 | 1.00 | 0.45 | 0.13 | 1.00 | 0.91 | 0.96 | 0.32 | 0.88 | 0.69 |
| T7 | 0.99 | 0.31 | 1.00 | 0.38 | 0.14 | 1.00 | 0.88 | 1.00 | 0.56 | 0.88 | 0.71 |

Random baseline for choose and race: the best of 12 rows drawn at random scores 0.85 on average.

`same` on every pair, new lines (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 2-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 90,90 | 127.08 | 92.61 | 1.34 | 0.65 | 3.43 | **DIFFERENT** |
| T1 vs T3 | 90,90 | 127.08 | 110.60 | 0.83 | 0.44 | 2.61 | **DIFFERENT** |
| T1 vs T4 | 90,90 | 127.08 | 87.29 | 1.84 | 0.81 | 4.47 | **DIFFERENT** |
| T1 vs T5 | 90,90 | 127.08 | 61.27 | 3.19 | 0.98 | 5.96 | **DIFFERENT** |
| T1 vs T6 | 90,90 | 127.08 | 66.93 | 2.81 | 0.95 | 5.59 | **DIFFERENT** |
| T2 vs T3 | 90,90 | 92.61 | 110.60 | 0.74 | 0.38 | 2.39 | **DIFFERENT** |
| T2 vs T4 | 90,90 | 92.61 | 87.29 | 0.21 | 0.12 | 1.64 | **DIFFERENT** |
| T2 vs T5 | 90,90 | 92.61 | 61.27 | 1.25 | 0.60 | 3.21 | **DIFFERENT** |
| T2 vs T6 | 90,90 | 92.61 | 66.93 | 1.00 | 0.51 | 2.76 | **DIFFERENT** |
| T3 vs T4 | 90,90 | 110.60 | 87.29 | 1.16 | 0.61 | 3.35 | **DIFFERENT** |
| T3 vs T5 | 90,90 | 110.60 | 61.27 | 2.59 | 0.93 | 5.29 | **DIFFERENT** |
| T3 vs T6 | 90,90 | 110.60 | 66.93 | 2.20 | 0.87 | 4.92 | **DIFFERENT** |
| T4 vs T5 | 90,90 | 87.29 | 61.27 | 1.25 | 0.62 | 3.13 | **DIFFERENT** |
| T4 vs T6 | 90,90 | 87.29 | 66.93 | 0.94 | 0.50 | 2.53 | **DIFFERENT** |
| T5 vs T6 | 90,90 | 61.27 | 66.93 | 0.27 | 0.13 | 0.82 | **SAME** |

`same` on every pair, quality (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, all three; one value per trial per step, steps 1-10).

| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |
|---|---|---|---|---|---|---|---|
| T1 vs T2 | 100,100 | 0.66 | 0.63 | 0.10 | 0.02 | 0.92 | **SAME** |
| T1 vs T3 | 100,100 | 0.66 | 0.77 | 0.33 | 0.17 | 1.70 | **DIFFERENT** |
| T1 vs T4 | 100,100 | 0.66 | 0.75 | 0.25 | 0.14 | 1.13 | **SAME** |
| T1 vs T5 | 100,100 | 0.66 | 0.70 | 0.09 | 0.05 | 0.49 | **SAME** |
| T1 vs T6 | 100,100 | 0.66 | 0.69 | 0.08 | 0.04 | 0.49 | **SAME** |
| T1 vs T7 | 100,100 | 0.66 | 0.71 | 0.15 | 0.09 | 0.99 | **SAME** |
| T2 vs T3 | 100,100 | 0.63 | 0.77 | 0.45 | 0.21 | 2.55 | **DIFFERENT** |
| T2 vs T4 | 100,100 | 0.63 | 0.75 | 0.37 | 0.16 | 1.98 | **DIFFERENT** |
| T2 vs T5 | 100,100 | 0.63 | 0.70 | 0.20 | 0.08 | 1.27 | **SAME** |
| T2 vs T6 | 100,100 | 0.63 | 0.69 | 0.19 | 0.07 | 1.13 | **SAME** |
| T2 vs T7 | 100,100 | 0.63 | 0.71 | 0.26 | 0.11 | 1.06 | **SAME** |
| T3 vs T4 | 100,100 | 0.77 | 0.75 | 0.07 | 0.02 | 0.64 | **SAME** |
| T3 vs T5 | 100,100 | 0.77 | 0.70 | 0.24 | 0.11 | 1.34 | **SAME** |
| T3 vs T6 | 100,100 | 0.77 | 0.69 | 0.25 | 0.13 | 1.48 | **DIFFERENT** |
| T3 vs T7 | 100,100 | 0.77 | 0.71 | 0.18 | 0.09 | 1.56 | **DIFFERENT** |
| T4 vs T5 | 100,100 | 0.75 | 0.70 | 0.16 | 0.08 | 0.85 | **SAME** |
| T4 vs T6 | 100,100 | 0.75 | 0.69 | 0.18 | 0.10 | 1.06 | **SAME** |
| T4 vs T7 | 100,100 | 0.75 | 0.71 | 0.11 | 0.05 | 0.99 | **SAME** |
| T5 vs T6 | 100,100 | 0.70 | 0.69 | 0.01 | 0.01 | 0.49 | **SAME** |
| T5 vs T7 | 100,100 | 0.70 | 0.71 | 0.06 | 0.03 | 0.64 | **SAME** |
| T6 vs T7 | 100,100 | 0.69 | 0.71 | 0.07 | 0.04 | 0.71 | **SAME** |

Early (steps 2-5) vs late (steps 6-10) new lines within each treatment: does the line fall?

| treatment | mean 2-5 | mean 6-10 | verdict | falling? |
|---|---|---|---|---|
| T1 | 123.8 | 129.7 | SAME | no |
| T2 | 93.2 | 92.1 | SAME | no |
| T3 | 106.6 | 113.8 | DIFFERENT | no |
| T4 | 85.5 | 88.7 | SAME | no |
| T5 | 59.2 | 62.9 | SAME | no |
| T6 | 61.3 | 71.5 | DIFFERENT | no |

Did the reuse arms reuse? Share of steps 2-10 whose script imports an earlier step's file (PREREG section 5, known limit 8). A reuse arm that seldom reuses will look like its twin.

| treatment | steps 2-10 | import an earlier file | share |
|---|---|---|---|
| T2 python, reuse | 90 | 90 | 1.00 |
| T4 sklearn, reuse | 90 | 90 | 1.00 |
| T6 ezr, reuse | 90 | 12 | 0.13 |

The reuse test on new lines (PREREG section 7): each reuse arm against its twin, steps 2-10, one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 90,90 | 92.6 | 127.1 | DIFFERENT | for Timm |
| T4 vs T3 | 90,90 | 87.3 | 110.6 | DIFFERENT | for Timm |
| T6 vs T5 | 90,90 | 66.9 | 61.3 | SAME | - |

Reuse test on lines in xomo: **Timm wins** (2 for, 0 against, of 3 pairs).

Quality for the section 8 verdict: steps 2-10, 9 skills; one value per trial per step.

| pair | n | mean reuse arm | mean twin | `same` | counts |
|---|---|---|---|---|---|
| T2 vs T1 | 90,90 | 0.59 | 0.63 | SAME | - |
| T4 vs T3 | 90,90 | 0.72 | 0.75 | SAME | - |
| T6 vs T5 | 90,90 | 0.66 | 0.66 | SAME | - |

Reuse test on quality in xomo: **neither** (0 for, 0 against, of 3 pairs).
Library test on quality, reported and not counted: T6 0.66 vs T2 0.59, SAME.

Verdict in xomo, lines and quality together (PREREG section 8): **Timm wins**.

Library test on lines in xomo (PREREG section 7, a second verdict; steps 2-10): T6 66.9 vs T2 92.6 (n = 90, 90), DIFFERENT, T6 lower: **Timm wins**.

![xomo](xomo.svg)


## Verdicts

Lines decides and quality can veto either side's win (PREREG sections 7 and 8). Overall: a side holds if it holds in at least two of the three domains; pending while any domain is.

| domain | reuse test on lines | reuse test on quality | verdict |
|---|---|---|---|
| smells | mixed | neither | **mixed** |
| deeparch | Timm wins | neither | **Timm wins** |
| xomo | Timm wins | neither | **Timm wins** |
| overall | Timm wins | neither | **Timm wins** |

The library test on lines, a second verdict (PREREG section 7): T6 against T2, steps 2-10. It does not change the verdict above.

| domain | library test on lines |
|---|---|
| smells | Timm wins |
| deeparch | Timm wins |
| xomo | Timm wins |
| overall | **Timm wins** |

## Transfer across domains (T7 only)

New lines under machine/ (raw added lines, git diff --numstat). Build: smells, step0 to step10. Each transfer: the lines added to extend the same code to one more domain. One hand-written ladder, so one observation per number: described, not tested.

| domain | tags | new lines | ratio to build |
|---|---|---|---|
| smells (build) | step0..step10 | 645 | 1.00 |
| deeparch | step10..xfer2 | 33 | 0.05 |
| xomo | xfer2..xfer3 | 13 | 0.02 |

Did the later transfer cost no more than the earlier one (Timm's prediction)? yes (13 vs 33).

Quality of the ladder at each tag: mean quality (0..1) over the ten skills and the trials, from `harness/t7.py --tag`. A domain is scored from the tag at which the ladder first handles it, and again at each later tag, so a transfer that harms an earlier domain shows. The ladder tests only check that each skill runs and prints a valid RESULT; this is the check that it still answers well. Described, not tested, and no cutoff is set.

| tag | smells | deeparch | xomo |
|---|---|---|---|
| step10 | 0.93 | - | - |
| xfer2 | 0.93 | 0.82 | - |
| xfer3 | 0.93 | 0.82 | 0.71 |

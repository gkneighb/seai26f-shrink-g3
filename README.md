# seai26f-shrink-g3
CSC 591 shrinking-code project, group G3.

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

# Training data audit and split summary

Official test labels were not analyzed. All figures below concern official training data.

| Dataset | Train images | Validation images | Train groups | Validation groups |
|---|---:|---:|---:|---:|
| GTSDB | 500 | 100 | 19 | 5 |
| GTSRB | 31379 | 7830 | 1046 | 261 |

## Annotation findings

- gtsdb: 1 duplicate_annotation.

- GTSDB valid training boxes: 851; shortest side range: 17–124 pixels.
- GTSDB boxes with shortest side <32 pixels: 299.
- GTSDB empty scenes preserved: 94.
- Group and exact pixel-hash overlap between train and validation: zero for both datasets (asserted).

## Limitations

- Scene grouping uses an image-similarity heuristic. Visual inspection reduces risk but cannot establish absence of every near duplicate.
- Approximately 20% of groups are held out; image counts need not be exactly 80/20.
- Invalid annotations are excluded with audit entries; raw source annotations are preserved.
- Manifest hashes record the current split; do not tune splits after looking at final-test performance.

## Per-class coverage

- GTSDB train: 43 classes; absent class IDs: [].
- GTSDB validation: 30 classes; absent class IDs: [0, 21, 22, 24, 27, 29, 31, 32, 33, 37, 39, 41, 42].
- GTSRB train: 43 classes; absent class IDs: [].
- GTSRB validation: 43 classes; absent class IDs: [].

## Class counts

| Dataset | Class | Train | Validation |
|---|---:|---:|---:|
| GTSDB | 0 | 4 | 0 |
| GTSDB | 1 | 25 | 23 |
| GTSDB | 2 | 55 | 4 |
| GTSDB | 3 | 14 | 7 |
| GTSDB | 4 | 27 | 4 |
| GTSDB | 5 | 29 | 8 |
| GTSDB | 6 | 15 | 2 |
| GTSDB | 7 | 29 | 8 |
| GTSDB | 8 | 45 | 2 |
| GTSDB | 9 | 26 | 6 |
| GTSDB | 10 | 57 | 6 |
| GTSDB | 11 | 21 | 5 |
| GTSDB | 12 | 46 | 8 |
| GTSDB | 13 | 37 | 15 |
| GTSDB | 14 | 17 | 4 |
| GTSDB | 15 | 8 | 2 |
| GTSDB | 16 | 5 | 2 |
| GTSDB | 17 | 18 | 7 |
| GTSDB | 18 | 21 | 6 |
| GTSDB | 19 | 1 | 1 |
| GTSDB | 20 | 8 | 1 |
| GTSDB | 21 | 5 | 0 |
| GTSDB | 22 | 9 | 0 |
| GTSDB | 23 | 12 | 1 |
| GTSDB | 24 | 2 | 0 |
| GTSDB | 25 | 18 | 3 |
| GTSDB | 26 | 8 | 3 |
| GTSDB | 27 | 3 | 0 |
| GTSDB | 28 | 6 | 3 |
| GTSDB | 29 | 4 | 0 |
| GTSDB | 30 | 12 | 2 |
| GTSDB | 31 | 1 | 0 |
| GTSDB | 32 | 3 | 0 |
| GTSDB | 33 | 13 | 0 |
| GTSDB | 34 | 7 | 2 |
| GTSDB | 35 | 12 | 3 |
| GTSDB | 36 | 6 | 2 |
| GTSDB | 37 | 1 | 0 |
| GTSDB | 38 | 43 | 14 |
| GTSDB | 39 | 4 | 0 |
| GTSDB | 40 | 6 | 1 |
| GTSDB | 41 | 6 | 0 |
| GTSDB | 42 | 7 | 0 |
| GTSRB | 0 | 180 | 30 |
| GTSRB | 1 | 1770 | 450 |
| GTSRB | 2 | 1800 | 450 |
| GTSRB | 3 | 1140 | 270 |
| GTSRB | 4 | 1590 | 390 |
| GTSRB | 5 | 1500 | 360 |
| GTSRB | 6 | 330 | 90 |
| GTSRB | 7 | 1140 | 300 |
| GTSRB | 8 | 1140 | 270 |
| GTSRB | 9 | 1170 | 300 |
| GTSRB | 10 | 1620 | 390 |
| GTSRB | 11 | 1050 | 270 |
| GTSRB | 12 | 1680 | 420 |
| GTSRB | 13 | 1740 | 420 |
| GTSRB | 14 | 630 | 150 |
| GTSRB | 15 | 510 | 120 |
| GTSRB | 16 | 330 | 90 |
| GTSRB | 17 | 900 | 210 |
| GTSRB | 18 | 960 | 240 |
| GTSRB | 19 | 180 | 30 |
| GTSRB | 20 | 300 | 60 |
| GTSRB | 21 | 270 | 60 |
| GTSRB | 22 | 300 | 90 |
| GTSRB | 23 | 420 | 90 |
| GTSRB | 24 | 210 | 60 |
| GTSRB | 25 | 1200 | 300 |
| GTSRB | 26 | 480 | 120 |
| GTSRB | 27 | 180 | 60 |
| GTSRB | 28 | 420 | 120 |
| GTSRB | 29 | 210 | 60 |
| GTSRB | 30 | 360 | 90 |
| GTSRB | 31 | 630 | 150 |
| GTSRB | 32 | 180 | 60 |
| GTSRB | 33 | 539 | 150 |
| GTSRB | 34 | 330 | 90 |
| GTSRB | 35 | 960 | 240 |
| GTSRB | 36 | 300 | 90 |
| GTSRB | 37 | 180 | 30 |
| GTSRB | 38 | 1650 | 420 |
| GTSRB | 39 | 240 | 60 |
| GTSRB | 40 | 300 | 60 |
| GTSRB | 41 | 180 | 60 |
| GTSRB | 42 | 180 | 60 |

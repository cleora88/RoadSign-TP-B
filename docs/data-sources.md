# Official dataset sources

Checked 2026-11-30 against publisher-hosted archive descriptions:

- GTSDB: https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html
- GTSRB: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html

These confirm the archive names and roles. GTSDB has 900 complete scenes with the historic 600/300 training/test division. GTSRB Final_Training is training data; Final_Test and Final_Test_GT are reserved for the final evaluation.

All four direct archive URLs also returned HTTP 200 to HEAD requests, and remote Content-Length matched each local archive size. Results are saved in archive-provenance.json. Matching size is not a content checksum.

Local archive SHA-256 values were computed independently and recorded in local-archive-inventory.json. The publisher description pages did not supply SHA-256 values; this is a provenance/filename check, not an independent publisher-signature verification.

## Coordinate convention

Source ROI right/bottom coordinates are interpreted as inclusive and converted with x2+1/y2+1 to the project's exclusive xyxy representation. Preserve original annotations in data/raw. Check validity against image dimensions; do not silently clip bad boxes. GTSRB classifiers will use the complete provided crop rather than recropping its ROI unless a validation experiment justifies otherwise.

## Split policy

Seed 2026, approximately 20% validation by whole groups. GTSRB group identifiers combine class and track, and exact duplicate images merge groups. GTSDB starts with blocks of 20 consecutive images; exact duplicates and image pairs with 64-bit difference-hash Hamming distance <=6 and thumbnail mean luminance difference <=12 merge blocks. Connected components are indivisible. Group sizes can change the validation fraction. GTSDB grouping is heuristic and needs visual review before training.

Only training annotations are audited. Official test images/labels are extracted and inventoried but never used for tuning or exploratory metrics. Group overlap and exact pixel duplicate overlap between train and validation are asserted to be zero.

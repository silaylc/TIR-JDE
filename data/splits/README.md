# Sequence splits

The lists in this folder are committed to Git and are not changed once created. Each line holds one sequence name.

- `bsb_train.txt`: BSB training sequences (102)
- `bsb_test.txt`: BSB test sequences (98; labels are withheld)
- `val.txt`: validation group held out from the BSB training sequences. It is created once:
  ```bash
  python -m tir_jde.pipeline make-val strong_baseline_bsb --fraction 0.15 --seed 0
  ```
  For each family (`BB2P_02` → `BB2P`), 15% of its sequences (at least one) are drawn at random with a fixed seed. Every family keeps at least one sequence in training, so the family mix in validation matches the training data (16 sequences: 5 from T, 3 from C, one from each other family; Takeoff has a single sequence and stays in training).
  **Scene clusters are never split.** Near-identical recordings (image fingerprint similarity ≥ 0.999) go entirely to validation or entirely to training. Otherwise the validation score would be inflated by leakage.
  The command does not run without `--force` if the file already exists.
- `bsb_track3_map.csv`: for each BSB training sequence, its Track 3 counterpart (`MultiUAV-xxx`) and its scene cluster. Labels were matched against each other (102/102 unique). BSB training labels are identical to the Track 3 labels.

Sequences that are not used in any split are listed under `exclude` in `configs/data/bsb.yaml`. The label errors in the Strong Baseline release were not corrected in BSB:

| BSB | Track 3 | Issue |
|---|---|---|
| T_13 | MultiUAV-230 | wrong label |
| BB2P_01 | MultiUAV-294 | missing label |

The training set is `bsb_train.txt` − `val.txt` − `exclude` (84 sequences).

- `dev.txt`: a few sequences selected for tracker development.

If a list changes, the preprocessing output is written to a new folder with a new split hash.

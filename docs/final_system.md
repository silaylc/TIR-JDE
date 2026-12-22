# Final system and reproduction notes

## Model and identity path

The final detector starts from the published single-class ViA YOLOv12n weights. A stride-four P2 adapter combines the backbone P2 map (layer 2) and the upsampled P3 neck map (layer 14). Its initial detector head is derived from the compatible P3 branches. The subsequent joint multi-scale training uses P2/P3/P4/P5 predictions; the inherited backbone and normalization statistics are protected, and the neck and native detection heads are progressively unfrozen. The selected joint detector checkpoint was epoch 10. The run stopped at epoch 15 of 20 after five epochs without proxy improvement, following four separate P2 warm-up epochs. Input canvas for the detector is 1600 × 1280 (width × height). NMS uses IoU 0.70 and a 0.05 score floor for cached boxes.

Identity features are read using 2 × 2 ROI Align at strides 4 and 8, yielding 256 values per scale (512 concatenated). P2 uses the target box and P3 uses a 2.5× context region. The separate identity-head training uses frozen detector features, a 128-dimensional L2-normalized output, and box-level FiLM quality descriptors (SNR, contrast, log-area). This is shared detector-feature reuse, not a claim that the final identity loss jointly backpropagated into the detector. Training/validation ROI counts were 683,379 / 120,442 across 84 / 16 sequences; training identities: 2,277.

The final chosen FiLM checkpoint was trained for 25,000 iterations. At the initial 3,000-iteration comparison, top-1 at gaps 10/30 improved from 77.70%/48.35% (JDE) to 79.91%/50.93% (FiLM). These probe scores measure identity retrieval, not MOT HOTA.

## Association and offline postprocessing

The final V4 settings are recorded in `configs/tracker/tir_jde_final.json`. The tracker uses a size-adaptive normalized Wasserstein distance, confidence-dependent Kalman update, ORU and sparse optical flow with a camera-motion reliability gate. Appearance costs are only used for competing candidates: candidates must satisfy the geometric threshold of 0.85 and lie within a margin of 0.20 of a row or column minimum with at least two candidates. The cosine cost is centered over eligible competitors, then added with strength 0.45 and clipped to the geometrical threshold. Unambiguous costs are retained. The legacy hook is named `r`, but the selected mode is `tie`; the adaptive reliability formula is disabled.

The final prediction sequence uses first-frame initialization, conservative size calibration, motion-based linking (25-frame maximum link gap, gate 1.0), interpolation (up to 30 frames subject to motion and overlap checks), and size smoothing (0.75). Later frames are used for offline track refinement; therefore the system should not be described as a strictly online tracker.

## Reproduction status

The [weights directory](../weights/) contains the project checkpoints. Set `p2_init` to the absolute path of `best_branch.pt` and `joint_checkpoint` to the absolute path of `best_joint.pt`. Point `weight` to the external ViA checkpoint. The corresponding digest fields are `p2_sha256`, `checkpoint_sha256` and `sha256`. Use joint `config_id` `1643aeca439027b1d6ef1a1f9ed62e5598a1726fea8d4a8873f454ef757bfa54`. The branch and detector dictionaries use keys `branch` and `model`. Both identity checkpoints include `state` and `norm`. Use the FiLM checkpoint for the final embedding bank. Only load trusted checkpoints.

Run `python scripts/final/export_tracker.py ./build/v4_selective` from the repository root to inspect the patched tracker modules. The CLI generates the same modules automatically. The final research-run detector scripts are extracted from the training and inference notebooks:

- `scripts/final/train_p2_branch.py`: frozen ViA, initial P2 branch training.
- `scripts/final/train_joint_p2.py`: progressive joint multi-scale fine-tuning and validation inference.
- `scripts/final/official_joint_infer.py`: inference from the chosen joint checkpoint.
- `tir_jde/trackers/final_selective.py`: command-line entry point operating on cached boxes and identity banks. It builds the exact validated selective tracker patch in a temporary directory, without editing the original tracker modules.

These GPU scripts consume a JSON configuration specifying the local paths, hashes, sequence lists and item manifests used by the research notebooks. Use the compatible native ViA fork, not an arbitrary current Ultralytics version. The following provenance identifies the base models/code:

| Artifact | Reference |
|---|---|
| Research tracker source | `ba825ea6e3df983d1af1b1df62cb948fd8446c3a` in this repository |
| Upstream BoT-SORT | `a97bba3252814543a48286b74ef182e731f38221` in wish44165/YOLOv12-BoT-SORT-ReID |
| ViA checkpoint SHA-256 | `292b9e56fcce41b36674ab60925762a5ea3e3c8293b91d84b4fcc980082a13a5` |
| P2 initializer SHA-256 | `4ee58cc113873a242ad6517faeda0339914426fdb727fedd8f60825186bdb72f` |
| Joint checkpoint SHA-256 | `3381c51f90d07d5fd4f500cb44170e34bec4381e2227279851bb26cd3b3dc037` |

The final command-line tracker expects the following local inputs:

- `dets/<sequence>.txt`: frame (one-based), x1, y1, x2, y2, confidence, in original image coordinates.
- `first_frame/<sequence>.txt`: frame, ID, x, y, width, height; **only frame 1**. Empty files are valid. Optional extra columns are ignored.
- `images/<sequence>/00000.jpg ...`: consecutive zero-based frame filenames.
- `embeddings/<sequence>.npz`: float arrays `det_emb` and `gt1_emb` with shape (N,128), aligned exactly to the detection and seed row order, respectively.
- `sequences.txt`: one sequence name per line.
- A checkout of upstream BoT-SORT at the pinned revision.

Example (paths are placeholders):

```bash
python -m tir_jde.trackers.final_selective \
  --dets ./cache/dets --first-frame ./data/first_frame \
  --images ./data/images --embeddings ./cache/film \
  --sb-root ./external/YOLOv12-BoT-SORT-ReID/BoT-SORT \
  --sequences ./data/sequences.txt --out ./reports/final_tracks
```

The command writes 10-column internal MOT files, per-sequence receipts and aggregate counters. The competition format has 9 columns: use the organizer's official sample for the final archive layout. The original release notebook generated that archive with exact first-frame ID alignment. Neither test annotations beyond frame 1 nor a score-based oracle is consumed by this tracker entry point. Checkpoint extraction and the full GPU identity training/data manifest preparation have not yet been packaged as a standalone command; image data and the upstream ViA checkpoint remain external. This release branch has syntax, exact patch hash and synthetic tracker utility checks, but the refactored command line has not been rerun over the entire dataset.

## Evaluation and limitations

See the README for validation and exploratory local comparison. HOTA is computed using combined-sequence TrackEval S0; per-sequence arithmetic HOTA is a distinct S1 score. All values are in percent points. The exact local 98-sequence S0 HOTA values were 62.7502 / 65.0104 / 65.0814 for ViA + SB / Joint P2 + V4 / final TIR-JDE respectively. IDSW was 3,149 / 943 / 907. Fragmentations were 17,651 / 18,248 / 18,223: identity switches improved substantially, but fragmentation did not beat SB.

# From-scratch tracker

A step-by-step reimplementation of BoT-SORT, written to understand how a tracker works internally.

Stages:

1. SORT: IoU cost, Hungarian matching, track lifecycle
2. ByteTrack: two-round association
3. BoT-SORT Kalman: state with width and height
4. GMC: camera motion compensation
5. Appearance fusion: two gates, appearance memory
6. TIR-JDE: degradation-conditioned reliability weight (`r`)

Each stage is tested on synthetic detections (see [`tools/`](../../tools/README.md)) and compared with the previous stage.

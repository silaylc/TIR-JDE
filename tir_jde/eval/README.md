# Evaluation

Shared evaluation code used by all compared methods.

- `trackeval_runner.py`: wrapper around [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- `protocol.py`: BSB protocol checks (first-frame initialisation)
- `stats.py`: paired comparisons, sequence bootstrap and Holm correction
- `analysis.py`, `boxes.py`: analysis helpers and box utilities

See [`docs/experiments.md`](../../docs/experiments.md) for how these statistics are used.

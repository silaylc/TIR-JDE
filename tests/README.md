# Tests

No GPU or baseline environment is required. The tests use a synthetic dataset (`conftest.py`).

| File | Coverage |
|---|---|
| `test_experiment.py` | config merging, variables, overrides, run names, config hash |
| `test_dataset.py` | splits, preprocessing outputs (YOLO, ReID, tracker input, ground truth) |
| `test_eval.py` | TrackEval wrapper (perfect / ID switch / missing prediction cases) |
| `test_adapters.py` | adapter commands, runner with a fake `ultralytics`, pip package guard |
| `test_pipeline.py` | end to end: preprocess → train → evaluate → visualize → compare, MLflow logging |

```bash
pytest
```

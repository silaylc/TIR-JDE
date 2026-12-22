# Configuration files

Each experiment is a single YAML file, composed from three parts:

```
configs/
├── base.yaml            shared settings: seed, folders, MLflow/DagsHub
├── data/bsb.yaml        dataset: raw data path, split lists, ReID crop settings
├── model/*.yaml         model type, baseline repository + commit, training/tracking parameters
└── experiment/*.yaml    defaults: [base, data/..., model/...] + experiment-specific changes
```

Any value can be overridden from the command line:

```bash
python -m tir_jde.pipeline train configs/experiment/strong_baseline_bsb.yaml seed=1 model.detector.epochs=2
```

Values written as `${VARIABLE:-default}` are read from environment variables (e.g. `BSB_ROOT`, `TIRJDE_WORK`).
The merged configuration used in a run is logged to MLflow, both as parameters and as a `config.yaml` file.

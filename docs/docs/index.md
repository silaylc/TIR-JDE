# TIR-JDE documentation

TIR-JDE is a multi-object tracking system for small targets in thermal infrared UAV imagery.

## Contents

- [Getting started](getting-started.md): environment, data and first run
- [Final system](../final_system.md): final detector, identity path, association and reproduction status
- [Experiments](../experiments.md): experiment log, pre-registration and decisions
- [Model comparison pipeline](../pipeline.md): preprocessing, training, evaluation and logging
- [Common detector](../pilot.md): detector shared by all compared trackers

## Commands

The Makefile contains the central entry points for common tasks:

| Command | Purpose |
|---|---|
| `make create_environment` | create the conda environment |
| `make requirements` | install or update the dependencies |
| `make test` | run the test suite |
| `make lint` | check formatting and style with ruff |
| `make format` | format the source code with ruff |

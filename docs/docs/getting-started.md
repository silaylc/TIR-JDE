# Getting started

This page describes how to set up the project on a clean machine.

1. **Create the environment**

   ```bash
   make create_environment
   conda activate tir-jde
   make requirements
   ```

2. **Get the raw data.** Download the BSB dataset from the [BSB project](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID) and set the `BSB_ROOT` environment variable to its location. Raw data is not stored in this repository.

3. **Prepare the data.** Create the validation split once, then preprocess:

   ```bash
   python -m tir_jde.pipeline make-val strong_baseline_bsb --fraction 0.15 --seed 0
   python -m tir_jde.pipeline preprocess strong_baseline_bsb
   ```

4. **Run the tests** to check the installation:

   ```bash
   make test
   ```

For the full pipeline, see [Model comparison pipeline](pipeline.md). For the final system, see [Final system notes](final_system.md).

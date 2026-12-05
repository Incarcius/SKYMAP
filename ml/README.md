# SKYMAP feature extraction

The Python prototype extracts features from aerial survey imagery. The [technical overview](../docs/PROJECT_OVERVIEW.md) records the building-segmentation experiments, derived attributes and evaluation results. The [dashboard gallery](../dashboard/public/ml_assets/demo_gallery/) contains prepared outputs you can inspect from this checkout.

## Reproducing the pipeline

The [pipeline entry point](src/run_full_pipeline.py) checks for these inputs relative to this directory:

- `data/RGB.png` and `data/GT.png` for the source tile and its ground-truth building mask
- `outputs/model_v2_ckpt.pt`, `outputs/ensemble_member_1.pt` and `outputs/ensemble_member_2.pt` for the trained ensemble

These files were used in the research workspace and are absent from this checkout. With authorized copies in place, run the following from the repository root in a Python virtual environment:

~~~sh
python -m pip install -r ml/requirements.txt
python ml/src/run_full_pipeline.py
~~~

The [original manual](../docs/MANUAL.md) describes the research workspace and generated artifacts. For the included React application, use the [dashboard instructions](../dashboard/README.md).

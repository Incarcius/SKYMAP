# SKYMAP — Drone survey feature extraction

SKYMAP helps a survey analyst inspect features extracted from drone orthophotos. The dashboard displays building footprints, road overlays and water layers where survey evidence is available. The ML prototype also explores roof classification, solar potential and property-tax estimates.

[Open the dashboard](https://skymap-ivory.vercel.app) · [Inspect the annotated sample gallery](dashboard/public/ml_assets/demo_gallery/) · [Read the model evaluation](docs/PROJECT_OVERVIEW.md)

## Run the dashboard

From the repository root, use Node.js 22.12 or newer and npm:

~~~sh
cd dashboard
npm ci
npm run dev
~~~

Open the local address printed by Vite. The dashboard includes survey samples and prepared overlays. You can explore these without training a model.

## Model results and limits

For building segmentation, the project reports an intersection over union (IoU) of 0.401 for the three-model ensemble on one held-out region. Four-fold spatial validation produced a mean IoU of 0.296 across tile edges. Performance varied by region, which matters when interpreting a footprint on a new survey. The four prototype survey crops have no reliable visible water evidence, so their water layers are disabled. [Survey notes](dashboard/public/survey/README.txt)

## Repository guide

| Directory | Contents |
| --- | --- |
| [dashboard/](dashboard/) | React and Leaflet survey interface, demo imagery and build instructions. |
| [ml/](ml/) | Python training, inference and evaluation scripts. The ML guide lists the imagery and checkpoints required to reproduce the pipeline. |
| [docs/](docs/) | Technical overview and the original research workspace manual. |

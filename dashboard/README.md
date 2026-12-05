# SKYMAP dashboard

The React and Leaflet interface displays survey imagery and prepared feature overlays. The [demo gallery](public/ml_assets/demo_gallery/) contains annotated imagery and heatmaps for examining the model output.

## Local development

Run these commands from this directory using Node.js 22.12 or newer:

~~~sh
npm ci
npm run dev
~~~

Use the local URL printed by Vite. To check the production bundle, run `npm run build` followed by `npm run preview`.

## Source and data

- [src/App.jsx](src/App.jsx) is the application entry component.
- [src/components/](src/components/) contains the interface components.
- [public/survey/README.txt](public/survey/README.txt) documents the prototype crops and feature availability.
- [ML source and prerequisites](../ml/README.md) describes the separate model pipeline.

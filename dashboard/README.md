# FabFlow Interactive Dashboard

A Vite + React explainer site for the FabFlow semiconductor scheduling project.

## Features

- Brand-led landing hero with animated wafer visual
- Interactive fab floor (stations + re-entrant routes)
- Action-masking playground for scheduling decisions
- Live results explorer fed by `results/` experiment outputs
- Heuristics vs RL vs CP-SAT trade-off guide

## Run locally

From the repository root (after experiments exist):

```bash
python scripts/sync_dashboard_data.py
cd dashboard
npm install
npm run dev
```

Open the URL Vite prints (default `http://localhost:5173`).

## Production build

```bash
npm run build
npm run preview
```

Static assets land in `dashboard/dist/`.

## Data sync

`public/data/dashboard_data.json` is generated from:

- `results/tables/summary_metrics.csv`
- `results/tables/raw_metrics.csv`
- `results/tables/improvement_vs_fifo.csv`
- `results/experiment_summary.json`

Re-run `python scripts/sync_dashboard_data.py` after each evaluation.

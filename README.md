# EcoWatch — Autonomous Environmental Investigator

Multi-agent environmental change investigator built on **LangGraph**, **OpenCV**, **geospatial Python
(rasterio / pyproj)**, **Sentinel-2 imagery via STAC**, and **Qwen-VL** reasoning.

Pipeline: `Temporal → Vision → Geo → Investigation → Priority → Report`

| Agent | What it does |
| :--- | :--- |
| Temporal | Co-registers the two frames (skips warping for GeoTIFFs on the same grid; ORB+RANSAC otherwise) |
| Vision | Histogram-matched differencing, noise-adaptive thresholding, region segmentation & classification, evidence overlay |
| Geo | Pixel → WGS84 coordinates (exact GeoTIFF transform when available), GeoJSON export |
| Investigation | Qwen-VL reasoning over the evidence image (falls back to offline heuristics automatically) |
| Priority | Urgency score, priority level and response SLA |
| Report | Markdown + JSON report |

## 1. Install
Python 3.10+.
```bash
pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
```

## 2. Quick demo (synthetic imagery, fully offline)
```bash
python main.py
```

## 3. Real satellite imagery (Sentinel-2, free, no key needed)
```bash
python main.py --fetch-satellite --lat 30.0444 --lon 31.2357
python main.py --fetch-satellite --lat 30.0444 --lon 31.2357 --aoi-km 3 --date-range 2026-06-01T00:00:00Z/2026-11-30T23:59:59Z
```
EcoWatch searches the STAC API, picks the **oldest and newest cloud-free acquisitions of the same
Sentinel-2 tile**, streams only a `--aoi-km` window around the point (a few MB, via rasterio) and saves
them as georeferenced GeoTIFFs in `sample_data/`. Default date range: last 120 days.
Add `--no-fallback` to fail loudly instead of using synthetic imagery if the fetch fails.

## 4. Your own drone / aerial / GeoTIFF images
```bash
python main.py --before before.tif --after after.tif
python main.py --before before.jpg --after after.jpg --lat 30.0444 --lon 31.2357 --gsd 0.25 --t0 2026-10-01 --t1 2026-11-29
```
* GeoTIFF inputs: location, CRS and resolution are read from the file automatically.
* PNG/JPG inputs: pass the scene centre `--lat/--lon` and resolution `--gsd` (meters per pixel).
* Large images are downscaled to `--max-dim` (default 1280 px) and the GSD is adjusted accordingly.
* `--domain` forces a category: `new_illegal_dumping_site`, `water_pollution_plume`,
  `deforestation_or_vegetation_loss`, `wildfire_burn_scar` (default `auto`).

Outputs (default `outputs/`, change with `--output-dir`):
`ecowatch_geographic_report.md`, `ecowatch_geographic_report.json`, `affected_regions.geojson`
(open in QGIS / geojson.io), `evidence_annotated.png`.

## 5. Qwen-VL reasoning
Configure in `.env` (see comments in `.env.example`):
* **Local (Ollama):** `ollama pull qwen2.5vl:7b`, keep `QWEN_VL_API_URL=http://localhost:11434/api/chat`.
* **Hosted (DashScope / vLLM / any OpenAI-compatible):** `QWEN_VL_PROVIDER=openai_compat`, set URL, key, model.
* **Offline:** `QWEN_VL_PROVIDER=heuristic`.

If the model can't be reached, a warning is printed and the heuristic reasoner is used, so a run never fails because of it.

## 6. Tuning false positives
In `.env`: raise `CHANGE_DIFF_THRESHOLD` or `MIN_REGION_AREA_M2`. Reports include a data-quality
warning when a large share of the scene is flagged (typically clouds, haze or seasonal change).

## 7. Tests
```bash
pytest -q
```

## 8. Docker
```bash
docker build -t ecowatch .
docker run --rm -v "$(pwd)/outputs:/app/outputs" ecowatch
docker run --rm -v "$(pwd)/outputs:/app/outputs" ecowatch --fetch-satellite --lat 30.0444 --lon 31.2357
```
Pass Qwen-VL settings with `--env-file .env` (to reach Ollama on the host use
`QWEN_VL_API_URL=http://host.docker.internal:11434/api/chat`).

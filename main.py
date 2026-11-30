import argparse
import sys
from pathlib import Path

import cv2

from config import OUTPUT_DIR, SAMPLE_DATA_DIR, DEFAULT_GSD_METERS
from tools.satellite_api import (
    default_date_range,
    fetch_satellite_pair_or_fallback,
    generate_synthetic_aerial_pair,
)
from tools.geo_tools import extract_geotiff_metadata
from graph.workflow import build_ecowatch_graph

DOMAINS = ["auto", "new_illegal_dumping_site", "water_pollution_plume", "deforestation_or_vegetation_loss", "wildfire_burn_scar"]


def _resize_image_file_if_large(image_path: str, out_dir: Path, tag: str, max_dim: int = 1280) -> tuple[str, float]:
    """Downscale oversized images to PNG so the agents finish in seconds. Returns (path, scale)."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_dim <= 0 or longest <= max_dim:
        return image_path, 1.0
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out_dir.mkdir(parents=True, exist_ok=True)
    resized_path = out_dir / f"{Path(image_path).stem}_{tag}_resized_{new_w}x{new_h}.png"
    cv2.imwrite(str(resized_path), resized)
    print(f"[EcoWatch] Downscaled {tag}: {w}x{h} -> {new_w}x{new_h} (max_dim={max_dim})")
    return str(resized_path), scale


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EcoWatch - Autonomous Environmental Investigator")
    parser.add_argument("--before", type=str, default="", help="Path to historical aerial/satellite image (PNG/JPG/GeoTIFF)")
    parser.add_argument("--after", type=str, default="", help="Path to recent aerial/satellite image (PNG/JPG/GeoTIFF)")
    parser.add_argument("--fetch-satellite", action="store_true", help="Fetch a Sentinel-2 before/after pair for --lat/--lon")
    parser.add_argument("--date-range", type=str, default="", help="STAC datetime range 'start/end' (default: last 120 days)")
    parser.add_argument("--aoi-km", type=float, default=5.0, help="Side length of the satellite AOI window in km")
    parser.add_argument(
        "--no-fallback", action="store_true", help="Fail instead of using synthetic imagery when satellite fetch fails"
    )
    parser.add_argument("--lat", type=float, default=30.0444, help="Scene center latitude (WGS84)")
    parser.add_argument("--lon", type=float, default=31.2357, help="Scene center longitude (WGS84)")
    parser.add_argument("--gsd", type=float, default=None, help=f"Ground Sample Distance m/px (default {DEFAULT_GSD_METERS}, auto for GeoTIFF/satellite)")
    parser.add_argument("--max-dim", type=int, default=1280, help="Max image dimension (px) before running agents (0 = never resize)")
    parser.add_argument("--t0", type=str, default="T0 (historical)", help="Historical image timestamp")
    parser.add_argument("--t1", type=str, default="T1 (recent)", help="Recent image timestamp")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Where reports are written")
    parser.add_argument("--domain", type=str, default="auto", choices=DOMAINS, help="Environmental anomaly domain")
    return parser


def run(args: argparse.Namespace) -> dict:
    before_path, after_path = args.before, args.after
    t0, t1 = args.t0, args.t1
    source_label = "aerial_imagery"
    center_lat, center_lon = args.lat, args.lon
    gsd = args.gsd if args.gsd is not None else DEFAULT_GSD_METERS

    if args.fetch_satellite:
        date_range = args.date_range or default_date_range()
        print(f"[EcoWatch] Querying STAC API for ({args.lat}, {args.lon}) in {date_range} ...")
        before_path, after_path, t0, t1, source_label = fetch_satellite_pair_or_fallback(
            args.lat,
            args.lon,
            date_range,
            SAMPLE_DATA_DIR,
            aoi_size_m=args.aoi_km * 1000.0,
            allow_synthetic_fallback=not args.no_fallback,
        )
        print(f"[EcoWatch] Imagery source: {source_label}")
        if source_label.startswith("stac_satellite") and args.gsd is None:
            gsd = 10.0  # Sentinel-2 visual (TCI) native resolution
    elif not before_path and not after_path:
        print("[EcoWatch] No input images provided -> generating synthetic aerial demo pair...")
        before_path, after_path = generate_synthetic_aerial_pair(SAMPLE_DATA_DIR)
        source_label = "synthetic_aerial_demo"
    else:
        for p in (before_path, after_path):
            if not Path(p).is_file():
                raise FileNotFoundError(f"Input image not found: {p}")

    # GeoTIFF inputs carry their own location and resolution; read them before any resizing.
    tif_meta = extract_geotiff_metadata(before_path) or extract_geotiff_metadata(after_path)
    if tif_meta:
        center_lat, center_lon = tif_meta["center_lat"], tif_meta["center_lon"]
        if args.gsd is None:
            gsd = tif_meta["gsd_meters_per_px"]
        print(f"[EcoWatch] GeoTIFF georeference: center=({center_lat}, {center_lon}), GSD={gsd} m/px, CRS={tif_meta['crs']}")
        if source_label == "aerial_imagery":
            source_label = "geotiff_embedded_metadata"

    before_path, scale_b = _resize_image_file_if_large(before_path, SAMPLE_DATA_DIR, "before", max_dim=args.max_dim)
    after_path, _ = _resize_image_file_if_large(after_path, SAMPLE_DATA_DIR, "after", max_dim=args.max_dim)
    if scale_b < 1.0:
        gsd = gsd / scale_b

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    app = build_ecowatch_graph()
    initial_state = {
        "before_image_path": before_path,
        "after_image_path": after_path,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "gsd_meters_per_px": gsd,
        "before_timestamp": t0,
        "after_timestamp": t1,
        "anomaly_domain": args.domain,
        "imagery_source": source_label,
        "output_dir": str(out_dir),
        "agent_logs": [],
    }
    return app.invoke(initial_state)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)
    if bool(args.before) ^ bool(args.after):
        parser.error("Both --before and --after must be provided together when using local images.")
    if args.fetch_satellite and (args.before or args.after):
        parser.error("Use either --fetch-satellite or --before/--after, not both.")
    if not (-90 <= args.lat <= 90 and -180 <= args.lon <= 180):
        parser.error("--lat must be in [-90, 90] and --lon in [-180, 180].")
    if args.gsd is not None and args.gsd <= 0:
        parser.error("--gsd must be positive.")

    try:
        final_state = run(args)
    except Exception as exc:
        print(f"[EcoWatch][error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("\n=== EcoWatch Multi-Agent Execution Log ===")
    for entry in final_state["agent_logs"]:
        print(entry)

    print("\n=== Final Deliverables ===")
    print("Markdown Report :", final_state["report_paths"]["markdown"])
    print("JSON Report     :", final_state["report_paths"]["json"])
    print("GeoJSON Layer   :", final_state["geojson_path"])
    print("Annotated Image :", final_state["vision_stats"]["overlay_image_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

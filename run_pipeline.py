import sys
import argparse
from pathlib import Path
from typing import List
import glob
from pystac_client import Client

from src.ingestion import (
    ingest_sentinel1,
    ingest_sentinel2,
)
from src.ingestion import (
    load_config,
    build_geometry,
)
from src.utils import (
    ensure_dir,
)
from src import sentinel1, sentinel2
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logging.getLogger('asf_search').setLevel(logging.WARNING)

STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = 'sentinel-2-l2a'
S1_COLLECTION_CANDIDATES = ['sentinel-1-grd', 'sentinel-1-sar', 'sentinel-1']

def run_sentinel1_processing(s1_input: Path, out_root: Path, args):
    s1_output = out_root / "sentinel1"
    ensure_dir(s1_output)

    if not s1_input.exists():
        raise FileNotFoundError(f"[Sentinel-1] Data folder not found: {s1_input}")

    start_row, start_col = args.start
    win = args.win_size

    window = (
        (start_row, start_row + win),
        (start_col, start_col + win)
    )

    print("\n=== Sentinel-1 SAR Pipeline ===")
    print("[Sentinel-1] Input directory :", s1_input)
    print("[Sentinel-1] Output directory:", s1_output)
    print("[Sentinel-1] Read window     :", window)
    filenames = glob.glob(str(s1_input / "*.zip"))
    for f in filenames:
        sentinel1.process_sentinel1_zip(
            f,
            output_dir=s1_output,
            window=window
        )

def run_sentinel2_processing(s2_input: Path, out_root: Path, args):
    s2_output = out_root / "sentinel2"
    ensure_dir(s2_output)

    if not s2_input.exists():
        raise FileNotFoundError(f"[Sentinel-2] Data folder not found: {s2_input}")

    scenes = sentinel2.find_scenes(
        s2_input,
        recursive=args.recursive
    )

    print("\n=== Sentinel-2 Optical Pipeline ===")
    print("[Sentinel-2] Input directory :", s2_input)
    print("[Sentinel-2] Output directory:", s2_output)

    if not scenes:
        print("[Sentinel-2] No Sentinel-2 scenes found")
        return

    print(f"[Sentinel-2] Found {len(scenes)} scene(s)")

    for scene in scenes:
        try:
            sentinel2.process_scene(
                scene,
                s2_output,
                brightness_thresh=args.brightness_thresh
            )
        except Exception as e:
            print("[Sentinel-2] Failed to process scene:", scene)
            print("     ", e)


# ======================================================
# Main pipeline
# ======================================================
def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end Sentinel-1 + Sentinel-2 pipeline\n\n"
            "This command ALWAYS performs:\n"
            "  1. Data ingestion from ASF for Sentinel-1 & stac for Sentinel-2)\n"
            "  2. Sentinel-1 SAR processing (windowed)\n"
            "  3. Sentinel-2 NDVI + cloud-mask processing\n\n"
            "Output structure:\n"
            "  <output_root>/sentinel1/\n"
            "  <output_root>/sentinel2/"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ----------------------------
    # Config / ingestion options
    # ----------------------------
    parser.add_argument(
        "--config", "-c",
        default=str(Path("./config.yaml").resolve()),
        help="Path to YAML configuration file"
    )

    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Override output root directory from config"
    )

    parser.add_argument("--start-date", help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end", help="Override end date (YYYY-MM-DD)")

    parser.add_argument("--center-lat", type=float, help="Override AOI center latitude")
    parser.add_argument("--center-lon", type=float, help="Override AOI center longitude")
    parser.add_argument("--delta", type=float, help="Override AOI half-size (degrees)")


    # ----------------------------
    # Sentinel-1 processing
    # ----------------------------
    parser.add_argument(
        "--win-size", "-w",
        type=int,
        default=2000,
        help="Sentinel-1 SAR window size in pixels"
    )

    parser.add_argument(
        "--start", "-s",
        type=int,
        nargs=2,
        default=[6500, 6500],
        metavar=("ROW", "COL"),
        help=(
            "Starting pixel indices (row, col) for Sentinel-1 window.\n"
            "Final window = [ROW:ROW+win_size, COL:COL+win_size]"
        )
    )

    # ----------------------------
    # Sentinel-2 processing
    # ----------------------------
    parser.add_argument(
        "--brightness-thresh",
        type=float,
        default=3000.0,
        help="Brightness threshold for Sentinel-2 cloud detection"
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search one directory level deeper for Sentinel-2 scenes"
    )

    args = parser.parse_args(argv[1:])

    # ----------------------------
    # Load + override config
    # ----------------------------
    print(Path(args.config))
    cfg = load_config(Path(args.config))

    if args.output:
        cfg["output"]["root"] = args.output
    if args.start_date:
        cfg["time"]["start"] = args.start_date
    if args.end:
        cfg["time"]["end"] = args.end
    if args.center_lat is not None:
        cfg["area"]["center_lat"] = args.center_lat
    if args.center_lon is not None:
        cfg["area"]["center_lon"] = args.center_lon
    if args.delta is not None:
        cfg["area"]["delta"] = args.delta

    geom = build_geometry(cfg["area"])
    start = cfg["time"]["start"]
    end = cfg["time"]["end"]

    out_root = Path(cfg["output"]["root"]).expanduser().resolve()
    s1_dir = out_root / "sentinel1"
    s2_dir = out_root / "sentinel2"

    ensure_dir(s1_dir)
    ensure_dir(s2_dir)

   
    # Download data from ASF (Sentinel-1) and STAC (Sentinel-2)
    client = Client.open(STAC_URL)
    logging.info("Downloading data from ASF for Sentinel-1...")
    ingest_sentinel1(client, geom, start, end, s1_dir)
    logging.info("Sentinel-1 download complete.")
    logging.info("Downloading data from STAC for Sentinel-2...")
    ingest_sentinel2(client, geom, start, end, s2_dir)
    logging.info("Sentinel-2 download complete.")


    # Processing the images for first sentinel-2 and then sentinel-1 data
    out_dir = Path("./outputs")
    logging.info("Starting processing pipeline for sentinel-2 L2A ...")
    run_sentinel2_processing(s2_dir, out_dir, args)
    logging.info("Sentinel-2 processing complete.")
    logging.info("Starting processing pipeline for sentinel-1 SAR ...")
    run_sentinel1_processing(s1_dir, out_dir, args)
    logging.info("Sentinel-1 processing complete.")
    

    print("\nPipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


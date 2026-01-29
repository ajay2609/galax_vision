#!/usr/bin/env python3
"""Ingest Sentinel-1 and Sentinel-2 data using parameters from a YAML config.

The script reads a YAML file (default: ../config.yaml) which should contain at least:

area:
  # either coordinates (polygon) or center/delta
  coordinates: [[lon, lat], ...]    # optional
  center_lat: 19.34                # optional
  center_lon: 74.60                # optional
  delta: 0.02                      # optional, half-size in degrees

time:
  start: '2023-12-01'
  end: '2024-01-01'

output:
  root: '/media/akumar/cycle47/sentinel_data'   # optional

You can override the config path with the first CLI arg.

This script will create separate directories for sentinel-1 and sentinel-2 under the output root
and download band assets (for S2) and available item assets (for S1) into those folders.

Notes:
- Uses pystac_client to query the STAC endpoint (earth-search.aws.element84.com).
- For Sentinel-1 the available STAC collection id may vary; we try 'sentinel-1-grd' and fall back to
  listing item assets and downloading them when present.

"""
from __future__ import annotations
import sys
import os
from pathlib import Path
import yaml
import requests
from pystac_client import Client
import asf_search as asf
from typing import Dict, Any, List
import argparse
import logging
from copy import deepcopy

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Try to use ASF (Alaska Satellite Facility) downloader when available. Some
# STAC Sentinel-1 assets are hosted as s3:// URIs which are easier to obtain
# through ASF's client (or the ASF search/download utilities) when installed.
try:
    import asf_search as asf  # common package name
    ASF_AVAILABLE = True
    print('import asf_search works')
except Exception:
    try:
        import asf_search  # alternate package name
        ASF_AVAILABLE = True
    except Exception:
        ASF_AVAILABLE = False


DEFAULT_CONFIG = {
    'area': {
        'center_lat': 19.345094,
        'center_lon': 74.602578,
        'delta': 0.02,
    },
    'time': {
        'start': '2023-12-01',
        'end': '2024-02-01'
    },
    'output': {
        'root': './sentinel_data'
    }
}

STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = 'sentinel-2-l2a'
S1_COLLECTION_CANDIDATES = ['sentinel-1-grd', 'sentinel-1-sar', 'sentinel-1']


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p

def load_config(path: Path) -> Dict[str, Any]:
    out = deepcopy(DEFAULT_CONFIG)

    if not path.exists():
        print(f"Config file {path} not found, using defaults")
        return out

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    print("Loaded config:", cfg)

    # Merge top-level keys EXCEPT nested ones
    for key, value in cfg.items():
        if key not in ("area", "time", "output"):
            out[key] = value

    # Merge nested sections safely
    for section in ("area", "time", "output"):
        if section in cfg and isinstance(cfg[section], dict):
            out[section].update(cfg[section])

    return out



def build_geometry(area_cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Accept either explicit coordinates or center + delta
    coords = area_cfg.get('coordinates')
    if coords:
        poly = coords
    else:
        lat = float(area_cfg.get('center_lat'))
        lon = float(area_cfg.get('center_lon'))
        d = float(area_cfg.get('delta', 0.02))
        poly = [
            [lon - d, lat - d],
            [lon + d, lat - d],
            [lon + d, lat + d],
            [lon - d, lat + d],
            [lon - d, lat - d]
        ]
    return {"type": "Polygon", "coordinates": [poly]}


def download_url(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"Skipping existing {dst}")
        return
    print(f"Downloading {url} -> {dst}")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with open(dst, 'wb') as fh:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                fh.write(chunk)


def ingest_sentinel2(client: Client, geometry: Dict[str, Any], start: str, end: str, out_dir: Path):
    print("Searching Sentinel-2 (L2A) items...")
    search = client.search(collections=[S2_COLLECTION], intersects=geometry, datetime=f"{start}/{end}")
    items = list(search.items())
    print(f"Found {len(items)} Sentinel-2 items")

    for item in items:
        item_id = item.id.replace(':', '_')
        assets = item.assets
        for band_name in ["red", "green", "blue", "nir", "scl"]:
            if band_name in assets:
                href = assets[band_name].href
                out_path = out_dir / f"{item_id}" / f"{item_id}_{band_name}.tif"
                try:
                    download_url(href, out_path)
                except Exception as e:
                    print(f"Failed to download {href}: {e}")

def ingest_sentinel1(client: Client, geometry: Dict[str, Any], start: str, end: str, out_dir: Path):
        # If ASF client is available, prefer it for Sentinel-1 because it can
        # directly search and download GRD products and often handles cloud/S3
        # endpoints more robustly than a plain HTTP downloader.
        logging.info(f"Ingesting data from ASF for Sentinel-1 from {start} and from {end} ...")
        if ASF_AVAILABLE:
            print("ASF client detected; using ASF search/download for Sentinel-1...")
            try:
                # Build WKT polygon from geometry for ASF search
                coords = geometry.get('coordinates', [])
                if coords and len(coords[0]) >= 4:
                    ring = coords[0]
                    polygon_wkt = "POLYGON((" + ",".join([f"{lon} {lat}" for lon, lat in ring]) + "))"
                else:
                    polygon_wkt = None

                # Use ASF search API similarly to how it appears in local helper scripts
                results = None
                try:
                    results = asf.search(
                        platform=asf.PLATFORM.SENTINEL1,
                        processingLevel=getattr(asf.PRODUCT_TYPE, 'GRD_HD', getattr(asf.PRODUCT_TYPE, 'GRD', None)),
                        beamMode=getattr(asf.BEAMMODE, 'IW', None),
                        intersectsWith=polygon_wkt,
                        start=start,
                        end=end,
                    )
                except Exception:
                    # Some ASF clients expose a simpler search signature; try a fallback
                    try:
                        results = asf.search(polygon_wkt, start=start, end=end)
                        logging.info(f"Found {len(results)} scenes")
                    except Exception as e:
                        print(f"ASF search attempt failed: {e}")
                        results = None

                if results:
                    try:
                        # results may be a container with .download()
                        print(f"ASF: found {len(results)} scenes (attempting download into {out_dir})")
                        out_str = str(out_dir)
                        results.download(path=out_str)
                        print("ASF download finished (check output directory)")
                        return
                    except Exception as e:
                        print(f"ASF download failed: {e}. Falling back to STAC search/download.")
            except Exception as e:
                print(f"Error while attempting ASF flow: {e}. Falling back to STAC search/download.")

        # Fallback: use STAC search/download as before
        print("Searching Sentinel-1 items via STAC endpoint (STAC fallback)...")
        # Try candidate collections
        items = []
        for coll in S1_COLLECTION_CANDIDATES:
            try:
                search = client.search(collections=[coll], intersects=geometry, datetime=f"{start}/{end}")
                items = list(search.items())
                if items:
                    print(f"Using collection {coll}, found {len(items)} items")
                    break
            except Exception:
                continue
        if not items:
            print("No Sentinel-1 items found via STAC. You may need to use ASF or another provider.")
            return

        for item in items:
            item_id = item.id.replace(':', '_')
            assets = item.assets
            if not assets:
                print(f"Item {item_id} has no assets, skipping")
                continue
            for key, asset in assets.items():
                href = asset.href
                # prefer measurement tiffs or safe/zip files
                fname = Path(href).name
                out_path = out_dir / f"{item_id}_{fname}"
                try:
                    print('started downloading sentinel-1 data')
                    download_url(href, out_path)
                    print('download completed')
                except Exception as e:
                    print(f"Failed to download {href}: {e}")
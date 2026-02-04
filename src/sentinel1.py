"""Sentinel-1 processing utilities.

Includes functions for reading, filtering, and analyzing radar data,
as well as saving processed outputs in various formats.
"""
from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from .utils import read_sentinel1_from_zip, lee_filter_simple, fast_glcm_features
from src.geo_image import GeoImage
import logging

def linear_to_db(arr: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Convert linear-scale SAR to dB scale."""
    return 10 * np.log10(arr + epsilon)


def save_raster(arr: np.ndarray, out_path: Path, profile: dict):
    """Save a single-band raster using rasterio."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile_copy = profile.copy()
    profile_copy.update(dtype=rasterio.float32, count=1, compress='lzw')
    with rasterio.open(out_path, 'w', **profile_copy) as dst:
        dst.write(arr.astype(np.float32), 1)


def save_png(arr: np.ndarray, out_path: Path, title: str, cmap: str = 'gray', vmin=None, vmax=None):
    """Save a numpy array as PNG with colorbar and title."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,6))
    plt.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(label=title)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.close()

def process_sentinel1_zip(zip_path: str, output_dir: str = None, window: tuple = None):
    """
    Processes Sentinel-1 ZIP files to extract, filter, and analyze radar data.

    Args:
        zip_path (str): Path to the Sentinel-1 ZIP file.
        output_dir (str, optional): Directory to save processed outputs. Defaults to None.
        window (tuple, optional): Cropping window as (row_start, col_start, height, width). Defaults to None.

    Returns:
        dict: Processed results including linear, dB, filtered, and GLCM features for each polarization.

    """
    output_dir = Path(output_dir) if output_dir else None
    data = read_sentinel1_from_zip(zip_path, crop_window=window)
    results = {}

    scene_id = Path(zip_path).stem

    for pol in ['VV', 'VH']:
        arr, profile = data[pol]
        if profile is not None:
            profile = dict(profile) 

        # Linearize & normalize
        arr_linear = (arr / arr.max())**2
        arr_db = linear_to_db(arr_linear)
        logging.info("%s dB min/max: %.4f/%.4f", pol, arr_db.min(), arr_db.max())

        # Filter
        filtered = lee_filter_simple(arr_linear)
        filtered_db = linear_to_db(filtered)
        logging.info("%s filtered dB min/max: %.4f/%.4f", pol, filtered_db.min(), filtered_db.max())

        # GLCM
        glcm_features = fast_glcm_features(filtered, patch_size=7, levels=32)

        results[pol] = {
            'linear': arr_linear,
            'db': arr_db,
            'filtered': filtered,
            'filtered_db': filtered_db,
            'glcm': glcm_features,
            'profile': profile
        }

        if output_dir:
            out_pol_dir = output_dir / scene_id / pol
            out_pol_dir.mkdir(parents=True, exist_ok=True)
            # Downsample for PNG previews
            downsample_factor = 4
            arr_db_downsampled = arr_db[::downsample_factor, ::downsample_factor]
            filtered_db_downsampled = filtered_db[::downsample_factor, ::downsample_factor]

            # Save PNG previews (with downsampling)
            save_png(arr_db_downsampled, out_pol_dir / f'{scene_id}_linear_db.png', f'{pol} Linear dB', cmap='gray', vmin=None, vmax=None)
            save_png(filtered_db_downsampled, out_pol_dir / f'{scene_id}_filtered_db.png', f'{pol} Filtered dB', cmap='gray', vmin=None, vmax=None)

            # Also save GeoTIFFs for geospatial workflows
            GeoImage(arr_linear, profile).save(out_pol_dir / f'{scene_id}_linear.tif')
            GeoImage(arr_db, profile).save(out_pol_dir / f'{scene_id}_db.tif')
            GeoImage(filtered, profile).save(out_pol_dir / f'{scene_id}_filtered.tif')
            GeoImage(filtered_db, profile).save(out_pol_dir / f'{scene_id}_filtered_db.tif')

            for feat_name, feat_map in glcm_features.items():
                vmin, vmax = np.nanmin(feat_map), np.nanmax(feat_map)
                save_png(feat_map, out_pol_dir / f'{scene_id}_glcm_{feat_name}.png', f'{pol} GLCM {feat_name}', cmap='hot', vmin=vmin, vmax=vmax)
                GeoImage(feat_map.astype(np.float32), profile).save(out_pol_dir / f'{scene_id}_glcm_{feat_name}.tif')

    # Combined VV+VH
    # vv_lin, vh_lin = results['VV']['linear'], results['VH']['linear']
    # combined = (vv_lin + vh_lin)/2
    # filtered_combined = lee_filter_simple(combined)
    # filtered_combined_db = linear_to_db(filtered_combined)
    # logging.info("VV+VH combined filtered dB min/max: %.4f/%.4f", filtered_combined_db.min(), filtered_combined_db.max())

    #glcm_combined = fast_glcm_features(filtered_combined, patch_size=7, levels=16)

    # results['VV_VH_combined'] = {
    #     'linear': combined,
    #     'filtered': filtered_combined,
    #     'filtered_db': filtered_combined_db,
    #     'glcm': glcm_combined
    # }

    # if output_dir:
    #     out_comb_dir = output_dir / scene_id / 'VV_VH_combined'
    #     out_comb_dir.mkdir(parents=True, exist_ok=True)

    #     save_png(filtered_combined_db, out_comb_dir / f'{scene_id}_filtered_db.png', 'VV+VH Filtered dB', cmap='gray', vmin=None, vmax=None)
    #     for feat_name, feat_map in glcm_combined.items():
    #         vmin, vmax = np.nanmin(feat_map), np.nanmax(feat_map)
    #         save_png(feat_map, out_comb_dir / f'{scene_id}_glcm_{feat_name}.png', f'VV+VH GLCM {feat_name}', cmap='hot', vmin=vmin, vmax=vmax)

    return results

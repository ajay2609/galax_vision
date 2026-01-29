from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from .utils import read_sentinel1_from_zip, lee_filter_simple, fast_glcm_features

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
    window: (row_start, col_start, height, width)
    """
    output_dir = Path(output_dir) if output_dir else None
    data = read_sentinel1_from_zip(zip_path, crop_window=window)
    results = {}

    scene_id = Path(zip_path).stem

    for pol in ['VV', 'VH']:
        arr, profile = data[pol]

        # Linearize & normalize
        arr_linear = (arr / arr.max())**2
        arr_db = linear_to_db(arr_linear)
        print(f"{pol} dB min/max: {arr_db.min():.4f}/{arr_db.max():.4f}")

        # Filter
        filtered = lee_filter_simple(arr_linear)
        filtered_db = linear_to_db(filtered)
        print(f"{pol} filtered dB min/max: {filtered_db.min():.4f}/{filtered_db.max():.4f}")

        # GLCM
        glcm_features = fast_glcm_features(filtered_db, patch_size=7, levels=32)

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

            save_png(arr_db, out_pol_dir / f'{scene_id}_linear_db.png', f'{pol} Linear dB', cmap='gray', vmin=None, vmax=None)
            save_png(filtered_db, out_pol_dir / f'{scene_id}_filtered_db.png', f'{pol} Filtered dB', cmap='gray', vmin=None, vmax=None)

            for feat_name, feat_map in glcm_features.items():
                vmin, vmax = np.nanmin(feat_map), np.nanmax(feat_map)
                save_png(feat_map, out_pol_dir / f'{scene_id}_glcm_{feat_name}.png', f'{pol} GLCM {feat_name}', cmap='hot', vmin=vmin, vmax=vmax)

    # Combined VV+VH
    vv_lin, vh_lin = results['VV']['linear'], results['VH']['linear']
    combined = (vv_lin + vh_lin)/2
    filtered_combined = lee_filter_simple(combined)
    filtered_combined_db = linear_to_db(filtered_combined)
    print(f"VV+VH combined filtered dB min/max: {filtered_combined_db.min():.4f}/{filtered_combined_db.max():.4f}")

    glcm_combined = fast_glcm_features(filtered_combined, patch_size=7, levels=16)

    results['VV_VH_combined'] = {
        'linear': combined,
        'filtered': filtered_combined,
        'filtered_db': filtered_combined_db,
        'glcm': glcm_combined
    }

    if output_dir:
        out_comb_dir = output_dir / scene_id / 'VV_VH_combined'
        out_comb_dir.mkdir(parents=True, exist_ok=True)

        save_png(filtered_combined_db, out_comb_dir / f'{scene_id}_filtered_db.png', 'VV+VH Filtered dB', cmap='gray', vmin=None, vmax=None)
        for feat_name, feat_map in glcm_combined.items():
            vmin, vmax = np.nanmin(feat_map), np.nanmax(feat_map)
            save_png(feat_map, out_comb_dir / f'{scene_id}_glcm_{feat_name}.png', f'VV+VH GLCM {feat_name}', cmap='hot', vmin=vmin, vmax=vmax)

    return results

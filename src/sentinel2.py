"""Sentinel-2 processing utilities.

Includes NDVI calculation and a simple
cloud masking function that uses the Scene Classification Layer (SCL) when
available, or brightness thresholding as a fallback.
"""
from typing import Dict, Optional
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List
import numpy as np
from .utils import ndvi,cloud_mask_fallback_brightness,cloud_mask_from_scl,find_band_files,read_band

def load_scene(root: str) -> Dict[str, Optional[np.ndarray]]:
    """Load available Sentinel-2 bands from a directory or single file.

    Returns a dict with keys 'blue','green','red','nir','scl' when available and a
    'profile' entry (from the first band read). Missing bands map to None.
    """
    rootp = Path(root).expanduser()
    files = find_band_files(rootp)
    bands: Dict[str, Optional[np.ndarray]] = {'blue': None, 'green': None, 'red': None, 'nir': None, 'scl': None}
    profile = None
    for k, p in files.items():
        try:
            arr, prof = read_band(p)
            bands[k] = arr
            if profile is None:
                profile = prof
        except Exception as e:
            # don't fail on a single unreadable file
            print(f"Warning: failed to read {p}: {e}")

    # Also populate common alias keys for backwards compatibility
    if bands.get('red') is not None:
        bands['B04'] = bands['red']
    if bands.get('nir') is not None:
        bands['B08'] = bands['nir']

    return {'bands': bands, 'profile': profile}


def compute_ndvi_and_mask(scene_root: str, brightness_thresh: float = 3000.0) -> Dict[str, np.ndarray]:
    """Load a scene and compute NDVI and cloud mask.

    - Uses SCL if present for cloud masking.
    - Falls back to brightness thresholding using the red band.

    Returns dict: {'ndvi': ndarray, 'cloud_mask': ndarray, 'bands': bands}
    """
    data = load_scene(scene_root)
    bands = data['bands']

    # avoid using `or` with numpy arrays (truth-value is ambiguous)
    def _first_non_none(*vals):
        for v in vals:
            if v is not None:
                return v
        return None

    red = _first_non_none(bands.get('red'), bands.get('B04'))
    nir = _first_non_none(bands.get('nir'), bands.get('B08'))
    scl = _first_non_none(bands.get('scl'), bands.get('SCL'))

    if red is None or nir is None:
        raise ValueError('Red (red or B04) and NIR (nir or B08) bands are required to compute NDVI')

    nd = ndvi(red.astype(float), nir.astype(float))

    if scl is not None:
        mask = cloud_mask_from_scl(scl)
    else:
        mask = cloud_mask_fallback_brightness(bands, thresh=brightness_thresh)

    return {'ndvi': nd, 'cloud_mask': mask, 'bands': bands}

def find_scenes(root: Path, recursive: bool = False) -> List[Path]:
    if root.is_file():
        return [root.parent]
    if not root.exists():
        return []

    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if subdirs:
        if recursive:
            scenes = []
            for d in subdirs:
                scenes.extend([p for p in d.iterdir() if p.is_dir()])
            return scenes or subdirs
        return subdirs

    return [root]

def norm(x, pmin=2, pmax=98):
    lo, hi = np.nanpercentile(x, (pmin, pmax))
    if hi > lo:
        x = (x - lo) / (hi - lo)
    else:
        x = x - lo
    return np.clip(x, 0, 1)

def _save_normalized_png(arr: np.ndarray, path: Path, cmap: str = "gray"):
    arrf = arr.astype(float)
    arrn = norm(arrf)
    plt.imsave(path, arrn, cmap=cmap)

def process_scene(scene_path: Path, out_root: Path, brightness_thresh: float = 3000.0):
    from src.sentinel2 import compute_ndvi_and_mask

    print(f"Processing scene {scene_path}")
    res = compute_ndvi_and_mask(str(scene_path), brightness_thresh)
    nd = res["ndvi"]
    mask = res["cloud_mask"]
    bands = res["bands"]

    out_dir = out_root / scene_path.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save NDVI image + array
    plt.figure(figsize=(6, 6))
    plt.imshow(nd, cmap="RdYlGn")
    plt.colorbar()
    plt.title("NDVI")
    plt.axis("off")
    plt.imsave(out_dir / "ndvi.png", nd, cmap="RdYlGn")
    plt.close()
    np.save(out_dir / "ndvi.npy", nd)

    # Save cloud mask image + array
    plt.imsave(out_dir / "cloud_mask.png", (mask.astype("uint8") * 255), cmap="gray")
    np.save(out_dir / "cloud_mask.npy", mask)

    # Save all input bands available and arrays
    for band_name, arr in bands.items():
        if arr is None:
            continue
        # Save numpy
        np.save(out_dir / f"band_{band_name}.npy", arr)
        # Save PNG for verification
        # Use SCL discrete colormap when possible
        if band_name.lower() in ("scl", "scene_classification"):
            # save scl as integer-coded png
            plt.imsave(out_dir / f"{band_name}.png", arr.astype("uint8"), cmap="gray")
        else:
            _save_normalized_png(arr, out_dir / f"{band_name}.png", cmap="gray")

    # Also write an RGB composite (if red/green/blue present)
    # avoid `or` with numpy arrays - select first non-None alias
    def _first_non_none(*vals):
        for v in vals:
            if v is not None:
                return v
        return None

    red = _first_non_none(bands.get("red"), bands.get("r"), bands.get("B04"))
    green = _first_non_none(bands.get("green"), bands.get("g"), bands.get("B03"))
    blue = _first_non_none(bands.get("blue"), bands.get("b"), bands.get("B02"))

    if (red is not None) and (green is not None) and (blue is not None):
        r = red.astype(float)
        g = green.astype(float)
        b = blue.astype(float)

        rgb = np.stack([norm(r), norm(g), norm(b)], axis=-1)
        plt.imsave(out_dir / "rgb.png", rgb)

    print("Wrote outputs to", out_dir)
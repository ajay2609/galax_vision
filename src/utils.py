"""Utility helpers for small IO and file management used by the example pipeline.
"""
# src/utils.py
from pathlib import Path
import numpy as np
from typing import Any, Dict
import json
import glob
from typing import List, Dict, Tuple
import numpy as np
from scipy.ndimage import uniform_filter, correlate
import zipfile
import tempfile
from pathlib import Path
import rasterio
from skimage.feature import graycomatrix, graycoprops
from skimage.util.shape import view_as_windows
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def ensure_dir(path: str) -> Path:
    """Ensure a directory exists and return a Path to it.

    Parameters
    ----------
    path : str
        Path to the directory to ensure exists. Can be a string or Path-like.

    Returns
    -------
    pathlib.Path
        A Path instance pointing to the directory (created if necessary).
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_numpy(path: str, arr: Any):
	p = ensure_dir(Path(path).parent.as_posix())
	np.save(path, arr)
	return path


def load_numpy(path: str):
	return np.load(path)


def load_geojson(path: str) -> Dict:
	"""Load a GeoJSON file and return the parsed dictionary.

	If the file does not exist or is not valid JSON, this will raise an exception.
	"""
	with open(path, 'r', encoding='utf-8') as fh:
		return json.load(fh)

def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Compute NDVI from red and NIR bands (arrays should be floats).

    Returns a float32 array in [-1, 1] with proper handling of divide-by-zero.
    """
    red = red.astype(float)
    nir = nir.astype(float)
    denom = (nir + red)
    with np.errstate(divide='ignore', invalid='ignore'):
        nd = (nir - red) / denom
        nd[denom == 0] = 0.0
    return nd.astype(np.float32)


def cloud_mask_from_scl(scl: np.ndarray) -> np.ndarray:
    """Return a boolean mask where True == cloudy/bad pixels based on SCL.

    SCL (Sentinel-2 L2A) integers: 0..11 etc. Typical cloud classes include
    8,9,10 (medium/high probability, thin cirrus). We include  11 (snow) as 'bad' pixels as well.
    """
    cl = np.isin(scl, [ 8, 9, 10, 11])
    return cl


def cloud_mask_fallback_brightness(bands: Dict[str, np.ndarray], thresh: float = 3000.0) -> np.ndarray:
    """Simple fallback: mark pixels cloudy if the visible brightness exceeds thresh.

    Expects bands to contain at least 'red' (B04) and 'blue' (B02) ideally.
    """
    # use red as proxy if others missing
    red = bands.get('red')
    if red is None:
        raise ValueError("red (B04) required for brightness fallback")
    return (red.astype(float) > float(thresh))


def find_band_files(root: Path) -> Dict[str, Path]:
    """Search a directory (or single file) for common Sentinel-2 band/SCL TIFFs.

    Returns a mapping of canonical band keys -> Path. Keys: 'blue','green','red','nir','scl'
    Accepts files named like '*B04*.tif' or containing 'red','nir','scl' in the filename.
    """
    root = Path(root)
    candidates: Dict[str, Path] = {}
    patterns = ["**/*.tif", "**/*.tiff"]
    if root.is_file():
        files = [root]
    else:
        files = []
        for p in patterns:
            files.extend([Path(pf) for pf in glob.glob(str(root / p), recursive=True)])

    for f in files:
        name = f.name.lower()
        if 'b02' in name or 'blue' in name:
            candidates.setdefault('blue', f)
        if 'b03' in name or 'green' in name:
            candidates.setdefault('green', f)
        if 'b04' in name or 'red' in name:
            candidates.setdefault('red', f)
        if 'b08' in name or 'nir' in name:
            candidates.setdefault('nir', f)
        if 'scl' in name or 'scene_class' in name or 'scene_classification' in name:
            candidates.setdefault('scl', f)

    return candidates


def read_band(path: Path) -> tuple[np.ndarray, dict]:
    """Read the first band from a GeoTIFF and return (array, profile).
    """
    with rasterio.open(str(path)) as src:
        arr = src.read(1)
        profile = src.profile
    return arr, profile




def count_geojson_datasets(geojson: Dict) -> int:
	"""Return the number of datasets/features described by a GeoJSON dict.

	This helper handles common GeoJSON shapes:
	- FeatureCollection: returns len(features)
	- Feature: returns 1
	- Geometry or other dict: returns 1 if not empty, else 0

	Examples:
	>>> count_geojson_datasets({'type': 'FeatureCollection', 'features': [...]})
	>>> count_geojson_datasets({'type': 'Feature', 'geometry': {...}})
	"""
	if not isinstance(geojson, dict):
		raise TypeError('geojson must be a dict-like object')

	typev = geojson.get('type')
	if typev == 'FeatureCollection':
		features = geojson.get('features')
		if isinstance(features, list):
			return len(features)
		# malformed but present
		return 0
	elif typev == 'Feature':
		return 1
	else:
		# fallback: if dict has keys, assume a single dataset (e.g., a single geometry)
		return 1 if geojson else 0

def read_sentinel1_from_zip(
    zip_path: str,
    polarizations: Tuple[str, str] = ("VV", "VH"),
    crop_window: Tuple[Tuple[int,int], Tuple[int,int]] = ((6500, 8500), (6500, 8500))
) -> Dict[str, Tuple[np.ndarray, dict]]:
    """
    Read Sentinel-1 GRD measurement TIFFs from a ZIP.

    Returns:
        dict: { "VV": (array, profile), "VH": (array, profile) }
    """
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    out = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()

        for pol in polarizations:
            pol_lower = pol.lower()
            matches = [
                n for n in names
                if n.lower().endswith(".tiff") and "/measurement/" in n.lower() and pol_lower in n.lower()
            ]
            if not matches:
                raise FileNotFoundError(f"No {pol} measurement TIFF found in ZIP")
            logging.info(f"window= {crop_window}")
            member = matches[0]
            with tempfile.TemporaryDirectory() as td:
                path = zf.extract(member, td)
                with rasterio.open(path) as src:
                    arr = src.read(1, window=crop_window).astype(np.float32)
                    profile = src.profile.copy()
                out[pol] = (arr, profile)
                logging.info(f"{pol}: shape={arr.shape}")

    return out


def lee_filter_simple(img: np.ndarray, win: int = 7, looks: float = 1.0) -> np.ndarray:
    """
    Applies a Lee speckle filter to reduce noise in an image.

    The Lee filter is designed to reduce speckle noise while preserving edges 
    and fine details, making it suitable for radar and SAR image processing.

    Parameters:
    -----------
    img : np.ndarray
        Input image as a 2D NumPy array in floating-point format.
    win : int, optional
        Size of the square window for local statistics computation. Default is 7.
    looks : float, optional
        Number of looks, controlling the degree of smoothing. Default is 1.0.

    Returns:
    --------
    np.ndarray
        The filtered image as a 2D NumPy array.
    """
    img = img.astype(np.float32)
    mean = uniform_filter(img, win)
    mean2 = uniform_filter(img**2, win)
    var = mean2 - mean**2
    speckle_var = mean**2 / looks
    w = var / (var + speckle_var + 1e-8)
    filtered = mean + w * (img - mean)
    logging.info(f"Lee filter: min={filtered.min():.4f}, max={filtered.max():.4f}")
    return filtered


def refined_lee_filter(
    img: np.ndarray,
    win: int = 7,
    looks: float = 1.0,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Refined Lee speckle filter (directional, edge-preserving)
    """
    img = np.nan_to_num(img.astype(np.float32))
    span = img**2
    sig2 = 1.0 / looks
    sfak = 1.0 + sig2

    # directional kernels
    cbox = np.zeros((9, win, win), dtype=np.float32)
    h = np.zeros((win, win))
    h[: win//2+1, :] = 1
    v = np.zeros((win, win))
    for i in range(win):
        v[i, :i+1] = 1
    cbox[0] = np.rot90(h, 3)
    cbox[1] = np.rot90(v, 1)
    cbox[2] = np.rot90(h, 2)
    cbox[3] = v
    cbox[4] = np.rot90(h, 1)
    cbox[5] = np.rot90(v, 3)
    cbox[6] = h
    cbox[7] = np.rot90(v, 2)
    # isotropic
    for k in range(win//2 + 1):
        for l in range(win//2 - k, win//2 + k + 1):
            cbox[8, k:win-k, l] = 1
    cbox /= cbox.sum(axis=(1,2))[:, None, None]

    # directional statistics
    ampf1 = np.zeros((9,) + img.shape)
    ampf2 = np.zeros((9,) + img.shape)
    for k in range(9):
        ampf1[k] = correlate(span**2, cbox[k])
        ampf2[k] = correlate(span, cbox[k])**2

    # directionality
    samp = uniform_filter(span, win//2)
    grad = np.zeros((8,) + img.shape)
    xs = [+2,+2,0,-2,-2,-2,0,+2]
    ys = [0,+2,+2,+2,0,-2,-2,-2]
    for k in range(8):
        grad[k] = np.abs(np.roll(np.roll(samp, ys[k], axis=0), xs[k], axis=1) / samp - 1)

    # direction of maximum gradient
    magni = grad.max(axis=0)
    direc = grad.argmax(axis=0)
    direc[magni < threshold] = 8

    # directional filtering
    out = np.zeros_like(img)
    for k in range(9):
        vary = (ampf1[k] - ampf2[k]).clip(1e-10)
        varx = ((vary - ampf2[k]*sig2) / sfak).clip(0)
        kfac = varx / vary
        mean_dir = correlate(img, cbox[k])
        mask = direc == k
        out[mask] = mean_dir[mask] + kfac[mask]*(img[mask]-mean_dir[mask])

    logging.info(f"Refined Lee filter: min={out.min():.4f}, max={out.max():.4f}")
    return out


def fast_glcm_features(
    img: np.ndarray,
    patch_size: int = 7,
    levels: int = 8,
    distances: List[int] = [1,2],
    angles: List[float] = [0, np.pi/4, np.pi/2, 3*np.pi/4]
) -> Dict[str, np.ndarray]:
    """
    Compute GLCM features for a SAR image using sliding patches.
    Returns: dict of feature maps: contrast, homogeneity, energy, correlation
    """
    # Quantize image
    img_min, img_max = np.nanmin(img), np.nanmax(img)
    if img_max - img_min < 1e-6:
        img_q = np.zeros_like(img, dtype=np.uint8)
    else:
        img_q = ((img - img_min)/(img_max - img_min)*(levels-1)).astype(np.uint8)

    #pad the image to extract patches at borders
    pad = patch_size // 2
    img_padded = np.pad(img_q, pad, mode='reflect')
    patches = view_as_windows(img_padded, (patch_size, patch_size))
    H, W, _, _ = patches.shape

    # Initialize feature maps
    contrast_map = np.zeros((H,W), dtype=np.float32)
    homogeneity_map = np.zeros((H,W), dtype=np.float32)
    energy_map = np.zeros((H,W), dtype=np.float32)
    correlation_map = np.zeros((H,W), dtype=np.float32)

    # Compute GLCM features for each patch
    patches_2d = patches.reshape(-1, patch_size, patch_size)
    for idx, patch in enumerate(patches_2d):
        glcm = graycomatrix(patch, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
        contrast_map.flat[idx] = np.mean(graycoprops(glcm, 'contrast'))
        homogeneity_map.flat[idx] = np.mean(graycoprops(glcm, 'homogeneity'))
        energy_map.flat[idx] = np.mean(graycoprops(glcm, 'energy'))
        correlation_map.flat[idx] = np.mean(graycoprops(glcm, 'correlation'))

    logging.info(f'contrast min={contrast_map.min():.4f}, max={contrast_map.max():.4f}')
    logging.info(f'homogeneity min={homogeneity_map.min():.4f}, max={homogeneity_map.max():.4f}')
    logging.info(f'energy min={energy_map.min():.4f}, max={energy_map.max():.4f}')
    logging.info(f'correlation min={correlation_map.min():.4f}, max={correlation_map.max():.4f}')
    logging.info(f"GLCM features computed")
    return {
        'contrast': contrast_map,
        'homogeneity': homogeneity_map,
        'energy': energy_map,
        'correlation': correlation_map
    }


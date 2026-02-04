"""GeoImage: small object wrapper for a single-band geospatial raster.

Provides convenience methods to save/load GeoTIFFs and perform common
processing (refined Lee speckle filter, NDVI composition, GLCM features).
"""
from pathlib import Path
from typing import Dict, List
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter, correlate
from skimage.feature import graycomatrix, graycoprops
from skimage.util.shape import view_as_windows
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


class GeoImage:
    def __init__(self, array: np.ndarray, profile: Dict):
        if not isinstance(array, np.ndarray):
            raise TypeError("array must be a numpy.ndarray")
        if not isinstance(profile, dict):
            raise TypeError("profile must be a dict-like rasterio profile")
        self.array = array.astype(np.float32)
        self.profile = profile.copy()
        # ensure profile matches single-band float32
        self.profile.update({
            'count': 1,
            'dtype': 'float32'
        })

    def __repr__(self) -> str:
        return f"GeoImage(shape={self.array.shape}, dtype={self.array.dtype})"

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        prof = self.profile.copy()
        # ensure correct height/width
        prof.update({'height': int(self.array.shape[0]), 'width': int(self.array.shape[1])})
        with rasterio.open(path, 'w', **prof) as dst:
            dst.write(self.array.astype(np.float32), 1)
        logging.info(f"Saved GeoTIFF: {path}")

    @classmethod
    def open(cls, path: Path) -> 'GeoImage':
        with rasterio.open(str(path)) as src:
            arr = src.read(1)
            prof = src.profile.copy()
        return cls(arr, prof)

    # -----------------------------
    # NDVI
    @classmethod
    def calculate_ndvi(cls, red: 'GeoImage', nir: 'GeoImage') -> 'GeoImage':
        if red.array.shape != nir.array.shape:
            raise ValueError('Red and NIR must have same shape')
        r = red.array.astype(float)
        n = nir.array.astype(float)
        denom = (n + r)
        with np.errstate(divide='ignore', invalid='ignore'):
            nd = (n - r) / denom
        nd = np.nan_to_num(nd).astype(np.float32)
        return cls(nd, red.profile)

    # -----------------------------
    # Refined Lee speckle filter (ported from utils.refined_lee_filter)
    def apply_refined_lee_filter(self, win: int = 7, looks: float = 1.0, threshold: float = 0.5) -> 'GeoImage':
        img = np.nan_to_num(self.array.astype(np.float32))
        span = img**2
        sig2 = 1.0 / looks
        sfak = 1.0 + sig2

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
        for k in range(win//2 + 1):
            for l in range(win//2 - k, win//2 + k + 1):
                cbox[8, k:win-k, l] = 1
        cbox /= cbox.sum(axis=(1,2))[:, None, None]

        ampf1 = np.zeros((9,) + img.shape)
        ampf2 = np.zeros((9,) + img.shape)
        for k in range(9):
            ampf1[k] = correlate(span**2, cbox[k])
            ampf2[k] = correlate(span, cbox[k])**2

        samp = uniform_filter(span, win//2)
        grad = np.zeros((8,) + img.shape)
        xs = [+2,+2,0,-2,-2,-2,0,+2]
        ys = [0,+2,+2,+2,0,-2,-2,-2]
        for k in range(8):
            grad[k] = np.abs(np.roll(np.roll(samp, ys[k], axis=0), xs[k], axis=1) / samp - 1)

        magni = grad.max(axis=0)
        direc = grad.argmax(axis=0)
        direc[magni < threshold] = 8

        out = np.zeros_like(img)
        for k in range(9):
            vary = (ampf1[k] - ampf2[k]).clip(1e-10)
            varx = ((vary - ampf2[k]*sig2) / sfak).clip(0)
            kfac = varx / vary
            mean_dir = correlate(img, cbox[k])
            mask = direc == k
            out[mask] = mean_dir[mask] + kfac[mask]*(img[mask]-mean_dir[mask])

        logging.info(f"Refined Lee filter applied: min={out.min():.4f}, max={out.max():.4f}")
        return GeoImage(out.astype(np.float32), self.profile)

    # -----------------------------
    # GLCM features (simple sliding window implementation)
    def calculate_glcm(self, patch_size: int = 7, levels: int = 8, distances: List[int] = [1,2], angles: List[float] = [0, np.pi/4, np.pi/2, 3*np.pi/4]) -> Dict[str, 'GeoImage']:
        img = self.array
        img_min, img_max = np.nanmin(img), np.nanmax(img)
        if img_max - img_min < 1e-9:
            img_q = np.zeros_like(img, dtype=np.uint8)
        else:
            img_q = ((img - img_min)/(img_max - img_min)*(levels-1)).astype(np.uint8)

        pad = patch_size // 2
        img_padded = np.pad(img_q, pad, mode='reflect')
        patches = view_as_windows(img_padded, (patch_size, patch_size))
        H, W, _, _ = patches.shape

        contrast_map = np.zeros((H,W), dtype=np.float32)
        homogeneity_map = np.zeros((H,W), dtype=np.float32)
        energy_map = np.zeros((H,W), dtype=np.float32)
        correlation_map = np.zeros((H,W), dtype=np.float32)

        patches_2d = patches.reshape(-1, patch_size, patch_size)
        for idx, patch in enumerate(patches_2d):
            glcm = graycomatrix(patch, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
            contrast_map.flat[idx] = np.mean(graycoprops(glcm, 'contrast'))
            homogeneity_map.flat[idx] = np.mean(graycoprops(glcm, 'homogeneity'))
            energy_map.flat[idx] = np.mean(graycoprops(glcm, 'energy'))
            correlation_map.flat[idx] = np.mean(graycoprops(glcm, 'correlation'))

        logging.info("GLCM features computed")
        return {
            'contrast': GeoImage(contrast_map, self.profile),
            'homogeneity': GeoImage(homogeneity_map, self.profile),
            'energy': GeoImage(energy_map, self.profile),
            'correlation': GeoImage(correlation_map, self.profile)
        }

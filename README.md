# Galax Vision

An end-to-end pipeline for downloading and processing Sentinel-1 SAR and Sentinel-2 optical satellite imagery for producing high-quality, analysis-ready datasets for downstream machine-learning,
mapping, and geospatial analytics workflows.

## Overview

Galax Vision automates the download and processing of satellite data for a configurable area of interest (AOI) and time range. The pipeline:

1. **Downloads** Sentinel-1 GRD data from Alaska Satellite Facility (ASF) and Sentinel-2 L2A data from AWS Earth Search STAC API
2. **Processes** Sentinel-1 SAR imagery with Lee filtering and GLCM texture analysis
3. **Processes** Sentinel-2 optical imagery with NDVI calculation and cloud masking

## Features

### Sentinel-1 Processing
- Reads VV and VH polarization bands from `.zip` archives
- Applies Lee speckle filtering
- Converts linear scale to decibel (dB)
- Computes GLCM texture features (contrast, homogeneity, energy, correlation)
- Allows windowed processing of the standard SAR Sentinel-1 images 
- Exports png and geotiff images for input SAR image, despeckled images, features maps from GLCM 

### Sentinel-2 Processing
- Computes NDVI (Normalised Difference Vegetation Index)
- Cloud masking using SCL (Scene Classification Layer) when available
- Brightness-based cloud mask if SCL does not exist
- Exports RGB composites and ndvi exports as geotiff images, numpy arrays and png 

## Installation

```bash
# Clone the repository
git clone https://github.com/ajay2609/galax_vision
cd galax_vision

# Install dependencies
pip install -r requirements.txt
```

### NASA Earthdata Authentication

This pipeline requires NASA Earthdata credentials to download Sentinel-1 data from ASF. Create a `.netrc` file in your home directory:

```bash
touch ~/.netrc
```

Add the following content to `~/.netrc`:

```
machine urs.earthdata.nasa.gov
login <your_username>
password <your_password>
```

Replace `<your_username>` and `<your_password>` with your [NASA Earthdata](https://urs.earthdata.nasa.gov/) credentials. If you don't have an account, you can register for free.

### Dependencies

- `numpy`, `scipy`
- `rasterio` 
- `scikit-image`
- `matplotlib`  
- `pystac-client`, `pystac`, `odc-stac` 
- `asf-search` 
- `boto3`, `s3fs` 
- `pyyaml` 
- `requests` 

## Configuration

Edit `config.yaml` to define your area of interest and time range:

```yaml
area:
  center_lat: 19.345094    # Center latitude of AOI
  center_lon: 74.602578    # Center longitude of AOI
  delta: 0.02              # Bounding box size in degrees 

time:
  start: '2024-01-15'      # Start date (YYYY-MM-DD)
  end: '2024-02-01'        # End date (YYYY-MM-DD)

output:
  root: './data/'          # Root directory for downloaded data
```

## Usage

### Basic Usage

```bash
python run_pipeline.py
```

This will:
1. Load configuration from `config.yaml`
2. Download Sentinel-1 and Sentinel-2 data for the specified AOI and time range
3. Process all downloaded scenes
4. Save outputs to `./outputs/`

### Command Line Options

```bash
python run_pipeline.py [OPTIONS]
```

#### Configuration Overrides
| Option | Description |
|--------|-------------|
| `--config, -c` | Path to YAML configuration file (default: `./config.yaml`) |
| `--output, -o` | Override output downloaded data directory |
| `--start-date` | Override start date (YYYYMMDD) |
| `--end` | Override end date (YYYYMMDD) |
| `--center-lat` | Override AOI center latitude |
| `--center-lon` | Override AOI center longitude |
| `--delta` | Override AOI size in degrees |

#### Sentinel-1 Options
| Option | Description |
|--------|-------------|
| `--win-size, -w` | Window size in pixels (default: 2000) |
| `--start, -s` | Starting pixel indices `ROW COL` (default: 6500 6500) |

#### Sentinel-2 Options
| Option | Description |
|--------|-------------|
| `--brightness-thresh` | Brightness threshold for cloud detection (default: 3000.0) |
| `--recursive` | Search one directory level deeper for scenes |

### Examples

```bash
# Use custom config file
python run_pipeline.py --config /path/to/my_config.yaml

# Override AOI and date range
python run_pipeline.py --center-lat 20.5 --center-lon 75.0 --delta 0.05 \
                       --start-date 2024-03-01 --end 2024-03-15

# Process with smaller window for Sentinel-1
python run_pipeline.py --win-size 1000 --start 6500 6500

# Custom output directory
python run_pipeline.py --output /data/satellite_outputs
```

## Output Structure

```
outputs/
├── sentinel1/
│   └── <scene_id>/
│       ├── VV/
│       │   ├── <scene_id>_linear_db.png
│       │   ├── <scene_id>_filtered_db.png
│       │   └── <scene_id>_glcm_*.png
│       ├── VH/
│       │   └── ...
│       └── VV_VH_combined/
│           └── ...
└── sentinel2/
    └── <scene_id>/
        ├── ndvi.png
        ├── ndvi.npy
        ├── cloud_mask.png
        ├── cloud_mask.npy
        ├── band_*.npy
        └── *.png
```

Note: all pipeline outputs listed above (PNGs, .npy arrays) are also written as GeoTIFF (`.tif`) files where applicable so they can be used directly in geospatial workflows and GIS tools.

## Project Structure

```
galax_vision/
├── config.yaml          # Default configuration
├── requirements.txt     # Python dependencies
├── run_pipeline.py      # Main entry point
├── README.md
└── src/
    ├── ingestion.py     # Data download from ASF and STAC
    ├── sentinel1.py     # Sentinel-1 SAR processing
    ├── sentinel2.py     # Sentinel-2 optical processing
    └── utils.py         # Shared utilities (NDVI, cloud masks, GLCM, I/O)
```

## Data Sources

- **Sentinel-1**: Downloaded via [ASF (Alaska Satellite Facility)](https://asf.alaska.edu/)
- **Sentinel-2**: Downloaded via [AWS Earth Search STAC API](https://earth-search.aws.element84.com/v1)
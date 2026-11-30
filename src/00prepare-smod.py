"""
This script processes the GHS-SMOD raster dataset to create a simplified rural and urban classification for each country in Africa.
"""

from pathlib import Path

import numpy as np
import rasterio
import rioxarray as rxr
import xarray as xr
from rasterio.enums import Resampling
from rioxarray.merge import merge_arrays

from config import EXTERNAL_DIR, RAW_DIR
from modules.utils import countries, read_boundary

# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_RASTER = Path(EXTERNAL_DIR / "GHS_SMOD_POP2015_GLOBE_R2019A_54009_1K_V2_0.tif")
OUTPUT_DIR = Path(RAW_DIR / "SMOD")

CHUNKS = {"x": 2048, "y": 2048}

# --------------------------------------------------
# Read raster and country boundaries
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Open raster lazily using Dask
raster = rxr.open_rasterio(INPUT_RASTER, chunks=CHUNKS, masked=True, cache=False)

# reclassify raster values: water to nodata, and retain rural and urban classes
rural = xr.where((raster <= 10) | (raster > 13), np.nan, 1)
urban = xr.where(raster > 20, 2, np.nan)
smod = xr.where(rural.notnull(), rural, urban)

smod = smod.rio.write_crs(raster.rio.crs).rio.write_nodata(np.nan)

# Read country boundaries
boundaries = read_boundary()

# Ensure boundaries use the raster CRS
boundaries = boundaries.to_crs(smod.rio.crs)


# --------------------------------------------------
# Clip and export each country
# --------------------------------------------------

for _, country in countries.iterrows():
    countryname = str(country["name"])
    print(f"Processing: {countryname}")

    boundary = boundaries[boundaries["country_name"] == countryname]

    try:
        # Clip raster to country boundary
        clipped = smod.rio.clip(
            boundary.geometry, boundary.crs, drop=True, all_touched=False
        )

        clipped = clipped.rio.reproject("EPSG:4326", resampling=Resampling.nearest)

        # Output filename
        safe_name = country["alpha-3"]  # Use alpha-3 code for filename

        output_file = OUTPUT_DIR / f"{safe_name}_smod.tif"

        # Export compressed GeoTIFF
        clipped.rio.to_raster(
            output_file,
            driver="GTiff",
            compress="LZW",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
            dtype=rasterio.float32,
            compute=True,
        )

        print(f"Saved: {output_file}")

    except Exception as e:
        print(f"Failed: {countryname}: {e}")

raster.close()

# merge all country rasters into a single raster
merged = merge_arrays(
    [
        rxr.open_rasterio(OUTPUT_DIR / f"{country['alpha-3']}_smod.tif", masked=True)
        for _, country in countries.iterrows()
    ]
)
merged.rio.to_raster(
    OUTPUT_DIR / "SMOD_Africa.tif",
    driver="GTiff",
    compress="LZW",
    tiled=True,
    blockxsize=512,
    blockysize=512,
    BIGTIFF="IF_SAFER",
    dtype=rasterio.float32,
    compute=True,
)

print("Processing complete!")

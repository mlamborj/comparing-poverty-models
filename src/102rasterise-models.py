"""
This script generates raster maps for each model from the published model predictions, and the original indices from the compiled DHS surveys.
The raster maps are saved as geotiffs in the `INTERIM_DIR/rasterized` directory.
"""

import os
import warnings

import pandas as pd

from config import INTERIM_DIR, MODEL_NAMES, RAW_DIR

# custom imports
from modules import sampling, utils

# Ignore all user warnings
warnings.simplefilter(action="ignore", category=UserWarning)

countries = utils.countries["name"].to_list()

# functions for generating raster maps for each model
model_list = {
    "Chi": sampling.chi_model,
    "Lee": sampling.lee_model,
    "Yeh": sampling.yeh_model,
    "DHS_contemporary": sampling.dhs_model,
    "DHS_latest": sampling.dhs_model,
}

# Create output directories if they don't exist
for name in model_list:
    if name.startswith("DHS"):
        (INTERIM_DIR / "rasterized" / "DHS").mkdir(parents=True, exist_ok=True)
    else:
        (INTERIM_DIR / "rasterized" / name).mkdir(parents=True, exist_ok=True)

#########################################################################################
#### Generate raster maps for each model from model predictions and save as geotiffs
#########################################################################################
for name, model in model_list.items():
    print("*" * 50)
    print(f"Generating maps for {name}")
    print("*" * 50)

    if name == "DHS_contemporary":
        # DHS benchmark differs based on the model and country being processed
        for model_name in MODEL_NAMES + ["Ensemble"]:
            print(f"{model_name}")

            model(model_name).rio.to_raster(
                os.path.join(INTERIM_DIR, "rasterized", "DHS", f"DHS_{model_name}.tif"),
                compress="lzw",
            )
    elif name == "DHS_latest":
        # Only 16 countries have DHS data that does not overlap with the training data of the models
        # But here we generate a single map for all countries.
        print(f"{name}")

        model().rio.to_raster(
            os.path.join(INTERIM_DIR, "rasterized", "DHS", f"{name}.tif"),
            compress="lzw",
        )
    else:
        # Generate maps for each model and country combination
        for country in countries:
            print(f"{country}")

            model(country).rio.to_raster(
                os.path.join(INTERIM_DIR, "rasterized", name, f"{name}_{country}.tif"),
                compress="lzw",
            )

#########################################################################################
#### Generate raster maps for the original indices from the common DHS surveys
#########################################################################################

index_dir = os.path.join(RAW_DIR, "DHS", "common")

hwi = pd.read_csv(os.path.join(index_dir, "DHS_HWI.csv")).drop(
    columns=["country", "DHSYEAR"]
)
rwi = pd.read_csv(os.path.join(index_dir, "DHS_RWI.csv")).drop(
    columns=["country", "DHSYEAR"]
)
iwi = pd.read_csv(os.path.join(index_dir, "DHS_IWI.csv"))

# merge dataframe on common DHS clusters
id_cols = ["cluster_id", "DHSCC", "LATNUM", "LONGNUM"]
dhs = pd.merge(iwi, rwi, on=id_cols, validate="1:1", suffixes=("_iwi", "_rwi"))
dhs = pd.merge(dhs, hwi, on=id_cols, validate="1:1", suffixes=("", "_hwi"))

# rasterize each index and save as geotiff
for index in ["iwi", "rwi", "hwi"]:
    print(f"Generating map for {index}")
    df = dhs[[*id_cols, index, "urban_rural", "country"]].copy()
    sampling.dhs_indices(df).rio.to_raster(
        os.path.join(INTERIM_DIR, "rasterized", "DHS", f"DHS_{index}.tif"),
        compress="lzw",
    )

print("\nRaster maps completed.")

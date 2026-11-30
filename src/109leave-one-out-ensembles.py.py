"""
This script generates leave-one-out ensemble models for each country by calculating the majority vote of the remaining two models.
It then evaluates the performance of these ensembles against the latest DHS benchmarks and saves the results to a CSV file.
"""

import os

import pandas as pd
import rioxarray as rxr
import xarray as xr

from config import INTERIM_DIR, MODEL_NAMES, PROCESSED_DIR
from modules import model_agreement as ma

# custom imports
from modules import sampling, utils

countries = utils.countries["name"].to_list()

# create output directories if they don't exist
os.makedirs(os.path.join(INTERIM_DIR, "raster_stacks/leave-one-out"), exist_ok=True)

############################################################################################
#### Determine pixels in the partial overlap of the 3 models and calculate quantiles
############################################################################################
# define model combinations for leave-one-out ensembles
combinations = {
    "CL": "Chi_Lee",
    "CY": "Chi_Yeh",
    "LY": "Lee_Yeh",
}

for country in countries:
    print(f"Processing {country}")
    print("*" * 50)
    # align rasters to each other and resample to the same resolution
    rasters = sampling.spatial_alignment(country)
    # generate mask showing which pixels to include in the analysis (i.e., at least 2 models overlapping)
    mask = sampling.coincident_pixels(rasters)
    # calculate quantiles for each model
    quantiles = dict()
    for model_name in MODEL_NAMES:
        print(f"Generating wealth quantiles for {model_name}")

        da = rasters.sel(model=model_name).squeeze().drop_vars("model")
        # calculate quantiles, ignoring McCallum's model
        quantiles[model_name] = (
            da if model_name == "McCallum" else sampling.generate_quantiles(da, q=5)
        )
    # stack rasters along the 'model' dimension
    quantiles = (
        xr.concat(quantiles.values(), dim="model")
        .assign_coords(model=MODEL_NAMES)
        .where(mask.notnull())  # mask each model's data with the country mask
    )

    ############################################################################################
    #### Determine wealth class in overlapping pixels by majority vote and generate maps
    ############################################################################################
    for k, v in combinations.items():
        print(f"Calculating majority vote ensemble for {v}")
        models_in_combo = v.split("_")
        # determine majority class label (i.e., pixel value with majority vote of models)
        ma.calculate_mode(
            quantiles.sel(model=models_in_combo), return_freq=False
        ).rio.to_raster(
            os.path.join(
                INTERIM_DIR,
                "raster_stacks/leave-one-out",
                f"{country}_{k}_ensemble.tif",
            )
        )
print("All countries completed.")

############################################################################################
#### Calculate model performance metrics against DHS data
############################################################################################
out_path = os.path.join(PROCESSED_DIR, "pixel-wise/quintiles/unpooled")
class_stats = pd.DataFrame()

# load latest DHS raster
dhs = rxr.open_rasterio(
    os.path.join(INTERIM_DIR, "rasterized", "DHS", "DHS_latest.tif"), masked=True
).squeeze()

for k, v in combinations.items():
    print("*" * 50)
    print(f"Processing stats for {v} ensemble")
    print("*" * 50)

    for country in countries:
        print(f"{country}:")

        rasters = []
        aligned = sampling.align_dhs(dhs, model_name=f"{k}_ensemble", country=country)
        # generate mask showing which pixels to include in the analysis (i.e., only where the 2 models overlap)
        mask = sampling.coincident_pixels(aligned, full_overlap=True)

        # calculate DHS quantiles, ignoring Ensemble model
        for name in aligned.model.values:
            ras = aligned.sel(model=name).drop_vars("model")
            if name in ["smod", f"{k}_ensemble"]:
                rasters.append(ras)
            else:
                rasters.append(sampling.generate_quantiles(ras, q=5))
        da = (
            xr.concat(rasters, dim="model")
            .assign_coords(model=[name for name in aligned.model.values])
            .where(mask.notnull())  # mask each model's data with the country mask
        )

        # quantiles dataframe for DHS and model
        df = (
            da.to_dataset(dim="model").to_dataframe().dropna().reset_index(drop=True)
        )[["DHS", f"{k}_ensemble", "smod"]]

        # calculate model performance metrics
        perf_df = ma.model_performance(df).reset_index(drop=True)
        perf_df.loc[:, ["Country", "Model"]] = (
            country,
            f"{k}",
        )
        class_stats = pd.concat([class_stats, perf_df])

stats = pd.melt(class_stats, id_vars=["Country", "Model", "Cluster"], var_name="metric")
stats = (
    pd.pivot_table(
        stats, index=["Country", "Cluster", "metric"], columns="Model", values="value"
    )
    .reset_index()
    .rename_axis(None, axis=1)
)

# combine full ensemble metrics
base_models = pd.read_csv(
    os.path.join(PROCESSED_DIR, out_path, "DHS_metrics_latest.csv")
)[["Country", "Cluster", "metric", "Ensemble"]]
stats = pd.merge(
    base_models[base_models["metric"] != "correlation"],
    stats,
    on=["Country", "Cluster", "metric"],
    how="left",
    validate="1:1",
)
stats.to_csv(
    os.path.join(out_path, "Ensemble_metrics.csv"),
    index=False,
)

print("All countries completed.")

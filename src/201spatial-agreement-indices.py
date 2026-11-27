"""
This script calculates the spatial agreement of wealth indices across multiple models for each country. 
It generates majority-vote ensemble maps and spatial agreement maps, and computes summary statistics for 
both the ensemble and agreement maps by country and urban/rural classification
"""
import os
from glob import glob

import pandas as pd
import rioxarray as rxr
from rasterio.enums import Resampling
import xarray as xr
from rioxarray.merge import merge_arrays

from config import INTERIM_DIR, PROCESSED_DIR, RAW_DIR
from modules import model_agreement as ma

# custom imports
from modules import sampling, utils

countries = utils.countries
INDICES = ["iwi", "rwi", "hwi"]

############################################################################################
#### Calculate quantiles for each model on a country-by-country basis, then compare
#### overlapping pixels across models for each country, generating spatial agreement maps
############################################################################################

index_rasters = [
    rxr.open_rasterio(
        os.path.join(INTERIM_DIR, "rasterized", "DHS", f"DHS_{idx}.tif"), masked=True
    ).squeeze()
    for idx in INDICES
]

for _, country in countries.iterrows():
    print(f"Processing {country['name']}")
    print("*" * 50)

    # read the smod raster for the country
    smod = rxr.open_rasterio(
        os.path.join(RAW_DIR, f"SMOD/{country['alpha-3']}_smod.tif"), masked=True
    ).squeeze()
    # get country bounding box
    bounds = smod.rio.bounds()
    # align the SMOD raster to the indices raster
    smod = smod.rio.reproject_match(index_rasters[0], resampling=Resampling.nearest).squeeze()
    # add the rasters to the data array along the 'model' dimension
    rasters = xr.concat([*index_rasters, smod], dim="model").assign_coords(model=[*INDICES, "smod"])
    # clip the rasters to the country's bounding box
    rasters = rasters.rio.clip_box(*bounds)
    # generate mask showing which pixels to include in the analysis (i.e., models overlapping)
    mask = sampling.coincident_pixels(rasters, full_overlap=True)

    # calculate quantiles for each model
    quantiles = dict()
    for index_name in INDICES:
        print(f"Generating wealth quantiles for {index_name}")

        da = (rasters.sel(model=index_name)
              .where(mask.notnull()) # retain only this country's overlapping pixels
              .drop_vars("model")
              .squeeze())

        # calculate quantiles, ignoring SMOD model
        quantiles[index_name] = (
            da
            if index_name == "smod"
            else sampling.generate_quantiles(da, q=5)
        )
    # stack rasters along the 'model' dimension
    quantiles = (
        xr.concat(quantiles.values(), dim="model")
        .assign_coords(model=INDICES)
        .where(mask.notnull())
    )

    ############################################################################################
    #### Determine wealth class in overlapping pixels by majority vote and generate maps
    ############################################################################################
    print("Calculating majority vote ensemble")
    # determine majority class label (i.e., pixel value with majority vote of models)
    ma.calculate_mode(quantiles, return_freq=False).rio.to_raster(
        os.path.join(
            INTERIM_DIR, "index_maps", f"{country['name']}_ensemble.tif"
        )
    )
    ############################################################################################
    #### Determine spatial agreement of quantiles in overlapping pixels and generate maps
    ############################################################################################
    print("Calculating spatial agreement\n")
    # determine spatial agreement (i.e., no. of models in agreement per pixel)
    ma.calculate_mode(quantiles, return_freq=True).rio.to_raster(
        os.path.join(
            INTERIM_DIR, "index_maps", f"{country['name']}_agrmnt.tif"
        )
    )
print("All countries completed.")

####################################################################################
#### Calculate summary statistics for majority-vote ensemble by country
####################################################################################
strata = {1: "rural", 2: "urban", None: "all"}
# merge all the country ensemble maps into a single raster
out_path = os.path.join(PROCESSED_DIR, "pixel-wise/quintiles/unpooled/indices")
raster_dir = glob(
    os.path.join(INTERIM_DIR, "index_maps", "*_ensemble.tif")
)
rasters = merge_arrays(
    [(rxr.open_rasterio(raster, masked=True).squeeze()) for raster in raster_dir]
)
rasters.rio.to_raster(os.path.join(out_path, "index_ensemble_map.tif"))
print("Majority-vote ensemble map completed.")

print("Calculating summary statistics for the majority-vote ensemble")
stats = pd.DataFrame()
raster_dir.append(os.path.join(out_path, "index_ensemble_map.tif"))
for raster in raster_dir:
    country = os.path.basename(raster).split("_")[0]
    if country not in countries['name'].values:
        print("Summarising overall statistics")
    else:
        print(f"Summarising statistics for {country}")

    raster = (
        rxr.open_rasterio(raster, masked=True).squeeze().to_dataset(name="ensemble")
    )
    # get urbanisation raster
    raster = utils.urbanisation_class(raster, country=country)
    # calculate pixel stats for each class by urbanisation
    for cluster in strata.keys():
        # mask raster by urban/rural/all
        if cluster is not None:
            ras = raster["ensemble"].where(raster["smod"] == cluster).squeeze()
        else:
            ras = raster["ensemble"].squeeze()

        freq_table = ma.frequency_table(
            ras,
            classes={
                1: "Poorest",
                2: "Poorer",
                3: "Average",
                4: "Richer",
                5: "Richest",
            },
        )
        freq_table.loc[:, "Country"] = (
            country if country in countries['name'].values else "Overall"
        )
        freq_table = (
            freq_table.pivot(index="Country", columns="value", values="proportion")
            .reset_index()
            .rename_axis(None, axis=1)
        )
        freq_table.loc[:, "Cluster"] = strata[cluster]
        stats = pd.concat([stats, freq_table])
stats = (
    stats[["Country", "Cluster", "Poorest", "Poorer", "Average", "Richer", "Richest"]]
    .fillna(0)
    .sort_values(by=["Country", "Cluster"])
    .reset_index(drop=True)
)
stats.to_csv(os.path.join(out_path, "ensemble_pixel_stats.csv"), index=False)
####################################################################################
#### Calculate summary statistics for spatial agreement by country
####################################################################################
# merge all the country agreement maps into a single raster
raster_dir = glob(
    os.path.join(INTERIM_DIR, "index_maps", "*_agrmnt.tif")
)
rasters = merge_arrays(
    [rxr.open_rasterio(raster, masked=True).squeeze() for raster in raster_dir]
)
rasters.rio.to_raster(os.path.join(out_path, "index_agreement_map_m.tif"))
print("Spatial agreement map completed.")

print("Calculating summary statistics for spatial agreement")
stats = pd.DataFrame()
raster_dir.append(os.path.join(out_path, "index_agreement_map_m.tif"))
for raster in raster_dir:
    country = os.path.basename(raster).split("_")[0]
    if country not in countries['name'].values:
        print("Summarising overall statistics")
    else:
        print(f"Summarising statistics for {country}")

    raster = (
        rxr.open_rasterio(raster, masked=True).squeeze().to_dataset(name="ensemble")
    )
    # get urbanisation raster
    raster = utils.urbanisation_class(raster, country=country)
    # calculate pixel stats for each class by urbanisation
    for cluster in strata.keys():
        # mask raster by urban/rural/all
        if cluster is not None:
            ras = raster["ensemble"].where(raster["smod"] == cluster).squeeze()
        else:
            ras = raster["ensemble"].squeeze()

        freq_table = ma.frequency_table(
            ras,
            classes={
                0: "No agreement",
                1: "Split agreement",
                2: "2 models agree",
                3: "3 models agree",
                4: "4 models agree",
            },
        )
        freq_table.loc[:, "Country"] = (
            country if country in countries['name'].values else "Overall"
        )
        freq_table = (
            freq_table.pivot(index="Country", columns="value", values="proportion")
            .reset_index()
            .rename_axis(None, axis=1)
        )
        freq_table.loc[:, "Cluster"] = strata[cluster]
        stats = pd.concat([stats, freq_table])
stats = (
    stats[
        [
            "Country",
            "Cluster",
            "No agreement",
            # "Split agreement",  # this category is not needed if only 3 models are being compared
            "2 models agree",
            "3 models agree",
            # "4 models agree",  # this category is not needed if only 3 models are being compared
        ]
    ]
    .fillna(0)
    .sort_values(by="Country")
    .reset_index(drop=True)
)
stats.to_csv(
    os.path.join(out_path, "agreement_pixel_stats.csv"),
    index=False,
)

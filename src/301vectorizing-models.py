"""
This script generates vector layers for each country with aggregated (admin 2) wealth indices for each model.
"""

import os

import rioxarray as rxr

from config import INTERIM_DIR, MODEL_NAMES

# custom imports
from modules import sampling, utils

countries = utils.countries["name"].to_list()

# Create output directories if they don't exist
os.makedirs(os.path.join(INTERIM_DIR, "vectorized"), exist_ok=True)

##########################################################################################
#### Generate vector layers for each country with aggregated wealth indices for each model
##########################################################################################

for country in countries:
    print(f"Aggregating indices for {country}")
    print("*" * 50)

    # read admin polygons
    gdf = utils.read_boundary(country, admin_level=2)[
        ["GID_2", "country_name", "NAME_2", "geometry"]
    ]

    for model in MODEL_NAMES:
        print(f"Vectorizing {model} model")
        # get the rasterized model
        raster = rxr.open_rasterio(
            os.path.join(INTERIM_DIR, "rasterized", model, f"{model}_{country}.tif"),
            masked=True,
        ).squeeze()
        # apply weighted aggregation and export layer
        gdf = sampling.weighted_aggregation(raster, gdf, model, country)
        gdf.to_file(
            os.path.join(INTERIM_DIR, "vectorized", "admin_predictions.gpkg"),
            layer=f"{country}_models",
        )
    print("*" * 50)
print("Admin-2 maps completed.")

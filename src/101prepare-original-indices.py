"""
This script compiles the original wealth indices from the DHS data for each country and saves them as CSV files.
The script computes the relative wealth index (RWI), international wealth index (IWI), and harmonized wealth index (HWI)
for each country based on eligible DHS data as defined in the config file.
The compiled indices are saved in the `RAW_DIR/DHS/common` directory as CSV files.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import EXTERNAL_DIR, RAW_DIR

# custom imports
from modules import utils

countries = utils.countries

dhs_data = Path(EXTERNAL_DIR) / "DHS"
out_dir = Path(RAW_DIR) / "DHS"

# create output directories if they don't exist
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "common").mkdir(parents=True, exist_ok=True)

#########################################################################################
#### Compile relative wealth index in each country and save as CSV
#########################################################################################

print("*" * 50)
print("Compiling DHS relative wealth index")
print("*" * 50)

rwi_surveys = []

# rwi is the unmodified DHS index in the original scale, which is used to train Chi's model
for _, country in countries.iterrows():
    # find the DHS data file for the country
    dhs_file = next(
        (
            f
            for f in Path(os.path.join(dhs_data, country["name"])).glob(
                f"{country['alpha-2']}_*.zip"
            )
            if utils.extract_date(f) == country["common_survey"]
        ),
        None,
    )

    print(f"{country['name']} : {dhs_file.name}")

    rwi = utils.compute_dhs_index(dhs_file)
    rwi.loc[:, "country"] = country["name"].lower()
    rwi_surveys.append(rwi)
# export combined DHS data to CSV
pd.concat(rwi_surveys).to_csv(out_dir / "common" / "DHS_RWI.csv", index=False)

#########################################################################################
#### Compile international wealth index by Lee in each country and save as CSV
#########################################################################################

print("*" * 50)
print("Compiling DHS international wealth index")
print("*" * 50)

iwi_surveys = []

# iwi was used to train Lee's model, and is computed here from DHS variables
for _, country in countries.iterrows():
    # find the DHS data file for the country
    dhs_file = next(
        (
            f
            for f in Path(os.path.join(dhs_data, country["name"])).glob(
                f"{country['alpha-2']}_*.zip"
            )
            if utils.extract_date(f) == country["common_survey"]
        ),
        None,
    )

    print(f"{country['name']} : {dhs_file.name}")

    iwi = utils.compute_dhs_index(dhs_file, index="iwi")
    iwi.loc[:, "country"] = country["name"].lower()
    iwi_surveys.append(iwi)
# export combined DHS data to CSV
pd.concat(iwi_surveys).to_csv(out_dir / "common" / "DHS_IWI.csv", index=False)

#########################################################################################
#### Compile harmonised asset wealth index by Yeh in each country and save as CSV
#########################################################################################
# Yeh's training data
dhs_clusters = pd.read_csv(os.path.join(RAW_DIR, "Yeh", "dhs_clusters.csv")).drop(
    columns=["country", "urban_rural"]
)
# Yeh's pooled wealth index data
dhs_pooled = (
    pd.read_csv(os.path.join(RAW_DIR, "Yeh", "dhs_wealth_index.csv"))
    .dropna(subset=["LATNUM", "LONGNUM"])
    .rename(
        columns={
            "cluster": "cluster_id",
            "svyid": "DHSYEAR",
            "cname": "DHSCC",
        }
    )
)
dhs_merged = pd.merge(
    dhs_pooled,
    dhs_clusters,
    left_on=["LATNUM", "LONGNUM", "wealthpooled"],
    right_on=["lat", "lon", "wealthpooled"],
    validate="1:1",
)
# extract the actual survey year from the svyid column
dhs_merged["DHSYEAR"] = (
    dhs_merged["DHSYEAR"].map(lambda x: x[2:6] if len(x) > 6 else x[2:]).astype(int)
)

# correct survey years for BEN and CIV  based on known discrepancies
dhs_merged.loc[dhs_merged["iso3"] == "BEN", "DHSYEAR"] = 2011
dhs_merged.loc[dhs_merged["iso3"] == "CIV", "DHSYEAR"] = 2011

hwi_surveys = []

# filter to only include survey years that are in the common survey years
for _, country in countries.iterrows():
    dhs = dhs_merged[
        (dhs_merged["iso3"] == country["alpha-3"])
        & (dhs_merged["DHSYEAR"] == country["common_survey"])
    ]
    hwi_surveys.append(dhs)
# export combined DHS data to CSV
hwi_surveys = pd.concat(hwi_surveys).rename(columns={"wealthpooled": "hwi"})
hwi_surveys["country"] = hwi_surveys["country"].str.lower()
hwi_surveys["urban_rural"] = (
    hwi_surveys.loc[:, "URBAN_RURA"].map({"R": 1, "U": 2}).astype(np.uint8)
)
hwi_surveys[
    [
        "cluster_id",
        "hwi",
        "DHSCC",
        "DHSYEAR",
        "urban_rural",
        "LATNUM",
        "LONGNUM",
        "country",
    ]
].to_csv(out_dir / "common" / "DHS_HWI.csv", index=False)

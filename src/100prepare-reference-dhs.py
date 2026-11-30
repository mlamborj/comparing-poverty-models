"""
This script compiles the latest and contemporary DHS data for each country and saves them as CSV files.
The script extracts the relative wealth index (RWI) for each country based on eligible DHS data as specified in the config file.
The compiled data is saved in the RAW_DIR/DHS/latest and RAW_DIR/DHS/contemporary directories.
"""

import os
from pathlib import Path

import pandas as pd

from config import EXTERNAL_DIR, MODEL_NAMES, RAW_DIR

# custom imports
from modules import utils

countries = utils.countries

dhs_data = Path(EXTERNAL_DIR) / "DHS"
out_dir = Path(RAW_DIR) / "DHS"

# create output directories if they don't exist
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "latest").mkdir(parents=True, exist_ok=True)
(out_dir / "contemporary").mkdir(parents=True, exist_ok=True)

#########################################################################################
#### Compile latest DHS data in each country and save as CSV
#########################################################################################

print("*" * 50)
print("Compiling latest DHS data")
print("*" * 50)

surveys = []

for _, country in countries.iterrows():
    # find the latest DHS data file for the country
    latest_file = next(
        (
            f
            for f in Path(os.path.join(dhs_data, country["name"])).glob(
                f"{country['alpha-2']}_*.zip"
            )
            if utils.extract_date(f) == country["latest_survey"]
        ),
        None,
    )

    print(f"{country['name']} : {latest_file.name}")

    dhs = utils.compute_dhs_index(latest_file)
    surveys.append(dhs)
# export combined DHS data to CSV
pd.concat(surveys).rename(columns={"rwi": "wealth_index"}).to_csv(
    out_dir / "latest" / "DHS_latest.csv", index=False
)

#########################################################################################
#### Compile contemporary DHS data for each model and save as CSV
#########################################################################################

print("\n")
print("*" * 50)
print("Compiling contemporary DHS data")
print("*" * 50)

surveys = []

for model in MODEL_NAMES + ["Ensemble"]:
    print(f"\nProcessing {model}:")
    print("*" * 20)
    for _, country in countries.iterrows():
        # find the contemporary DHS data for the model and country
        contemporary_file = next(
            (
                f
                for f in Path(os.path.join(dhs_data, country["name"])).glob(
                    f"{country['alpha-2']}_*.zip"
                )
                if utils.extract_date(f) == country[model]
            ),
            None,
        )

        print(f"{country['name']} : {contemporary_file.name}")

        dhs = utils.compute_dhs_index(contemporary_file)
        surveys.append(dhs)
    # export combined DHS data to CSV
    pd.concat(surveys).rename(columns={"rwi": "wealth_index"}).to_csv(
        out_dir / "contemporary" / f"DHS_{model}.csv", index=False
    )

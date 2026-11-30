# Examining the consistency of Earth Observation-based Machine Learning models for predicting poverty in sub-Saharan Africa

<a target="_blank" href="https://datalumina.com/">
    <img src="https://img.shields.io/badge/Datalumina-Project%20Template-2856f7" alt="Datalumina Project" />
</a>

This repository contains the code required to reproduce the figures, tables, and supplementary visualizations associated with the manuscript submitted by Mlambo et al. (2026).

## Raw data

All the data used in these analyses are available from online repositories and can be downloaded for individual countries. 
- <a href=https://dhsprogram.com/data/>Demographic and Health Surveys (DHS) </a>can be obtained upon registration.
- <a href=https://data.humdata.org/dataset/relative-wealth-index>Relative wealth index (RWI)</a> data by Chi et al. (2022).
- <a href=https://doi.org/10.7910/DVN/5OGWYM>International wealth index (IWI) </a>poverty maps by Lee and Braithwaite (2022).
- <a href=https://github.com/sustainlab-group/africa_poverty>Harmonized wealth index </a>by Yeh et al. (2020).
- <a href=https://hub.worldpop.org/>WorldPop </a>raster files for 2020.
- <a href=https://human-settlement.emergency.copernicus.eu/ghs_smod2019.php/>Global Human Settlement Layer </a> for 2019.

## Instructions
Install the required packages from `requirements.txt` into a virtual environment.

### Downloads
1. Download wealth predictions by the three models from the links provided and extract into `./data/raw/<MODEL_NAME>`.
For Yeh's model get the three files `cluster_pred_dhs_indices_gadm2.csv`, `dhs_clusters.csv` and `dhs_wealth_index.csv`.
2. Download zipped DHS files for each country and model as listed in `./data/external/country_list.csv`. For each country
you need both the household recode `.dta` and shapefile `.shp`. These two zip files should automatically be zipped together
at download. Save all files into `./data/external/DHS/<COUNTRY_NAME>`, e.g. for Angola 2015 DHS: `./data/external/DHS/Angola/AO_2015-16_DHS_10072024_1356_207343.zip`. *No need to extract the zip files*.
3. Download 1km unconstrained population density and population count rasters for 2020 for each country. Save all `.tif` files to `./data/external/population`.
4. Download the GHSL raster and extract  to `./data/external/`.

### Execution
Run the scripts in `./src/` in order from 100 - 110 to generate the data for figures.

Run `./notebooks/Figures.ipynb` to reproduce the figures in the article.

Run the scripts `./src/300*.py` for the analysis using vector polygons.


## Project Organization

```
├── data
│   ├── external       <- Data from third party sources.
|       └── DHS        <- DHS source files
|           └── Angola
|           └── Benin
|           .
|           .
|           
|       └── IWI
|       └── population
|   
│   ├── interim        <- Intermediate data.
│   ├── processed      <- The final datasets for reporting and generating figures.
│   └── raw            <- Folders DHS, Chi, Lee and Yeh containing the source data.
│
├── notebooks          <- Jupyter notebooks for generating figures
│
├── reports            <- Generated analysis
│   └── figures        <- Generated figures to be used in the manuscript.
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment.
│
└── src                         <- Source code for this project.
    │
    ├── config.py               <- Variables and configuration
```

--------

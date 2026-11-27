import os
from collections import Counter

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
import rioxarray as rxr
import xarray as xr
from rasterio import features, transform
from rasterstats import zonal_stats
from shapely.geometry import Polygon

from config import COUNTRIES_FILE, GADM_FILE, RAW_DIR, SMOD_FILE
from modules.international_wealth_index import build_iwi
import io
from zipfile import ZipFile

countries = pd.read_csv(COUNTRIES_FILE)
# valid_countries = countries[countries["is_validation"] == 1]
# valid_countries = dict(zip(valid_countries["name"], valid_countries["alpha-2"]))
# countries = dict(zip(countries["name"], countries["alpha-3"]))


def read_boundary(country_name: str = None, admin_level: int = 0) -> gpd.GeoDataFrame:
    """
    Function for reading country boundary data.
    Reads country boundary data from the GADM database and returns a GeoDataFrame
    of either admin 0 or admin 2 level.

    Args:
        country_name (str): Name of the country. Defaults to None.
        admin_level (int, optional): Admin level. Defaults to 0.

    Returns:
        gpd.GeoDataFrame: boundary data for the country
    """
    if admin_level == 0:
        gdf = gpd.read_file(
            GADM_FILE,
            layer="country_boundaries",
        )
    else:
        gdf = gpd.read_file(
            GADM_FILE,
            layer="district_boundaries",
        )
    return gdf[gdf["country_name"] == country_name] if country_name else gdf


def urbanisation_class(da: xr.Dataset, country: str) -> xr.Dataset:
    if country not in countries.keys():
        smod = rxr.open_rasterio(SMOD_FILE, masked=True).squeeze()
    else:
        smod = rxr.open_rasterio(
            os.path.join(RAW_DIR, f"SMOD/{countries[country]}_smod.tif"), masked=True
        ).squeeze()
    # clip smod raster to country extent and export
    da["smod"] = smod.rio.reproject_match(da)
    return da


def sample_points(
    raster_path: str, points: gpd.GeoDataFrame, column: str, out_crs="EPSG:4326"
) -> gpd.GeoDataFrame:
    """Function for extracting raster values at point locations.
    Args:
        raster_path (str): path to raster file
        points (gpd.GeoDataFrame): point data
        column (str): column name for extracted raster values
        out_crs (str, optional): output crs. Defaults to 'EPSG:4326'.
    Returns:
        gpd.GeoDataFrame: point data with extracted raster values
    """

    with rio.open(raster_path, masked=True) as src:
        # transfom point crs to match raster
        points = points.to_crs(src.crs) if points.crs != src.crs else points
        coord_list = list(zip(points["geometry"].x, points["geometry"].y))
        points.loc[:, column] = [
            x[0] for x in src.sample(coord_list, indexes=1, masked=True)
        ]
        points.loc[:, column] = points[column].map(
            lambda x: x if isinstance(x, float) else x.astype(np.float64)
        )
    return points.to_crs(out_crs) if points.crs != out_crs else points


def sample_polygons(raster, polygons, stats, out_crs="EPSG:4326"):
    polygons = polygons.reset_index().drop(columns="index")
    # calculate zonal stat and add to geodataframe
    if isinstance(raster, xr.DataArray):
        polygons = (
            polygons.to_crs(raster.rio.crs)
            if polygons.crs != raster.rio.crs
            else polygons
        )
        polygons[stats] = pd.DataFrame(
            zonal_stats(
                vectors=polygons,
                raster=raster.squeeze().values,
                stats=stats,
                affine=raster.rio.transform(),
                nodata=raster.rio.nodata,
                all_touched=True,
            )
        )[stats]
    else:
        with rio.open(raster, masked=True) as src:
            polygons = polygons.to_crs(src.crs) if polygons.crs != src.crs else polygons
            polygons[stats] = pd.DataFrame(
                zonal_stats(
                    vectors=polygons,
                    raster=src.read(1),
                    stats=stats,
                    affine=src.transform,
                    nodata=src.meta["nodata"],
                    all_touched=True,
                )
            )[stats]
    return polygons.to_crs(out_crs) if polygons.crs != out_crs else polygons


def rasterize_polygons(
    polygons: gpd.GeoDataFrame, column: str, resolution: float = 0.01
) -> xr.DataArray:
    """
    Function for rasterizing polygons to a raster.
    Creates a raster from polygons with values from a specified column of the given resolution.
    Args:
        polygons (gpd.GeoDataFrame): polygons to rasterize
        column (str): column name for raster values
        resolution (float): desired resolution

    Returns:
        xr.DataArray: rasterized data
    """

    xmin, ymin, xmax, ymax = polygons.total_bounds
    pixel_size = resolution

    # Create the coordinate grids
    x = np.arange(xmin, xmax + pixel_size, pixel_size)
    y = np.arange(ymin, ymax + pixel_size, pixel_size)

    template = xr.DataArray(
        np.zeros((len(y), len(x)), dtype=np.float32),
        dims=["y", "x"],
        coords={
            "y": y[::-1],
            "x": x,
        },  # Note: y is reversed to have top-left (NW) origin
    ).rio.write_crs(polygons.crs)

    burned = features.rasterize(
        shapes=(
            (geom, value)
            for geom, value in zip(polygons.geometry, polygons[f"{column}"])
        ),
        out_shape=(len(template.y), len(template.x)),
        fill=np.nan,
        transform=transform.from_origin(
            west=xmin, north=ymax, xsize=pixel_size, ysize=pixel_size
        ),
        all_touched=True,  ## consider changing to False
        dtype=np.float32,
    )
    raster = (
        xr.DataArray(burned, dims=["y", "x"], coords={"y": template.y, "x": template.x})
        .rio.write_crs(polygons.crs)
        .rio.write_nodata(np.nan)
    )
    return raster


def rasterize_points(
    points: gpd.GeoDataFrame, column: str, cell_size: float
) -> xr.DataArray:
    """
    Rasterize points into a grid using values from a column.
    Args:
        points (gpd.GeoDataFrame): Points to rasterize.
        column (str): Column name for raster values.
        cell_size (float): Desired cell resolution.
    """
    # Extract raster extent
    xmin, ymin, xmax, ymax = points.total_bounds

    # Define raster dimensions
    x_edges = np.arange(xmin, xmax + cell_size, cell_size)
    y_edges = np.arange(ymin, ymax + cell_size, cell_size)

    ncols = len(x_edges) - 1
    nrows = len(y_edges) - 1

    # Digitize points into grid indices
    x_idx = np.digitize(points.geometry.x.values, x_edges) - 1
    y_idx = np.digitize(points.geometry.y.values, y_edges) - 1

    # Flip y to match raster row order (top=0)
    y_idx = nrows - 1 - y_idx
    # Aggregate values per cell using mean if multiple points fall into the same cell
    agg = pd.DataFrame({"x_idx": x_idx, "y_idx": y_idx, "value": points[column].values})
    agg = agg.groupby(["y_idx", "x_idx"])["value"].mean().reset_index()

    # Create raster
    out_raster = np.full((nrows, ncols), np.nan, dtype=np.float32)
    out_raster[agg["y_idx"], agg["x_idx"]] = agg["value"]

    # Compute cell centers for coords
    x_coords = x_edges[:-1] + cell_size / 2
    y_coords = y_edges[:-1] + cell_size / 2
    y_coords = y_coords[::-1]  # flip so descending (rasterio convention)

    da = xr.DataArray(
        out_raster,
        dims=["y", "x"],
        coords={"y": y_coords, "x": x_coords},
    )

    # Attach georeferencing info
    da = (
        da.rio.write_crs(points.crs)
        .rio.write_transform(transform.from_origin(xmin, ymax, cell_size, cell_size))
        .rio.write_nodata(np.nan)
    )
    return da


def fix_dims(raster):
    """
    Utility function to ensure that spatial dimensions conform to
    rasterio convention.
    Renames dimensions to 'x' and 'y' in the returned dataset.

    Args:
        raster (_type_): Raster to be fixed.

    Returns:
        _type_: Fixed raster.
    """
    y, x = raster.dims.keys() if isinstance(raster, xr.Dataset) else raster.dims
    # fix raster dimensions if required
    if y != "y" or x != "x":
        raster = raster.rename({y: "y", x: "x"})
    return raster


def raster_to_hexgrid(
    raster: xr.DataArray, agg_method: str = "antimode", factor: int = 500
) -> gpd.GeoDataFrame:
    """
    Function to generate a hexagonal (vector) grid from a raster.

    Args:
        raster (xr.DataArray): The input raster data.
        agg_method (str, optional): The aggregation method to use. Should be one of ["mean", "mode", "median", "antimode"].
            Defaults to "antimode".
        factor (int, optional): The factor by which to coarsen the grid.
            Decrease factor for more coarse hexagons. Defaults to 500.

    Returns:
        gpd.GeoDataFrame: A GeoDataFrame containing the hexagonal grid.

    """

    def hexagon(center_x, center_y, size):
        """
        Create a regular hexagon polygon centered at (center_x, center_y).
        size = distance from center to vertex (radius).
        """
        angles = (
            np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
        )  # 6 vertices, closed polygon
        x_hex = center_x + size * np.cos(angles)
        y_hex = center_y + size * np.sin(angles)
        return Polygon(zip(x_hex, y_hex))

    def make_hexgrid(xmin, ymin, xmax, ymax, hex_size, crs=None):
        """
        Create a GeoDataFrame of hexagons covering the given bounding box.
        hex_size = distance from center to vertex (radius).
        """
        dx = np.sqrt(3) * hex_size  # horizontal spacing
        dy = 1.5 * hex_size  # vertical spacing

        cols = np.arange(xmin, xmax + dx, dx)
        rows = np.arange(ymin, ymax + dy, dy)

        hexes = []
        # construct hexagons
        for j, y in enumerate(rows):
            for _, x in enumerate(cols):
                # Offset every other row (staggered layout)
                x_offset = (dx / 2) if (j % 2) else 0
                hexes.append(hexagon(x + x_offset, y, hex_size))

        return gpd.GeoDataFrame(geometry=hexes, crs=crs)

    def agg_func(series, method):
        if len(series) == 0:
            return np.nan

        method = method.lower()
        if method == "mean":
            return series.mean()
        elif method == "median":
            return series.median()
        elif method == "mode":
            modes = series.mode()
            return modes.iloc[0] if not modes.empty else np.nan
        elif method == "antimode":
            counts = Counter(series)
            min_count = min(counts.values())
            rare_values = [v for v, c in counts.items() if c == min_count]
            return rare_values[0]
        else:
            raise ValueError(
                "Invalid method. Choose from 'mean', 'median', 'mode', or 'antimode'."
            )

    # Extract valid pixel values
    raster_values = raster.values
    nodata = raster.rio.nodata
    mask = ~np.isnan(raster_values) if np.isnan(nodata) else raster_values != nodata

    rows, cols = np.where(mask)
    xs, ys = raster.x[cols].values, raster.y[rows].values
    values = raster_values[rows, cols]

    # Create GeoDataFrame of valid pixels
    points_gdf = gpd.GeoDataFrame(
        {"value": values}, geometry=gpd.points_from_xy(xs, ys), crs=raster.rio.crs
    )

    # Create hexagonal grid covering raster extent
    xmin, ymin, xmax, ymax = raster.rio.bounds()
    # determine hexagon size (resolution)
    hex_size = (xmax - xmin) / factor
    hexgrid = make_hexgrid(xmin, ymin, xmax, ymax, hex_size, crs=points_gdf.crs)

    # Spatial join: assign each pixel to its hex and aggregate pixel values by hexagon
    hexgrid["Value"] = (
        gpd.sjoin(points_gdf, hexgrid, predicate="within")
        .groupby("index_right")["value"]
        .apply(agg_func, method=agg_method)
    )

    return hexgrid


def extract_date(file_path) -> int:
    """
    Extract the survey year from the file path.
    """
    filename = file_path.name
    return int(filename[3:7])  # survey year


def _read_dta_from_stream(file_stream, process_iwi=False) -> pd.DataFrame:
    """
    Read a Stata file from a stream and return a DataFrame, and optionally 
    compute the International Wealth Index (IWI).
    """
    hr_df = pd.read_stata(file_stream, convert_categoricals=False)
    
    if process_iwi:
        # Compute IWI
        iwi_df = build_iwi(
            hr_df,
            missing="propagate",  # households with >3 missing items get NaN iwi
            # phone_columns=["hv221"],
        )

        # Merge back to hr_df
        hr_df = hr_df.merge(
            iwi_df[["hv001", "hv002", "iwi"]],
            on=["hv001", "hv002"],
            validate="1:1",
        )[["hv001", "iwi"]]
    else:
        hr_df = hr_df[["hv001", "hv271"]].rename(columns={"hv271": "rwi"})
        # Determine wealth index scale factor based on the range of wealth_index values
        exp = np.floor(np.log10(hr_df["rwi"].std()))
        sf = 10**exp
        hr_df["rwi"] = hr_df["rwi"] / sf

    return hr_df.rename(columns={"hv001": "cluster_id"})


def compute_dhs_index(zipfile_name: str, index: str='rwi') -> pd.DataFrame:
    """
    Compute wealth index from household DHS data files.

    Args:
        zipfile_name (str): Path to the zip file containing the data.
        index (str, optional): The index variable to use. Use `rwi` for relative wealth index or
        `iwi` for international wealth index. Defaults to `rwi`.

    Raises:
        FileNotFoundError: If no .dta files or .shp files are found in the zip.
        ValueError: If the specified index is not found in the data.

    Returns:
        pd.DataFrame: A DataFrame containing the selected wealth index.
    """
    hr_dfs = []
    gdf = None
    
    index = index.lower()
    if index not in ['rwi', 'iwi']:
        raise ValueError("Invalid index specified. Use 'rwi' or 'iwi'.")

    with ZipFile(zipfile_name) as zf:
        for file in zf.namelist():
            # Case 1: .dta file directly inside the outer zip
            if file.lower().endswith(".dta"):
                with zf.open(file) as f:
                    hr_dfs.append(_read_dta_from_stream(f, process_iwi=(index == 'iwi')))

            # Case 2: Nested zip file containing .dta file(s)
            elif file.lower().endswith(".zip"):
                with zf.open(file) as nested_f:
                    nested_bytes = io.BytesIO(nested_f.read())
                    with ZipFile(nested_bytes) as nested_zf:
                        for nested_file in nested_zf.namelist():
                            if nested_file.lower().endswith(".dta"):
                                with nested_zf.open(nested_file) as dta_f:
                                    hr_dfs.append(_read_dta_from_stream(dta_f, process_iwi=(index == 'iwi')))

            # Case 3: Shapefile inside the outer zip
            elif file.lower().endswith(".shp"):
                ge_path = f"zip://{zipfile_name}!{file}"
                gdf = gpd.read_file(ge_path)[
                    ["DHSCC", "DHSCLUST", "DHSYEAR", "URBAN_RURA", "LATNUM", "LONGNUM"]
                ].rename(
                    columns={"DHSCLUST": "cluster_id", "URBAN_RURA": "urban_rural"}
                )

    if not hr_dfs:
        raise FileNotFoundError(f"No .dta files found in {zipfile_name}")
    if gdf is None:
        raise FileNotFoundError(f"No .shp file found in {zipfile_name}")

    # Combine all found .dta DataFrames into a single DataFrame
    hr_df = pd.concat(hr_dfs, ignore_index=True)

    # Average index by cluster
    hr_df = hr_df.groupby(by="cluster_id", as_index=False)[index].mean()

    # Join cluster coordinates
    gdf["urban_rural"] = (
        gdf.loc[:, "urban_rural"].map({"R": 1, "U": 2}).astype(np.uint8)
    )
    dhs = pd.merge(hr_df, gdf, on="cluster_id", validate="1:1")
    return dhs


# if __name__ == "__main__":
#     # Example usage of the functions
#     gdf = read_boundary("Angola", admin_level=0)
#     from model_sampling import lee_model, mccallum_model, yeh_model, chi_model
#     rasterize_points(lee_model('Angola'), 'Lee').rio.to_raster(os.path.join(outputs, 'angola_lee.tif'))
#     fix_dims(mccallum_model('Angola')).rio.to_raster(os.path.join(outputs, 'angola_mccallum.tif'))
#     chi_model('Angola').rio.to_raster(os.path.join(outputs, 'angola_chi.tif'))
#     rasterize_polygons(yeh_model('Angola'), 'Yeh').rio.to_raster(os.path.join(outputs, 'angola_yeh.tif'))

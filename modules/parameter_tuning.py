import math
from collections.abc import Callable

import geopandas as gpd
import polars as pl
from shapely.geometry import Point


from modules.haversine import haversine_expr
from modules.primitives.config import MAX_CANDIDATES
from modules.primitives.instrumentation import measure_time
from modules.primitives.schema import (
    GeographicPositionSchema,
    PositionState,
    ProjectedPositionSchema,
    validate_schema_columns,
)


def estimate_min_pts(n: int) -> int:
    return math.ceil(math.log(n))


def _calculate_k_distances(
    df: pl.DataFrame,
    k: int,
    distance_expr: Callable[[dict], pl.Expr],
) -> pl.Series:
    if k < 1:
        raise ValueError("k must be greater than or equal to 1")

    if len(df) < k:
        raise ValueError("number of points must be greater than or equal to k")

    distances = []

    for i in range(len(df)):
        point = df.row(i, named=True)

        distance_df = df.with_columns(distance_expr(point).alias("distance"))

        k_distance = distance_df.get_column("distance").bottom_k(k).max()

        distances.append(k_distance)

    return pl.Series("k_distance", distances).sort(descending=True)


def calculate_spatial_k_distances(
    df: pl.DataFrame,
    *,
    k: int,
) -> pl.Series:
    validate_schema_columns(
        df,
        GeographicPositionSchema,
    )

    def spatial_distance(point: dict) -> pl.Expr:
        return haversine_expr(
            pl.lit(point["latitude"]),
            pl.lit(point["longitude"]),
            pl.col("latitude"),
            pl.col("longitude"),
        )

    return _calculate_k_distances(
        df,
        k,
        spatial_distance,
    )


def calculate_temporal_k_distances(
    df: pl.DataFrame,
    *,
    k: int,
) -> pl.Series:
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column is required")

    def temporal_distance(point: dict) -> pl.Expr:
        return (
            (pl.col("timestamp") - pl.lit(point["timestamp"])).abs().dt.total_seconds()
        )

    return _calculate_k_distances(
        df,
        k,
        temporal_distance,
    )


def find_knee(
    values: pl.Series,
    *,
    normalize: bool = True,
) -> float:
    if values.is_empty():
        raise ValueError("values must not be empty")

    points = pl.DataFrame(
        {
            "index": pl.int_range(0, len(values), eager=True),
            "value": values,
        }
    )

    if normalize:
        points = points.with_columns(
            (pl.col("index") / (pl.col("index").max() - pl.col("index").min())).alias(
                "x"
            ),
            (
                (pl.col("value") - pl.col("value").min())
                / (pl.col("value").max() - pl.col("value").min())
            ).alias("y"),
        )
    else:
        points = points.with_columns(
            pl.col("index").alias("x"),
            pl.col("value").alias("y"),
        )

    knee = (
        points.with_columns((pl.col("x") + pl.col("y")).alias("score"))
        .sort("score")
        .row(0, named=True)
    )

    return knee["value"]


@measure_time
def estimate_st_dbscan_parameters(
    positions: pl.DataFrame,
) -> tuple[int, float, float]:
    min_pts = estimate_min_pts(len(positions))

    spatial_k_distances = calculate_spatial_k_distances(
        positions,
        k=min_pts,
    )

    temporal_k_distances = calculate_temporal_k_distances(
        positions,
        k=min_pts,
    )

    eps_space = find_knee(spatial_k_distances)
    eps_time = find_knee(temporal_k_distances)

    return min_pts, eps_space, eps_time


def calculate_road_k_distances(
    positions: pl.DataFrame,
    edges: gpd.GeoDataFrame,
    *,
    k: int,
) -> pl.Series:
    if k < 1:
        raise ValueError("k must be greater than or equal to 1")

    if len(edges) < k:
        raise ValueError("number of edges must be greater than or equal to k")

    distances = []

    for position in positions.iter_rows(named=True):
        point = Point(
            position["x"],
            position["y"],
        )

        road_distances = edges.geometry.distance(point).sort_values()

        k_distance = road_distances.iloc[k - 1]

        distances.append(k_distance)

    return pl.Series(
        f"{k}_nearest_road_distance",
        distances,
    ).sort(descending=True)


@measure_time
def estimate_search_radius(
    positions: pl.DataFrame,
    edges: gpd.GeoDataFrame,
    *,
    quantile: float = 0.95,
) -> float:
    validate_schema_columns(
        positions,
        ProjectedPositionSchema,
    )

    moving_positions = positions.filter(
        pl.col("state") == PositionState.MOVEMENT
    )

    if moving_positions.is_empty():
        raise ValueError("no movement positions available to estimate search radius")

    road_k_distances = calculate_road_k_distances(
        moving_positions,
        edges,
        k=MAX_CANDIDATES,
    )

    return road_k_distances.quantile(quantile)

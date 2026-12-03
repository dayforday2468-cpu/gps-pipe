from datetime import datetime

import polars as pl

from modules.dbscan import st_dbscan
from modules.parameter_tuning import estimate_st_dbscan_parameters
from modules.primitives.datafilter import filter_points
from modules.primitives.instrumentation import initialize_instrumentation
from modules.primitives.data_initialization import initialize_data
from modules.primitives.schema import PositionState
from modules.primitives.visualization import GPSVisualizer


if __name__ == "__main__":
    initialize_instrumentation(__file__)

    batches = initialize_data()

    start = datetime(2026, 8, 1, 7, 0)
    end = datetime(2026, 8, 2, 0, 0)
    time_range = f"{start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}"

    positions = filter_points(
        batches.raw_positions,
        start,
        end,
    )

    min_pts, eps_space, eps_time = estimate_st_dbscan_parameters(
        positions,
    )

    position_segments, clusters, movements = st_dbscan(
        positions,
        eps_space=eps_space,
        eps_time=eps_time,
        min_pts=min_pts,
    )

    segmented = positions.join(
        position_segments,
        on="position_id",
        how="inner",
    )

    print(f"MinPts: {min_pts}")
    print(f"Spatial Eps: {eps_space:.2f} m")
    print(f"Temporal Eps: {eps_time:.2f} s")

    print("=== Clusters ===")
    print(clusters)

    print("=== Movements ===")
    print(movements)

    visualizer = GPSVisualizer(
        title=f"ST-DBSCAN segmentation - {time_range}",
    )

    removed = segmented.filter(
        pl.col("state") == PositionState.REMOVED.value
    )

    visualizer.add(
        removed,
        label=f"Removed ({len(removed)} points)",
        point_color="gray",
    )

    stay_segment_ids = (
        segmented
        .filter(pl.col("state") == PositionState.STAY.value)
        .get_column("segment_id")
        .unique()
        .sort()
    )

    for segment_id in stay_segment_ids:
        stay = segmented.filter(
            (pl.col("state") == PositionState.STAY.value)
            & (pl.col("segment_id") == segment_id)
        )

        visualizer.add(
            stay,
            label=f"Stay {segment_id} ({len(stay)} points)",
        )

    movement_segment_ids = (
        segmented
        .filter(pl.col("state") == PositionState.MOVEMENT.value)
        .get_column("segment_id")
        .unique()
        .sort()
    )

    for segment_id in movement_segment_ids:
        movement = segmented.filter(
            (pl.col("state") == PositionState.MOVEMENT.value)
            & (pl.col("segment_id") == segment_id)
        )

        visualizer.add(
            movement,
            label=f"Movement {segment_id} ({len(movement)} points)",
            point_color="black",
        )

    visualizer.animate(mode="time")
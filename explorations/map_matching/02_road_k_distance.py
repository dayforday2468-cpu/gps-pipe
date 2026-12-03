from datetime import datetime

import matplotlib.pyplot as plt
import polars as pl

from modules.dbscan import st_dbscan
from modules.parameter_tuning import (
    estimate_min_pts,
    calculate_road_k_distances,
    calculate_spatial_k_distances,
    calculate_temporal_k_distances,
    find_knee,
)
from modules.primitives.config import MAX_CANDIDATES
from modules.primitives.datafilter import filter_points
from modules.primitives.instrumentation import initialize_instrumentation
from modules.primitives.data_initialization import initialize_data
from modules.primitives.schema import PositionState
from modules.projection import project_positions
from modules.road_network import load_road_network


if __name__ == "__main__":
    initialize_instrumentation(__file__)

    batches = initialize_data()

    start = datetime(2026, 8, 1, 7, 0)
    end = datetime(2026, 8, 2, 0, 0)
    time_range = f"{start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}"

    raw_positions = filter_points(
        batches.raw_positions,
        start,
        end,
    )

    # ST-DBSCAN을 실행한다.
    min_pts = estimate_min_pts(len(raw_positions))

    spatial_k_distances = calculate_spatial_k_distances(
        raw_positions,
        k=min_pts,
    )

    temporal_k_distances = calculate_temporal_k_distances(
        raw_positions,
        k=min_pts,
    )

    eps_space = find_knee(spatial_k_distances)
    eps_time = find_knee(temporal_k_distances)

    position_segments, clusters, movements = st_dbscan(
        raw_positions,
        eps_space=eps_space,
        eps_time=eps_time,
        min_pts=min_pts,
    )

    segmented_positions = raw_positions.join(
        position_segments,
        on="position_id",
        how="inner",
    )

    # 후처리 결과에서 이동으로 분류된 point만 선택한다.
    moving_positions = segmented_positions.filter(
        pl.col("state") == PositionState.MOVEMENT.value
    )

    # 도로망과 GPS point를 동일한 평면 좌표계로 변환한다.
    road_network = load_road_network(
        moving_positions,
    )

    projected_positions = project_positions(
        moving_positions,
        road_network.network.graph["crs"],
    )

    # 각 GPS point에서 k번째로 가까운 도로까지의 거리를 계산한다.
    road_k = MAX_CANDIDATES

    road_k_distances = calculate_road_k_distances(
        projected_positions,
        road_network.edges,
        k=road_k,
    )

    # 상위 95%의 GPS point가 road_k개의 후보 도로를 확보할 수 있는
    # 거리를 search radius 후보로 사용한다.
    search_radius = road_k_distances.quantile(0.95)

    print(f"=== {road_k}-Nearest Road Distance ===")
    print(road_k_distances.describe())
    print(f"95% quantile: {search_radius:.2f} m")

    plt.hist(
        road_k_distances,
        bins=50,
    )

    plt.axvline(
        search_radius,
        linestyle="--",
        label=f"95% Quantile: {search_radius:.2f} m",
    )

    plt.xlabel(f"Distance to {road_k}-Nearest Road (m)")
    plt.ylabel("Frequency")
    plt.title(f"{road_k}-Nearest Road Distance Distribution - {time_range}")
    plt.legend()

    plt.show()
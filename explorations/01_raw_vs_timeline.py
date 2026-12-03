from datetime import datetime

import polars as pl

from modules.primitives.datafilter import filter_intervals, filter_points
from modules.primitives.instrumentation import initialize_instrumentation
from modules.primitives.data_initialization import initialize_data
from modules.primitives.visualization import GPSVisualizer

if __name__ == "__main__":
    initialize_instrumentation(__file__)

    batches = initialize_data()

    # 하루치 데이터 필터링
    start = datetime(2026, 8, 11, 0, 0)
    end = datetime(2026, 8, 12, 0, 0)
    time_range = f"{start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}"

    raw_filtered = filter_points(
        batches.raw_positions,
        start,
        end,
    )

    timeline_filtered = filter_points(
        batches.timeline_paths,
        start,
        end,
    )

    visits_filtered = filter_intervals(
        batches.visits,
        start,
        end,
    )

    activities_filtered = filter_intervals(
        batches.activities,
        start,
        end,
    )

    # activity 시작점을 시각화용 latitude/longitude로 변환
    activities_points = activities_filtered.select(
        pl.col("start_latitude").alias("latitude"),
        pl.col("start_longitude").alias("longitude"),
    )

    # GPS 데이터 비교 시각화
    visualizer = GPSVisualizer(
        title=f"GPS Data Comparison - {time_range}",
        show_legend=True,
    )

    visualizer.add(
        raw_filtered,
        label="Raw GPS",
        point_size=5,
        point_color="black",
        show_line=True,
        line_color="black",
        line_width=0.8,
        alpha=0.5,
    )

    visualizer.add(
        timeline_filtered,
        label="Timeline Path",
        point_size=7,
        point_color="blue",
        show_line=True,
        line_color="blue",
        line_width=1.5,
        alpha=0.8,
    )

    visualizer.add(
        visits_filtered,
        label="Visit",
        point_size=40,
        point_color="red",
        show_line=False,
        alpha=0.9,
    )

    visualizer.add(
        activities_points,
        label="Activity",
        point_size=30,
        point_color="green",
        show_line=False,
        alpha=0.9,
    )

    visualizer.show()

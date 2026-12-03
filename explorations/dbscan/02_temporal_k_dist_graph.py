from datetime import datetime

import matplotlib.pyplot as plt

from modules.parameter_tuning import calculate_temporal_k_distances, find_knee, estimate_min_pts
from modules.primitives.datafilter import filter_points
from modules.primitives.instrumentation import initialize_instrumentation
from modules.primitives.data_initialization import initialize_data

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

    min_pts = estimate_min_pts(len(positions))

    k_distances = calculate_temporal_k_distances(
        positions,
        k=min_pts,
    )

    eps = find_knee(k_distances)

    print(f"MinPts: {min_pts}")
    print(f"Temporal Eps: {eps:.2f} s")

    plt.plot(k_distances.to_list())
    plt.axhline(
        y=eps,
        color="red",
        linestyle="--",
        label=f"Eps = {eps:.2f} s",
    )

    plt.xlabel("Points sorted by k-distance")
    plt.ylabel(f"{min_pts}-NN distance (s)")
    plt.title(f"Temporal {min_pts}-distance graph - {time_range}")
    plt.grid()
    plt.legend()
    plt.show()

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import shutil

import polars as pl

from modules.primitives.config import DATA_DIR, SOURCE_PATH, ROAD_NETWORK_DIR
from modules.primitives.dataload import (
    load_activities_batches,
    load_raw_positions_batches,
    load_timeline_paths_batches,
    load_visits_batches,
)
from modules.primitives.datastore import load_csv_batches, save_batches
from modules.primitives.instrumentation import measure_time
from modules.primitives.schema import (
    ActivitySchema,
    RawPositionSchema,
    VisitSchema,
)

def reset_data_directory() -> None:
    data_dir = Path(DATA_DIR)

    preserved_paths = {
        Path(SOURCE_PATH).resolve(),
        Path(ROAD_NETWORK_DIR).resolve(),
    }

    for path in data_dir.iterdir():
        if path.resolve() in preserved_paths:
            continue

        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()



@dataclass(frozen=True, slots=True)
class DataBatches:
    @property
    def raw_positions(self) -> Iterator[pl.DataFrame]:
        return load_csv_batches(
            f"{DATA_DIR}/raw_positions.csv",
            RawPositionSchema,
        )

    @property
    def timeline_paths(self) -> Iterator[pl.DataFrame]:
        return load_csv_batches(
            f"{DATA_DIR}/timeline_paths.csv",
            RawPositionSchema,
        )

    @property
    def visits(self) -> Iterator[pl.DataFrame]:
        return load_csv_batches(
            f"{DATA_DIR}/visits.csv",
            VisitSchema,
        )

    @property
    def activities(self) -> Iterator[pl.DataFrame]:
        return load_csv_batches(
            f"{DATA_DIR}/activities.csv",
            ActivitySchema,
        )


def extract_and_save_data() -> None:
    save_batches(
        load_raw_positions_batches(SOURCE_PATH),
        f"{DATA_DIR}/raw_positions.csv",
        RawPositionSchema,
    )

    save_batches(
        load_timeline_paths_batches(SOURCE_PATH),
        f"{DATA_DIR}/timeline_paths.csv",
        RawPositionSchema,
    )

    save_batches(
        load_visits_batches(SOURCE_PATH),
        f"{DATA_DIR}/visits.csv",
        VisitSchema,
    )

    save_batches(
        load_activities_batches(SOURCE_PATH),
        f"{DATA_DIR}/activities.csv",
        ActivitySchema,
    )


@measure_time
def initialize_data() -> DataBatches:
    reset_data_directory()
    extract_and_save_data()
    return DataBatches()

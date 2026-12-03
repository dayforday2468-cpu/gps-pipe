"""Static specifications for composing execution pipelines."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class StageType(StrEnum):
    IO = "io"
    PARAMETER_TUNING = "parameter_tuning"
    PROCESSING = "processing"


@dataclass(frozen=True, slots=True)
class DataSpec:
    name: str
    data_type: type
    description: str = ""
    schema: type[BaseModel] | None = None


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    value_type: type
    description: str = ""
    default: Any = None


@dataclass(frozen=True, slots=True)
class StageSpec:
    name: str
    stage_type: StageType
    function: Callable[..., Any]
    description: str = ""
    inputs: tuple[DataSpec, ...] = ()
    outputs: tuple[DataSpec, ...] = ()
    parameters: tuple[ParameterSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineSpec:
    name: str
    description: str = ""
    stages: tuple[StageSpec, ...] = ()

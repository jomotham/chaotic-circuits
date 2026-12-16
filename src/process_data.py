import lzma
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

__all__ = ["CircuitRun", "TekCapture", "load_tek_channels", "time_to_generation_axis"]

DATA_DIR = Path("../data")
CLOCK_THRESHOLD = 2.5  # V, midpoint of clock


# --- Data Loading ---------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TekCapture:
    """Merged channels from one scope capture."""

    data: pd.DataFrame
    sample_interval: float  # s
    vertical_scales: dict[str, float]  # V/div, keyed by column name
    sources: tuple[str, ...]  # scope file names without extension, in column order

    def __getitem__(self, column: str) -> pd.Series:
        return self.data[column]

    def resolution(self, column: str) -> float:
        """Smallest voltage step for a channel, 1/20 of its V/div."""
        return self.vertical_scales[column] / 20


def read_tek_csv(name: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load one xz-compressed Tektronix scope CSV, named without extension.

    Returns the data as columns `Time` and `CHX`, and the header metadata as strings.
    """
    path = DATA_DIR / f"{name}.CSV.xz"
    metadata: dict[str, str] = {}
    with lzma.open(path, "rt") as f:
        for line in f:
            key, _, value = line.strip().partition(",")
            if key == "TIME":
                channel = value
                break
            if key:
                metadata[key] = value
        else:
            raise ValueError(f"{path.name} has no TIME header row")

        df = pd.read_csv(f, header=None, names=["Time", channel])
    return df, metadata


def check_tek_dfs(dfs: dict[str, pd.DataFrame]) -> None:
    """Raise ValueError if channels repeat or time columns differ."""

    # Verify channels are distinct
    channels = {name: df.columns[1] for name, df in dfs.items()}
    duplicates = [ch for ch, n in Counter(channels.values()).items() if n > 1]
    if duplicates:
        raise ValueError(
            f"Duplicate channels {duplicates}: "
            + ", ".join(f"{name} ({ch})" for name, ch in channels.items())
        )

    # Verify time columns match
    (name0, df0), *rest = dfs.items()
    t0 = df0["Time"]
    for name, df in rest:
        t = df["Time"]
        if not t.equals(t0):
            raise ValueError(
                f"Time column of {name} does not match {name0}: "
                f"{len(t)} points over [{t.iloc[0]}, {t.iloc[-1]}] s vs "
                f"{len(t0)} points over [{t0.iloc[0]}, {t0.iloc[-1]}] s"
            )


def load_tek_channels(
    *names: str, labels: tuple[str, ...] = ("Population", "Clock")
) -> TekCapture:
    """Load scope CSVs from one capture and merge them on their shared time column.

    Files are named without extension.
    If `labels` is present, each file's non-time channels are renamed in order.
    """
    if labels is not None and len(labels) != len(names):
        raise ValueError(
            f"Got {len(labels)} labels {labels} for {len(names)} files {list(names)}"
        )

    loaded = {name: read_tek_csv(name) for name in names}
    dfs = {name: df for name, (df, _) in loaded.items()}
    check_tek_dfs(dfs)

    first, *rest = dfs.values()
    merged = pd.concat([first, *(df.drop(columns="Time") for df in rest)], axis=1)
    if labels is not None:
        merged.columns = ["Time", *labels]

    metadatas = [meta for _, meta in loaded.values()]
    return TekCapture(
        data=merged,
        sample_interval=float(metadatas[0]["Sample Interval"]),
        vertical_scales={
            col: float(meta["Vertical Scale"])
            for col, meta in zip(merged.columns[1:], metadatas)
        },
        sources=tuple(names),
    )


# --- Data Processing ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CircuitRun:
    """A capture split into generations by its clock signal."""

    capture: TekCapture
    switch_time: float  # s
    edge_times: np.ndarray  # s, falling clock edges

    @classmethod
    def from_capture(cls, capture: TekCapture, clock: str = "Clock") -> CircuitRun:
        return cls(
            capture, find_switch_time(capture), falling_edge_times(capture, clock)
        )

    @property
    def sample_interval(self) -> float:
        return self.capture.sample_interval

    @cached_property
    def data(self) -> pd.DataFrame:
        """The capture's data with a `Generation` column added."""
        return self.capture.data.assign(
            Generation=time_to_generation(
                self.capture["Time"], self.switch_time, self.edge_times
            )
        )

    @cached_property
    def generation_medians(self) -> pd.Series:
        """Median population for each generation, indexed by generation number."""
        return self.data["Population"].groupby(self.data["Generation"]).median()

    @cached_property
    def initial_population(self) -> float:
        """Measured population in generation 1, the initial condition (V)."""
        return float(self.generation_medians[1])

    @cached_property
    def generation_axis(self) -> np.ndarray:
        """Each sample's position on a continuous generation axis."""
        return time_to_generation_axis(
            self.capture["Time"], self.switch_time, self.edge_times
        )


def find_falling_edges(clock: np.ndarray) -> np.ndarray:
    """Indices where the clock goes from high to low."""
    high = clock > CLOCK_THRESHOLD
    return np.flatnonzero(high[:-1] & ~high[1:]) + 1


def falling_edge_times(capture: TekCapture, clock: str = "Clock") -> np.ndarray:
    """Times at which the clock channel goes from high to low."""
    time = capture["Time"].to_numpy()
    return time[find_falling_edges(capture[clock].to_numpy())]


def find_switch_time(
    capture: TekCapture,
    population: str = "Population",
    clock: str = "Clock",
    min_jump: float = 0.03,
    edge_tolerance: float = 0.02,
) -> float:
    """Time (s) the circuit was switched on.

    Raises ValueError if the capture doesn't contain the switch-on.

    Switch-on is the first population jump larger than `min_jump` (V) that is more than
    `edge_tolerance` (s) from every falling edge.
    """
    time = capture["Time"].to_numpy()
    pop = capture[population].to_numpy()
    edges = falling_edge_times(capture, clock)

    jump_times = time[1:][np.abs(np.diff(pop)) > min_jump]
    for t in jump_times:
        if edges.size == 0 or np.abs(edges - t).min() > edge_tolerance:
            return float(t)
    raise ValueError(f"No switch time found for capture from sources {capture.sources}")


def time_to_generation(
    t: ArrayLike, switch_time: float, edge_times: np.ndarray
) -> np.ndarray:
    """Generation number at time(s) `t`.

    Gen 1 is the initial condition before switch-on, gen 2 runs from switch-on
    to the first falling clock edge, and each later edge starts a new generation.
    """
    t = np.asarray(t)
    edge_times = edge_times[edge_times > switch_time]
    generation = np.searchsorted(edge_times, t, side="right") + 2
    return np.where(t < switch_time, 1, generation)


def time_to_generation_axis(
    t: ArrayLike, switch_time: float, edge_times: np.ndarray
) -> np.ndarray:
    """Map times to a continuous axis, with generation n spanning [n - 0.5, n + 0.5)."""
    t = np.asarray(t)
    edge_times = edge_times[edge_times > switch_time]
    period = np.diff(edge_times).mean()
    boundaries = np.concatenate(
        [[switch_time - period, switch_time], edge_times, [edge_times[-1] + period]]
    )
    return np.interp(
        t, boundaries, np.arange(len(boundaries)) + 0.5, left=np.nan, right=np.nan
    )

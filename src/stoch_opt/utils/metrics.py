"""Logowanie metryk na trzech osiach: epoki/kroki, wywołania gradientu (IFO) i czas zegarowy."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StepStats:
    """Diagnostyka pojedynczego kroku optymalizatora."""

    step_size: float = 0.0
    backtracks: int = 0
    forward_evals: int = 1
    backward_evals: int = 1
    ifo_samples: int = 0
    batch_size: int = 0
    curvature_updated: bool = False
    direction_restarted: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class MetricsLogger:
    """Zbiera metryki treningowe i zapisuje je do CSV oraz JSON."""

    def __init__(self, metadata: dict[str, Any] | None = None) -> None:
        self.metadata: dict[str, Any] = metadata or {}
        self.records: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def reset_timer(self) -> None:
        self._t0 = time.perf_counter()

    def log(self, **kwargs: Any) -> dict[str, Any]:
        record = {"wall_time_s": self.elapsed, **kwargs}
        self.records.append(record)
        return record

    def save(self, output_dir: str | Path, stem: str = "metrics") -> tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{stem}.json"
        csv_path = out / f"{stem}.csv"

        with json_path.open("w", encoding="utf-8") as f:
            json.dump({"metadata": self.metadata, "records": self.records}, f, indent=2)

        if self.records:
            fieldnames: list[str] = []
            seen: set[str] = set()
            for r in self.records:
                for k in r:
                    if k not in seen:
                        seen.add(k)
                        fieldnames.append(k)
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.records)
        else:
            csv_path.write_text("", encoding="utf-8")

        return json_path, csv_path


def stats_to_dict(stats: StepStats) -> dict[str, Any]:
    return asdict(stats)

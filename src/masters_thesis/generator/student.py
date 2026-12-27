"""High-level entry point for generating student trajectories."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

from masters_thesis.generator.core.adapter import _to_text, _write_train_csv
from masters_thesis.generator.core.catalog import World, load_world
from masters_thesis.generator.core.generate import (
    _generate,
    _generate_one,
    _generate_tokenized,
)
from masters_thesis.generator.core.models import Trajectory
from masters_thesis.generator.core.tokenized import (
    _to_tokenized_text,
    _token_vocabulary,
    _write_tokenized_csv,
)


class StudentGenerator:
    """Generator with one loaded ``World`` shared by all its operations."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.world: World = load_world(config_dir)

    def generate(self, n: int, *, seed: int) -> list[Trajectory]:
        """Return ``n`` full trajectories."""

        return _generate(n, seed, self.world)

    def generate_one(
        self,
        student_id: int,
        rng: random.Random,
        *,
        situation_type: int | None = None,
        direction_id: str | None = None,
    ) -> Trajectory:
        """Build one trajectory, optionally fixing the situation type or direction."""

        return _generate_one(
            student_id,
            rng,
            self.world,
            situation_type=situation_type,
            direction_id=direction_id,
        )

    def generate_tokenized(self, n: int, *, seed: int) -> list[str]:
        """Return ``n`` tokenized event streams per rule 3*."""

        return _generate_tokenized(n, seed, self.world)

    def token_vocabulary(self) -> list[str]:
        """Return every special token the loaded catalog can emit."""

        return _token_vocabulary(self.world)

    def to_text(self, trajectory: Trajectory) -> str:
        """Render a trajectory in the compact text grammar."""

        return _to_text(trajectory, self.world)

    def to_tokenized_text(self, trajectory: Trajectory) -> str:
        """Render a trajectory as a tokenized event stream."""

        return _to_tokenized_text(trajectory, self.world)

    def write_train_csv(
        self, items: Sequence[Trajectory | str], path: Path
    ) -> None:
        """Write ``student_id,text`` in UTF-8."""

        _write_train_csv(items, path, self.world)

    def write_tokenized_csv(
        self, items: Sequence[Trajectory | str], path: Path
    ) -> None:
        """Write tokenized ``student_id,text`` in UTF-8."""

        _write_tokenized_csv(items, path, self.world)

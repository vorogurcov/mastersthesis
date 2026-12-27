"""Sample situation types and build full student trajectories."""

from __future__ import annotations

import random
from pathlib import Path

from masters_thesis.generator.ability import sample_covariates
from masters_thesis.generator.build import Builder
from masters_thesis.generator.catalog import World, load_world
from masters_thesis.generator.models import SITUATION_TYPES, Trajectory
from masters_thesis.generator.tokenized import to_tokenized_text


def generate(n: int, *, seed: int, config_dir: Path | None = None) -> list[Trajectory]:
    """Return ``n`` full trajectories. ``student_id`` runs from 1 through ``n``."""

    _check_count(n)
    world = load_world(config_dir)
    return _generate_trajectories(n, seed, world)


def generate_tokenized(
    n: int, *, seed: int, config_dir: Path | None = None
) -> list[str]:
    """Return ``n`` tokenized event streams per rule 3*.

    The trajectories are drawn with the same random sequence as
    :func:`generate`; only their textual representation differs.
    """

    _check_count(n)
    world = load_world(config_dir)
    return [
        to_tokenized_text(trajectory, world)
        for trajectory in _generate_trajectories(n, seed, world)
    ]


def _check_count(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int")
    if n < 0:
        raise ValueError("n must be non-negative")


def _generate_trajectories(n: int, seed: int, world: World) -> list[Trajectory]:
    rng = random.Random(seed)
    return [generate_one(student_id, rng, world) for student_id in range(1, n + 1)]


def generate_one(
    student_id: int,
    rng: random.Random,
    world: World,
    *,
    situation_type: int | None = None,
    direction_id: str | None = None,
) -> Trajectory:
    """Build one trajectory, optionally fixing the situation type or direction."""

    if situation_type is None:
        situation_type = _sample_type(rng, world)
    elif situation_type not in world.settings.bands:
        raise ValueError(f"unknown situation type {situation_type}")
    if direction_id is None:
        direction_id = rng.choice(world.catalog.direction_order)
    elif direction_id not in world.catalog.directions:
        raise ValueError(f"unknown direction {direction_id}")
    covariates = sample_covariates(rng, world, situation_type, direction_id)
    return Builder(world, rng, student_id, situation_type, direction_id, covariates).build()


def _sample_type(rng: random.Random, world: World) -> int:
    weights = [world.settings.weights[situation] for situation in SITUATION_TYPES]
    return rng.choices(SITUATION_TYPES, weights=weights, k=1)[0]

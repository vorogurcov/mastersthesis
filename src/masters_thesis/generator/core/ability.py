"""Hidden ability from enrollment covariates, and semester picks driven by it."""

from __future__ import annotations

import random
from dataclasses import dataclass

from masters_thesis.generator.core.catalog import Settings, World


@dataclass(frozen=True, slots=True)
class Covariates:
    sex: str
    age: int
    region_id: str
    ege: tuple[tuple[str, int], ...]
    cohort_year: int
    group_index: int
    ability: float


def ability_value(
    *,
    russian: float,
    russian_profile: bool,
    other_squares: tuple[float, ...],
    age: int,
    smallness: float,
    settings: Settings,
    noise: float,
) -> float:
    """Ability rises with exam scores and with how small the home city is.

    ``russian`` and each other EGE score are fractions of 100. Gender is not an input.
    """

    russian_coef = settings.russian_profile_coef if russian_profile else settings.russian_coef
    value = russian_coef * russian
    value += settings.other_subject_coef * sum(other_squares)
    value -= settings.age_coef * (age - 17)
    value += settings.region_coef * smallness
    value += noise
    return value


def norm_in(ability: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return min(1.0, max(0.0, (ability - low) / (high - low)))


def lerp(at_low: float, at_high: float, norm: float) -> float:
    return at_low + (at_high - at_low) * norm


def pick_semester(
    ability: float,
    band: tuple[float, float],
    earliest: int,
    latest: int,
    *,
    higher_earlier: bool,
) -> int:
    """Map ability onto an inclusive semester index inside the allowed window."""

    norm = norm_in(ability, band[0], band[1])
    if higher_earlier:
        value = latest - norm * (latest - earliest)
    else:
        value = earliest + norm * (latest - earliest)
    semester = int(round(value))
    return min(latest, max(earliest, semester))


def sample_covariates(
    rng: random.Random,
    world: World,
    situation_type: int,
    direction_id: str,
) -> Covariates:
    settings = world.settings
    catalog = world.catalog
    direction = catalog.directions[direction_id]
    low, high = settings.bands[situation_type]
    for _ in range(settings.max_ability_resamples):
        age = rng.randint(settings.age_min, settings.age_max)
        sex = rng.choice(("m", "f"))
        region_id = rng.choice(catalog.region_order)
        ege = tuple(
            (item.subject_id, rng.randint(settings.ege_min, settings.ege_max))
            for item in direction.ege
        )
        cohort_year = rng.randint(settings.cohort_min, settings.cohort_max)
        group_index = rng.randrange(settings.groups_per_direction)
        noise = rng.gauss(0.0, settings.ability_noise_sigma)
        ability = _ability_from_draw(
            direction_ege=direction.ege,
            ege=ege,
            age=age,
            smallness=catalog.regions[region_id].smallness,
            settings=settings,
            noise=noise,
        )
        if low <= ability <= high:
            return Covariates(
                sex=sex,
                age=age,
                region_id=region_id,
                ege=ege,
                cohort_year=cohort_year,
                group_index=group_index,
                ability=ability,
            )
    raise RuntimeError(
        f"ability band [{low}, {high}] for situation {situation_type} "
        f"on {direction_id} was not reached in {settings.max_ability_resamples} draws"
    )


def _ability_from_draw(
    *,
    direction_ege,
    ege: tuple[tuple[str, int], ...],
    age: int,
    smallness: float,
    settings: Settings,
    noise: float,
) -> float:
    scores = dict(ege)
    profile_by_subject = {item.subject_id: item.profile for item in direction_ege}
    russian = scores["russian"] / 100
    squares = tuple(
        (score / 100) ** 2 for subject_id, score in ege if subject_id != "russian"
    )
    return ability_value(
        russian=russian,
        russian_profile=profile_by_subject["russian"],
        other_squares=squares,
        age=age,
        smallness=smallness,
        settings=settings,
        noise=noise,
    )

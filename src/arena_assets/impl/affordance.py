"""Affordances of object annotations, structured by arena_simulation_setup.utils.affordance only when an annotation has any."""

from __future__ import annotations

import typing
from collections.abc import Iterable, Mapping

if typing.TYPE_CHECKING:
    from arena_simulation_setup.utils.affordance import Affordances
else:
    Affordances = typing.Any


def structure_affordances(value: Affordances | Mapping[str, Iterable[typing.Any] | None] | None) -> Affordances:
    """The affordances record of an annotation, an empty block standing in as a falsy dict where arena_simulation_setup is absent."""
    try:
        from arena_simulation_setup.utils.affordance import structure_affordances as structure
    except ModuleNotFoundError as e:
        if e.name != "arena_simulation_setup" or value:
            raise
        return typing.cast("Affordances", {})
    return structure(value)


def unstructure_affordances(affordances: Affordances) -> dict[str, list[dict[str, object]]]:
    """The affordances block of a built annotation, circles written as their 24-gons."""
    if not affordances:
        return {}
    import attrs
    from arena_simulation_setup.utils.affordance import unstructure_affordances as unstructure

    return unstructure(attrs.evolve(affordances, place=[volume.expanded() for volume in affordances.place]))

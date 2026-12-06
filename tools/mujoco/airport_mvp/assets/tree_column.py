"""A tree column (开花柱), as Xiang'an's (photo 172): a white trunk forking
into branches that rise to meet what it holds up.

Local frame (assets/kit.py): origin at the trunk's foot, z up; a branch's
tip is given as its offset from the trunk in x and y.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hall import Hall

from assets.kit import Builder, Pose

WHITE = "0.93 0.93 0.92 1"


@dataclass(frozen=True)
class TreeColumn:
    """A tree column's dimensions. Defaults are Xiang'an T1's, its branches
    reaching along local x either way and in along +y."""

    trunk_radius: float = 0.55
    branch_radius: float = 0.32
    fork_z: float = 5.0  # the branches open just under the gunwale (photo 172)
    branch_tips: tuple[tuple[float, float], ...] = (
        (-6.5, 2.5),
        (6.5, 2.5),
        (-2.5, 6.5),
        (2.5, 6.5),
    )

    def mirrored(self) -> TreeColumn:
        """The same column with its branches reaching along -y instead."""
        return TreeColumn(
            self.trunk_radius,
            self.branch_radius,
            self.fork_z,
            tuple((dx, -dy) for dx, dy in self.branch_tips),
        )


def tree_column(
    hall: Hall,
    name: str,
    at: Pose,
    spec: TreeColumn,
    tip_z: Callable[[float, float], float],
    look: tuple[str, str | None] = ("plaster", WHITE),
) -> None:
    """The trunk, named name, and its branches name_branch_<b>, in the
    order of spec.branch_tips; the branch to offset (dx, dy) ends at
    tip_z(dx, dy), the underside of what it carries there."""
    kit = Builder(hall, name, at)
    kit.cylinder("", 0.0, 0.0, spec.trunk_radius, spec.fork_z, look, cls="column")
    for b, (dx, dy) in enumerate(spec.branch_tips):
        kit.strut(
            f"branch_{b}",
            (0.0, 0.0, spec.fork_z - 0.3),
            (dx, dy, tip_z(dx, dy)),
            spec.branch_radius,
            look,
            cls="column",
        )

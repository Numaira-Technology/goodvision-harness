"""The asset kit: an element built once, in its own frame, placed anywhere.

An asset is a function that adds one instance of an element to a Hall
through a Builder: its parts' names, shapes, looks and semantic classes,
written in the asset's local frame. The layout only says which asset, with
what dimensions and looks, at which Pose. So the same island, column or
lift serves Xiang'an and every generated hall, and a part's class is
declared where the part is made, never guessed from its name.

The local frame is the asset's own: it says where its origin is (an
island's landside end on its axis, a lift's front-left corner); x and y
turn with the pose's heading, z is up from the pose's height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from hall import DOWN, Hall

# A part's look: a material from materials.MATERIALS and its colour as
# "r g b a" (linear), or None for the material's own.
Look = tuple[str, "str | None"]


@dataclass(frozen=True)
class Pose:
    """Where an asset's local origin stands in the hall, and its heading:
    the angle from the hall's +x to the asset's local +x, counter-clockwise."""

    x: float
    y: float
    z: float = 0.0
    heading_deg: float = 0.0

    @classmethod
    def footprint(
        cls, centre: tuple[float, float], heading_deg: float, width: float, depth: float
    ) -> Pose:
        """The pose of a footprint's corner, for an asset whose origin is the
        front-left corner of a width x depth footprint centred on centre."""
        c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
        u, v = -width / 2, -depth / 2
        return cls(
            centre[0] + c * u - s * v, centre[1] + s * u + c * v, 0.0, heading_deg
        )

    def point(self, p) -> tuple[float, float, float]:
        """The hall point of local point p (x, y, z)."""
        x, y, z = p
        if not self.heading_deg:
            return (self.x + x, self.y + y, self.z + z)
        c = math.cos(math.radians(self.heading_deg))
        s = math.sin(math.radians(self.heading_deg))
        return (self.x + c * x - s * y, self.y + s * x + c * y, self.z + z)

    def direction(self, d) -> tuple[float, float, float]:
        """The hall direction of local direction d."""
        x, y, z = d
        c = math.cos(math.radians(self.heading_deg))
        s = math.sin(math.radians(self.heading_deg))
        return (c * x - s * y, s * x + c * y, z)


class Builder:
    """Adds one asset instance's parts to a hall: each part named
    prefix_part (the prefix alone for part "", the part alone for prefix
    ""), placed by the pose, with its look and semantic class."""

    def __init__(self, hall: Hall, prefix: str, pose: Pose | None = None) -> None:
        self.hall, self.prefix = hall, prefix
        self.pose = Pose(0.0, 0.0) if pose is None else pose

    def name(self, part: str) -> str:
        return "_".join(p for p in (self.prefix, part) if p)

    def box(
        self,
        part: str,
        centre,
        half,
        look: Look,
        *,
        cls: str,
        yaw_deg: float = 0.0,
        euler_deg: tuple[float, float, float] | None = None,
        screen: dict | None = None,
    ) -> None:
        heading = self.pose.heading_deg
        if euler_deg is not None and any(euler_deg):
            euler_deg = (euler_deg[0], euler_deg[1], euler_deg[2] + heading)
        self.hall.box(
            self.name(part),
            self.pose.point(centre),
            half,
            *look,
            cls=cls,
            yaw_deg=yaw_deg + heading if heading else yaw_deg,
            euler_deg=euler_deg,
            screen=screen,
        )

    def cylinder(
        self,
        part: str,
        x: float,
        y: float,
        radius: float,
        height: float,
        look: Look,
        *,
        cls: str,
        z0: float = 0.0,
    ) -> None:
        """An upright cylinder from z0 to z0 + height."""
        hx, hy, hz = self.pose.point((x, y, z0))
        self.hall.cylinder(
            self.name(part), hx, hy, radius, height, *look, cls=cls, z0=hz
        )

    def ellipsoid(
        self,
        part: str,
        centre,
        radii,
        look: Look,
        *,
        cls: str,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
    ) -> None:
        """Semi-axes radii along the local x, y and z, turned yaw_deg."""
        heading = self.pose.heading_deg
        self.hall.ellipsoid(
            self.name(part),
            self.pose.point(centre),
            radii,
            *look,
            yaw_deg + heading if heading else yaw_deg,
            cls=cls,
            pitch_deg=pitch_deg,
        )

    def strut(
        self, part: str, start, end, radius: float, look: Look, *, cls: str
    ) -> None:
        """A cylinder from start to end, at any angle."""
        self.hall.strut(
            self.name(part),
            self.pose.point(start),
            self.pose.point(end),
            radius,
            *look,
            cls=cls,
        )

    def downlight(
        self, pos, flux_lm: float, beam_half_angle_deg: float, aim=DOWN
    ) -> None:
        self.hall.downlight(
            self.pose.point(pos), flux_lm, beam_half_angle_deg, self.pose.direction(aim)
        )

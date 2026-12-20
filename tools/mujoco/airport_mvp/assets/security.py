"""A security checkpoint, as Xiang'an's domestic one (photo 173): a row of
e-gates under a welcome banner, X-ray machines behind, a screen beyond.

Local frame (assets/kit.py): origin at the middle of the e-gate line on the
floor; x along the line, +y the way passengers go. Parts keep the names
the layout has always given them (gate_<n>_l, xray_<n>, security_banner).
"""

from __future__ import annotations

from dataclasses import dataclass

from hall import Hall

from assets.kit import Builder, Pose

WHITE = "0.93 0.93 0.92 1"


@dataclass(frozen=True)
class SecurityCheckpoint:
    """The checkpoint's dimensions. Defaults are Xiang'an T1's (assumed)."""

    e_gates: int = 8
    gate_pitch: float = 3.0
    xray_xs: tuple[float, ...] = (-6.0, -2.0, 2.0, 6.0)
    xray_y: float = 4.0  # behind the gates
    screen_y: float = 7.0  # the screen closing the checkpoint off
    banner_z: float = 5.2
    banner_colour: str = "0.80 0.88 0.97 1"

    # The opening belongs to the building. Retain the original auto-sized
    # span for generic checkpoints without a recorded building envelope.
    bay_half_width: float | None = None
    gate_offset: float = 0.0
    detailed: bool = False

    @property
    def gate_centres(self) -> tuple[float, ...]:
        return tuple(
            (i - (self.e_gates - 1) / 2) * self.gate_pitch for i in range(self.e_gates)
        )

    @property
    def half_width(self) -> float:
        """Half the width it takes along the line, banner and screen."""
        if self.bay_half_width is not None:
            return self.bay_half_width
        return self.e_gates * self.gate_pitch / 2 + 2


def security_checkpoint(hall: Hall, at: Pose, spec: SecurityCheckpoint) -> None:
    kit = Builder(hall, "", at)
    centres = spec.gate_centres
    if not centres or spec.gate_pitch < 1.14 or centres[-1] + 0.57 > spec.half_width:
        raise ValueError("Gate cases overlap or exceed the checkpoint bay")
    if spec.gate_offset + 0.7 >= spec.screen_y - 0.2:
        raise ValueError("Gate row crosses the checkpoint stop")
    y = spec.gate_offset
    for n, x in enumerate(centres):
        for side, dx in (("l", -0.45), ("r", 0.45)):
            name = f"gate_{n}_{side}"
            case = ("steel", ".52 .55 .56 1") if spec.detailed else ("laminate", WHITE)
            kit.box(name, (x + dx, y, 0.5), (0.12, 0.7, 0.5), case, cls="security_gate")
            if spec.detailed:
                # Inferred finish. Keep the reader and plinth inside the
                # footprint of the recorded case on both sides of the lane.
                kit.box(
                    name + "_cap",
                    (x + dx, y, 1.025),
                    (0.119, 0.697, 0.025),
                    ("steel", ".084 .117 .137 1"),
                    cls="security_gate",
                )
        if spec.detailed:
            kit.box(
                f"gate_{n}_reader",
                (x - 0.45, y - 0.55, 1.493),
                (0.113, 0.052, 0.161),
                ("steel", ".054 .073 .083 1"),
                cls="security_gate",
            )
            kit.box(
                f"gate_{n}_face",
                (x - 0.45, y - 0.606, 1.493),
                (0.097, 0.004, 0.138),
                ("panel", ".119 .254 .291 1"),
                cls="security_gate",
            )
        kit.box(
            f"gate_{n}_top",
            (x - 0.45, y - 0.55, 1.35),
            (0.04, 0.04, 0.35),
            ("steel", None),
            cls="security_gate",
        )
    width = spec.half_width
    kit.box(
        "security_banner",
        (0, 0.5, spec.banner_z),
        (width, 0.08, 1.2),
        ("led_screen", spec.banner_colour),
        screen={"content": "banner", "width_m": 2 * width, "height_m": 2.4},
        cls="led_screen",
    )
    for n, x in enumerate(spec.xray_xs):
        kit.box(f"xray_{n}", (x, spec.xray_y, 0.65), (0.55, 2.2, 0.65),
                ("machine", None), cls="xray_machine")  # fmt: skip
    kit.box(
        "security_screen",
        (0, spec.screen_y, 2.0),
        (width, 0.2, 2.0),
        ("wall", "0.92 0.92 0.92 1"),
        cls="partition",
    )

"""A free-standing wayfinding sign, as those before Xiang'an's islands
(photo 284): a black board on two steel posts, its face a display that
screen_content draws the island's letter and pictograms on.

Local frame (assets/kit.py): origin on the floor under the board's middle;
x along the board, the face toward -y, z up.
"""

from __future__ import annotations

from dataclasses import dataclass

from hall import Hall

from assets.kit import Builder, Pose

SIGN_BLACK = "0.10 0.11 0.12 1"


@dataclass(frozen=True)
class WayfindingSign:
    """A sign's dimensions. Defaults are Xiang'an T1's."""

    width: float = 4.0
    height: float = 1.8
    bottom: float = 2.4  # the board's lower edge above the floor
    posts_at: float = 0.42  # either side of the middle, in widths


def wayfinding_sign(
    hall: Hall, k: int, at: Pose, spec: WayfindingSign, label: str
) -> None:
    """Sign k, as parts wayfinding_<k>, wayfinding_icon_<k> (the face) and
    wayfinding_post_<k>_<j>."""
    kit = Builder(hall, "", at)
    w, h = spec.width, spec.height
    z = spec.bottom + h / 2
    black = ("sign", SIGN_BLACK)
    kit.box(f"wayfinding_{k}", (0.0, 0.0, z), (w / 2, 0.06, h / 2), black, cls="sign")
    kit.box(
        f"wayfinding_icon_{k}",
        (0.0, -0.07, z),
        (w / 2, 0.01, h / 2),
        ("display", SIGN_BLACK),
        screen={"content": "sign", "label": label, "width_m": w, "height_m": h},
        cls="sign",
    )
    for j, dx in enumerate((-spec.posts_at, spec.posts_at)):
        kit.cylinder(f"wayfinding_post_{k}_{j}", dx * w, 0.1, 0.06, spec.bottom + h,
                     ("steel", None), cls="sign")  # fmt: skip

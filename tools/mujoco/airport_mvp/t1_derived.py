"""Geometry that follows from T1's recorded parts, for layout_bridge.

Every function finds its anchors by part name and returns nothing when they
are absent, so an older recording or another hall passes through unchanged.
"""

from __future__ import annotations

import court_portal
import gallery_court
import roof_liner
import t1_profile
import timber_court


def contacts(by_name):
    """Collision boxes with no prim of their own.

    Yields (name, recorded parent, centre, full dimensions). A contact with
    one reports the parent's instance ID.
    """
    portal = court_portal.portal(by_name)
    if portal:
        for index, (pos, dims) in enumerate(portal["contacts"]):
            yield f"court_return_{index}", "security_screen", pos, dims


def web(by_name, meta):
    """Join the timber bands in place; return the viewer's extra entries."""
    for key, joint in timber_court.band_joints(by_name).items():
        by_name[key]["join_y"] = joint
    return {
        "exterior": {
            key: meta[f"goodvision:t1:{key}"]
            for key in t1_profile.SURFACE_KEYS
            if f"goodvision:t1:{key}" in meta
        },
        "apron_liner": roof_liner.apron(by_name),
        "bridge_soffit": gallery_court.soffit(),
        "court_portal": court_portal.portal(by_name),
        "court_returns": timber_court.returns(by_name),
    }

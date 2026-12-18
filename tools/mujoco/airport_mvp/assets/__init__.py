"""The asset library: the elements a hall is built from, each built once in
its own frame (kit.py) and placed by a layout recipe (layouts/)."""

from assets.arcade import arcade
from assets.boat import DragonBoat, dragon_boat
from assets.checkin import CheckinIsland, IslandLooks, Pod, Ring, checkin_island
from assets.dock_wall import Boulders, DockWall, boulders, dock_wall, ledge_plants
from assets.exhibition import (
    GALLERY_INSET_M,
    entrance_board,
    exhibition_gallery,
    gallery_return,
)
from assets.kit import Builder, Look, Pose
from assets.lift import Door, glass_lift, glass_shaft
from assets.lightwell import lightwell
from assets.pavilion import Pavilion, pavilion, swept_parapet
from assets.security import SecurityCheckpoint, security_checkpoint
from assets.signage import WayfindingSign, wayfinding_sign
from assets.skylight import Oar, OarSkylight, oar_skylights
from assets.tree_column import TreeColumn, tree_column

__all__ = [
    "GALLERY_INSET_M",
    "Boulders",
    "Builder",
    "CheckinIsland",
    "DockWall",
    "Door",
    "DragonBoat",
    "IslandLooks",
    "Look",
    "Oar",
    "OarSkylight",
    "Pavilion",
    "Pod",
    "Pose",
    "Ring",
    "SecurityCheckpoint",
    "TreeColumn",
    "WayfindingSign",
    "arcade",
    "boulders",
    "checkin_island",
    "dock_wall",
    "dragon_boat",
    "entrance_board",
    "exhibition_gallery",
    "gallery_return",
    "glass_lift",
    "glass_shaft",
    "ledge_plants",
    "lightwell",
    "oar_skylights",
    "pavilion",
    "security_checkpoint",
    "swept_parapet",
    "tree_column",
    "wayfinding_sign",
]

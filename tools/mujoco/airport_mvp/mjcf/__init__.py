"""MuJoCo as an observer of the world recording (mjcf.compile).

filament: Filament's measured units and options; looks: materials and the
light Filament cannot draw; geometry: geoms and batching; lights; bodies:
people; compile: the MJCF; player: posing per frame.
"""

from .compile import CAMERA_BODY, CAMERA_NAME, compile_mjcf, load
from .player import Player

__all__ = ["CAMERA_BODY", "CAMERA_NAME", "Player", "compile_mjcf", "load"]

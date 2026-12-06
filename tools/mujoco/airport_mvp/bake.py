"""Indirect light, baked into the world by ray casting.

The renderer (render_route, Filament) lights each surface straight from the
luminaires and the sun, with the sun's shadows, but not from the sky or from
one another: its image light is unshadowed and the same everywhere. Here
each layout part gathers what it misses, as illuminance in lux:

- daylight from the sky, through the glazing;
- light reflected off every other surface, over BOUNCES bounces, starting
  from the luminaires' and the sun's direct light.

A part keeps one value (GoodvisionBakedLightAPI), the mean over points on
the faces a camera on the floor sees; the floor keeps its mean, for the
image light. world_mjcf turns the rest into a glow on each part.

Radiometry is photometric and grey: albedo and emission are their luminance
(Rec. 709 weights), surfaces Lambertian, the sky uniform (L = E / pi).
"""

from __future__ import annotations

import math

import materials
import numpy as np
import screen_content
import warp as wp
import world
import world_mjcf
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

wp.config.quiet = True

RAYS = 64  # per sample, cosine-weighted over the hemisphere
SAMPLES = 6  # points per part
BOUNCES = 3
FLOOR_CELL_M = 2.0
# A camera on the floor sees the undersides and sides of what is above
# SEEN_FROM_BELOW_M, not its tops (a ceiling's top faces the glazing).
SEEN_FROM_BELOW_M = 3.0
# Rays from a point buried in another part end within this: not a face.
BURIED_M = 0.02
GROUND_ALBEDO = 0.2  # paving outside the glazing (assumed, typical)
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709


@wp.kernel
def _cast(
    mesh: wp.uint64,
    origins: wp.array(dtype=wp.vec3),
    dirs: wp.array(dtype=wp.vec3),
    face: wp.array(dtype=wp.int32),
    dist: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, origins[i], dirs[i], 1.0e4)
    if q.result:
        face[i] = q.face
        dist[i] = q.t
    else:
        face[i] = -1
        dist[i] = 1.0e9


class Scene:
    """The layout's opaque parts as one triangle mesh, and what each is."""

    def __init__(self, stage: Usd.Stage) -> None:
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        self.prims, points, normals, faces, owner = [], [], [], [], []
        self.albedo, self.glow, self.floor = [], [], []
        offset = 0
        for prim in stage.GetPrimAtPath("/World/Layout").GetChildren():
            albedo, opacity, glow = _surface(prim)
            if opacity < 1:  # glass: light goes through
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            p, n, f = world_mjcf.world_surface(prim, matrix)
            self.prims.append(prim)
            self.albedo.append(albedo)
            self.glow.append(glow)
            self.floor.append(world.semantic_class(prim) == "floor")
            points.append(p)
            normals.append(n)
            faces.append(f + offset)
            owner.append(np.full(len(f), len(self.prims) - 1))
            offset += len(p)
        self.points = np.concatenate(points).astype(np.float32)
        self.normals = np.concatenate(normals)
        self.faces = np.concatenate(faces).astype(np.int32)
        self.owner = np.concatenate(owner)
        self.albedo, self.glow = np.array(self.albedo), np.array(self.glow)
        # The hall's floor, the largest: the others (a mezzanine) are parts.
        ends = np.cumsum(np.bincount(self.owner, minlength=len(self.prims)))
        extent = [
            np.ptp(self.points[ends[k - 1] if k else 0 : ends[k], :2], axis=0).prod()
            if is_floor
            else 0.0
            for k, is_floor in enumerate(self.floor)
        ]
        self.ground = int(np.argmax(extent))
        self.floor = np.arange(len(self.prims)) == self.ground
        self.mesh = wp.Mesh(
            points=wp.array(self.points, dtype=wp.vec3),
            indices=wp.array(self.faces.ravel(), dtype=wp.int32),
        )

    def cast(self, origins: np.ndarray, dirs: np.ndarray):
        """(part hit or -1, distance) for each ray."""
        n = len(origins)
        face = wp.zeros(n, dtype=wp.int32)
        dist = wp.zeros(n, dtype=wp.float32)
        wp.launch(
            _cast,
            dim=n,
            inputs=[
                self.mesh.id,
                wp.array(origins.astype(np.float32), dtype=wp.vec3),
                wp.array(dirs.astype(np.float32), dtype=wp.vec3),
            ],
            outputs=[face, dist],
        )
        face, dist = face.numpy(), dist.numpy()
        return np.where(face >= 0, self.owner[np.maximum(face, 0)], -1), dist


def _surface(prim: Usd.Prim) -> tuple[float, float, float]:
    """Albedo, opacity and emitted luminance (cd/m2) of a part's look."""
    look, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    shader = UsdShade.Shader(look.GetPrim().GetChild("Surface"))
    colour = world_mjcf._input(shader, "diffuseColor", Gf.Vec3f(0.5))
    if isinstance(colour, UsdShade.ConnectionSourceInfo):  # a texture
        texture = UsdShade.Shader(colour.source.GetPrim())
        colour = screen_content.mean_linear(world_mjcf._texture_file(look, texture))
    albedo = float(np.dot(LUMINANCE, list(colour)))
    opacity = float(world_mjcf._input(shader, "opacity", 1.0))
    emissive = world_mjcf._input(shader, "emissiveColor", None)
    glow = 0.0
    if isinstance(emissive, UsdShade.ConnectionSourceInfo):  # a screen
        picture = UsdShade.Shader(emissive.source.GetPrim())
        scale = picture.GetInput("scale").Get()[0]
        mean = screen_content.mean_linear(world_mjcf._texture_file(look, picture))
        glow = float(np.dot(LUMINANCE, mean)) * scale * world_mjcf.LUMINOUS_EFFICACY
    elif emissive is not None:
        glow = float(np.dot(LUMINANCE, list(emissive))) * world_mjcf.LUMINOUS_EFFICACY
    return albedo, opacity, glow


def _samples(scene: Scene, rng: np.random.Generator):
    """Points (and their normals) on each part's seen faces, and the floor
    as a grid of cells: (points, normals, part of each, floor cell index
    or -1, the floor grid's shape and origin)."""
    pts, nrm, part = [], [], []
    tri = scene.points[scene.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    normal /= np.maximum(2 * area, 1e-12)[:, None]
    # Outward as the surface's own normals say, whatever the winding.
    outward = scene.normals[scene.faces].sum(axis=1)
    normal *= np.where(np.einsum("ij,ij->i", normal, outward) < 0, -1.0, 1.0)[:, None]
    centre_z = tri[:, :, 2].mean(axis=1)
    # A part's triangles are contiguous (Scene), so slice them.
    ends = np.cumsum(np.bincount(scene.owner, minlength=len(scene.prims)))
    for k in range(len(scene.prims)):
        if k == scene.ground:
            continue
        mine = np.arange(ends[k - 1] if k else 0, ends[k])
        z = centre_z[mine].mean()
        seen = mine[~((normal[mine, 2] > 0.5) & (z > SEEN_FROM_BELOW_M))]
        weights = area[seen]
        if len(seen) == 0 or weights.sum() <= 0:
            continue
        pick = rng.choice(seen, SAMPLES, p=weights / weights.sum())
        a, b = rng.random(SAMPLES), rng.random(SAMPLES)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        t = tri[pick]
        pts.append(
            t[:, 0]
            + a[:, None] * (t[:, 1] - t[:, 0])
            + b[:, None] * (t[:, 2] - t[:, 0])
        )
        nrm.append(normal[pick])
        part.append(np.full(SAMPLES, k))
    # The floor: a grid of cells over its top.
    floor = scene.points[scene.faces[scene.owner == scene.ground]]
    lo, hi = floor.reshape(-1, 3).min(axis=0), floor.reshape(-1, 3).max(axis=0)
    nx = max(1, math.ceil((hi[0] - lo[0]) / FLOOR_CELL_M))
    ny = max(1, math.ceil((hi[1] - lo[1]) / FLOOR_CELL_M))
    gx, gy = np.meshgrid(
        lo[0] + (np.arange(nx) + 0.5) * FLOOR_CELL_M,
        lo[1] + (np.arange(ny) + 0.5) * FLOOR_CELL_M,
        indexing="ij",
    )
    cells = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, hi[2])])
    n_parts = sum(len(p) for p in pts)
    points = np.concatenate([*pts, cells])
    normals = np.concatenate([*nrm, np.tile([0.0, 0.0, 1.0], (len(cells), 1))])
    parts = np.concatenate([*part, np.full(len(cells), -1)])
    cell = np.concatenate([np.full(n_parts, -1), np.arange(len(cells))])
    return points, normals, parts, cell, (nx, ny), lo


def _hemisphere(normals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """RAYS cosine-weighted directions about each normal: (points, RAYS, 3)."""
    u = (np.arange(RAYS) + rng.random((len(normals), RAYS))) / RAYS  # stratified
    phi = 2 * np.pi * rng.random((len(normals), RAYS))
    r = np.sqrt(u)
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u)], axis=-1)
    helper = np.where(np.abs(normals[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    tx = np.cross(helper, normals)
    tx /= np.linalg.norm(tx, axis=1, keepdims=True)
    ty = np.cross(normals, tx)
    return (
        local[..., 0:1] * tx[:, None]
        + local[..., 1:2] * ty[:, None]
        + local[..., 2:3] * normals[:, None]
    )


def _lights(stage: Usd.Stage):
    """(sun lux, direction toward the sun, sky lux, luminaires as arrays of
    position, aim, cos of the cone's half angle, candela)."""
    sun_lux, to_sun, sky_lux, spots = 0.0, np.array([0, 0, 1.0]), 0.0, []
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        value = prim.GetAttribute("goodvision:photometric:intensity").Get()
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        aim = np.array(matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized())
        if prim.IsA(UsdLux.DistantLight):
            sun_lux, to_sun = value, -aim
        elif prim.IsA(UsdLux.DomeLight):
            sky_lux = value
        elif prim.IsA(UsdLux.SphereLight):
            cone = UsdLux.ShapingAPI(prim).GetShapingConeAngleAttr().Get()
            spots.append(
                (
                    *matrix.ExtractTranslation(),
                    *aim,
                    math.cos(math.radians(cone)),
                    value,
                )
            )
    spots = np.array(spots).reshape(-1, 8)
    return sun_lux, to_sun, sky_lux, spots


def _luminaires(
    points: np.ndarray, normals: np.ndarray, spots: np.ndarray
) -> np.ndarray:
    """Direct illuminance from the spots, unshadowed as the renderer draws it."""
    out = np.zeros(len(points))
    for i in range(0, len(points), 2048):
        p, n = points[i : i + 2048, None], normals[i : i + 2048, None]
        d = spots[None, :, 0:3] - p  # to the light
        dist = np.linalg.norm(d, axis=2)
        d = d / dist[..., None]
        facing = np.einsum("pkc,pkc->pk", d, np.broadcast_to(n, d.shape))
        in_beam = -np.einsum("pkc,kc->pk", d, spots[:, 3:6]) >= spots[None, :, 6]
        lux = spots[None, :, 7] * np.maximum(facing, 0) / dist**2
        out[i : i + 2048] = np.where(in_beam, lux, 0).sum(axis=1)
    return out


def bake(stage: Usd.Stage, seed: int = 0) -> dict[str, float]:
    """Each layout part's indirect illuminance in lux, by prim path; set as
    goodvision:light:indirect on the parts too."""
    rng = np.random.default_rng(seed)
    scene = Scene(stage)
    points, normals, parts, cell, (nx, ny), lo = _samples(scene, rng)
    sun_lux, to_sun, sky_lux, spots = _lights(stage)
    tau = materials.GLAZING_TRANSMITTANCE
    origins = points + normals * 0.01

    # Direct light where each sample is.
    direct = _luminaires(points, normals, spots)
    facing_sun = normals @ to_sun
    hit, _ = scene.cast(origins, np.broadcast_to(to_sun, points.shape).copy())
    direct += np.where((hit < 0) & (facing_sun > 0), sun_lux * tau * facing_sun, 0.0)

    # What each sample's rays see: a part, a floor cell, the sky or the ground.
    dirs = _hemisphere(normals, rng)
    flat = dirs.reshape(-1, 3)
    seen, dist = scene.cast(np.repeat(origins, RAYS, axis=0), flat)
    seen, dist = seen.reshape(-1, RAYS), dist.reshape(-1, RAYS)
    hit_xy = (np.repeat(origins, RAYS, axis=0) + flat * dist.reshape(-1, 1))[:, :2]
    ix = np.clip(((hit_xy[:, 0] - lo[0]) / FLOOR_CELL_M).astype(int), 0, nx - 1)
    iy = np.clip(((hit_xy[:, 1] - lo[1]) / FLOOR_CELL_M).astype(int), 0, ny - 1)
    on_floor = (seen >= 0) & scene.floor[np.maximum(seen, 0)]
    floor_cell = np.where(on_floor, (ix * ny + iy).reshape(-1, RAYS), -1)
    up = dirs[..., 2] > 0
    sky = tau * sky_lux / math.pi
    ground = tau * GROUND_ALBEDO * (sun_lux * max(to_sun[2], 0) + sky_lux) / math.pi
    escaped = np.where(up, sky, ground)
    # Rays from a point buried in another part end at once; from an outer
    # face (a wall's outside, a canopy's top) most leave for the open sky.
    buried = (dist < BURIED_M).mean(axis=1) > 0.5
    buried |= ((seen < 0).mean(axis=1) > 0.5) & (cell < 0)

    # Bounce: radiance of parts and floor cells from what reaches them.
    floor_albedo = scene.albedo[scene.floor].mean()
    is_cell = cell >= 0
    indirect = np.zeros(len(points))
    for _ in range(BOUNCES):
        total = direct + indirect
        part_lux = _mean_by(
            parts[~is_cell & ~buried], total[~is_cell & ~buried], len(scene.prims)
        )
        cell_lux = np.zeros(nx * ny)
        cell_lux[cell[is_cell]] = total[is_cell]
        part_radiance = scene.albedo * part_lux / math.pi + scene.glow
        cell_radiance = floor_albedo * cell_lux / math.pi
        radiance = np.where(
            seen < 0,
            escaped,
            np.where(
                floor_cell >= 0,
                cell_radiance[np.maximum(floor_cell, 0)],
                part_radiance[np.maximum(seen, 0)],
            ),
        )
        indirect = math.pi * radiance.mean(axis=1)

    keep = ~is_cell & ~buried
    lux = _mean_by(parts[keep], indirect[keep], len(scene.prims), fill=np.nan)
    floor_mean = float(indirect[is_cell].mean())
    out = {}
    for k, prim in enumerate(scene.prims):
        value = floor_mean if scene.floor[k] else lux[k]
        if np.isnan(value):
            continue
        prim.ApplyAPI("GoodvisionBakedLightAPI")
        prim.GetAttribute("goodvision:light:indirect").Set(float(value))
        out[str(prim.GetPath())] = float(value)
    return out


def _mean_by(index: np.ndarray, values: np.ndarray, n: int, fill: float = 0.0):
    total = np.bincount(index, values, minlength=n)
    count = np.bincount(index, minlength=n)
    return np.where(count > 0, total / np.maximum(count, 1), fill)

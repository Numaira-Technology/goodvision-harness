"""Blender Cycles as an observer of the world recording: path-traced stills.

Runs inside Blender (fetch_blender.py downloads a pinned build):

    BLENDER=$(python tools/mujoco/airport_mvp/fetch_blender.py)
    "$BLENDER" -b --factory-startup -P tools/mujoco/airport_mvp/world_blender.py -- \\
        outputs/mujoco/terminal-7/world.usdc --out outputs/mujoco/terminal-7/cycles \\
        --times 60 112.32

Blender's USD importer reads the geometry, UsdPreviewSurface materials,
cameras, lights, animated transforms and UsdSkel animation of W. This adapter
adds what the importer leaves out, reading W with Blender's own pxr:

- material bindings of primitive shapes (the importer binds only meshes);
- people's proxies, rigidly bound to one joint each: parented to that bone;
- photometric light units (goodvision:photometric) as Blender's watts;
- the camera's vertical field of view and the 50 Hz time codes.

Render settings (Cycles on the GPU, samples, denoising, AgX, exposure and
white balance) are this observer's choices, not facts about the world.
Standard library and Blender only: world.py needs usd-core 26.11, Blender
bundles its own USD.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import bpy
from pxr import Usd, UsdGeom, UsdShade, UsdSkel

# A watt of light at 555 nm is 683 lumens; Blender's light units are watts.
LUMENS_PER_WATT = 683.0
# Auto exposure, as a camera's AE does: the mean of the gamma-encoded image,
# with highlights clipped as a sensor clips them, is brought to mid-scale.
# Clipping keeps a blown-out skylight from dimming the whole frame, as a
# log-average (and Reinhard's key estimate) let it.
AE_TARGET = 0.5  # mean encoded brightness, about 128/255
# Auto white balance, as a phone's: the grey-world estimate of the scene's
# light from the metering render, its brightest 5% (sky, screens) left out,
# taken to a correlated colour temperature (McCamy) and set as the view's
# white point, so the photos it is compared with and the renders agree.
AWB_HIGHLIGHTS = 0.05
# Made things have no knife edges: counters, panels and walls are rounded or
# chamfered by a centimetre or two, which catches a highlight along every
# edge. The world records sharp boxes, so Cycles rounds their shading
# (a Bevel node into every material's normal that has none).
BEVEL_M = 0.015
BEVEL_SAMPLES = 4
AWB_RANGE_K = (2000.0, 12000.0)
METERING_SIZE = (160, 90)
METERING_SAMPLES = 16


def _object_paths() -> dict[str, bpy.types.Object]:
    """USD prim path of every imported object, from its name and parents.

    Blender suffixes repeated names (.001); prim names are unique among
    siblings, so the parent chain without suffixes is the prim path.
    """
    paths = {}
    for obj in bpy.data.objects:
        names = []
        node = obj
        while node is not None:
            names.append(re.sub(r"\.\d{3}$", "", node.name))
            node = node.parent
        paths["/" + "/".join(reversed(names))] = obj
    return paths


def _bind_materials(stage: Usd.Stage, objects: dict) -> int:
    bound = 0
    for path, obj in objects.items():
        if obj.type != "MESH" or obj.material_slots:
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"{obj.name}: no prim at {path}; object naming changed")
        look, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not look:
            continue
        material = bpy.data.materials.get(look.GetPrim().GetName())
        if material is None:
            raise ValueError(f"{path}: material {look.GetPath()} was not imported")
        obj.data.materials.append(material)
        bound += 1
    return bound


def _apply_opacity(stage: Usd.Stage) -> dict[str, float]:
    """Blender's USD importer drops UsdPreviewSurface's opacity, so glass
    imported opaque: dark mirrors that let no daylight in. Set each
    material's Alpha from its shader's opacity; return name -> alpha."""
    applied = {}
    for look in stage.GetPrimAtPath("/World/Looks").GetChildren():
        shader = UsdShade.Shader(look.GetChild("Surface"))
        opacity = shader.GetInput("opacity") if shader else None
        if not opacity or opacity.HasConnectedSource() or opacity.Get() >= 1:
            continue
        material = bpy.data.materials.get(look.GetName())
        if material is None:
            raise ValueError(f"{look.GetPath()} was not imported")
        principled = next(
            n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"
        )
        principled.inputs["Alpha"].default_value = opacity.Get()
        applied[look.GetName()] = round(float(opacity.Get()), 4)
    return applied


RELIEF_FEATURE_M = 0.25  # the noise's feature size for goodvision:relief_m


def _relief(stage: Usd.Stage) -> int:
    """Bump each material that records goodvision:relief_m with fractal
    noise of that height, in object space; return how many."""
    count = 0
    for look in stage.GetPrimAtPath("/World/Looks").GetChildren():
        relief = look.GetCustomDataByKey("goodvision:relief_m")
        if not relief:
            continue
        material = bpy.data.materials.get(look.GetName())
        if material is None:
            raise ValueError(f"{look.GetPath()} was not imported")
        tree = material.node_tree
        principled = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        coords = tree.nodes.new("ShaderNodeTexCoord")
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1.0 / RELIEF_FEATURE_M
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.6
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = float(relief)
        tree.links.new(coords.outputs["Object"], noise.inputs["Vector"])
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], principled.inputs["Normal"])
        count += 1
    return count


def _bevel_edges() -> int:
    """Round every material's edges in shading; returns how many."""
    rounded = 0
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        tree = material.node_tree
        for node in list(tree.nodes):
            if node.type != "BSDF_PRINCIPLED" or node.inputs["Normal"].is_linked:
                continue
            bevel = tree.nodes.new("ShaderNodeBevel")
            bevel.samples = BEVEL_SAMPLES
            bevel.inputs["Radius"].default_value = BEVEL_M
            tree.links.new(bevel.outputs["Normal"], node.inputs["Normal"])
            rounded += 1
    return rounded


def _parent_proxies(stage: Usd.Stage, objects: dict) -> int:
    """Parent each rigidly bound proxy to its joint's bone, keeping its place."""
    armatures = [o for o in objects.values() if o.type == "ARMATURE"]
    for armature in armatures:
        armature.data.pose_position = "REST"
    bpy.context.view_layer.update()
    parented = 0
    for path, obj in objects.items():
        prim = stage.GetPrimAtPath(path)
        if obj.type != "MESH" or not prim.HasAPI(UsdSkel.BindingAPI):
            continue
        indices = UsdSkel.BindingAPI(prim).GetJointIndicesPrimvar()
        if indices.GetInterpolation() != UsdGeom.Tokens.constant:
            continue  # skinned meshes are the importer's job
        skeleton = UsdSkel.BindingAPI(prim.GetParent()).GetSkeleton()
        joint = skeleton.GetJointsAttr().Get()[indices.Get()[0]]
        armature = objects[str(skeleton.GetPath())]
        world = obj.matrix_world.copy()
        obj.parent = armature
        obj.parent_type = "BONE"
        obj.parent_bone = joint.rsplit("/", 1)[-1]
        obj.matrix_world = world
        parented += 1
    for armature in armatures:
        armature.data.pose_position = "POSE"
    return parented


def _lights(stage: Usd.Stage, objects: dict) -> None:
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        intensity = prim.GetAttribute("goodvision:photometric:intensity").Get()
        unit = prim.GetAttribute("goodvision:photometric:unit").Get()
        if prim.GetTypeName() == "DomeLight":
            if unit != "lux":
                raise ValueError(f"{prim.GetPath()}: dome light in {unit}, not lux")
            # Uniform sky radiance L gives illuminance pi * L on a level floor.
            world = bpy.data.worlds.new("sky")
            if hasattr(world, "use_nodes") and bpy.app.version < (6, 0, 0):
                world.use_nodes = True  # always on from Blender 6
            background = world.node_tree.nodes["Background"]
            # A new world's background is 0.05 grey, which would dim the sky
            # twentyfold: make it white so Strength alone sets the radiance.
            background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            background.inputs["Strength"].default_value = intensity / (
                LUMENS_PER_WATT * math.pi
            )
            bpy.context.scene.world = world
            obj = objects.get(str(prim.GetPath()))
            if obj is not None:
                bpy.data.objects.remove(obj)
            continue
        light = objects[str(prim.GetPath())].data
        if prim.GetAttribute("inputs:enableColorTemperature").Get():
            light.use_temperature = True
            light.temperature = prim.GetAttribute("inputs:colorTemperature").Get()
            light.color = (1.0, 1.0, 1.0)
        if light.type == "SUN":
            if unit != "lux":
                raise ValueError(f"{prim.GetPath()}: sun in {unit}, not lux")
            light.energy = intensity / LUMENS_PER_WATT  # W/m2
        elif light.type in ("SPOT", "POINT"):
            if unit != "candela":
                raise ValueError(f"{prim.GetPath()}: spot in {unit}, not candela")
            # Blender rates spots as the point light of the same intensity.
            light.energy = intensity * 4 * math.pi / LUMENS_PER_WATT
            cone = prim.GetAttribute("inputs:shaping:cone:angle").Get()
            if cone is not None and light.type == "SPOT":
                light.spot_size = math.radians(2 * cone)
                light.spot_blend = 0.3
        else:
            raise ValueError(f"{prim.GetPath()}: no rule for a Blender {light.type}")


def _camera(stage: Usd.Stage, objects: dict, width: int, height: int) -> None:
    usd = UsdGeom.Camera(stage.GetPrimAtPath("/World/Robot/front"))
    obj = objects["/World/Robot/front"]
    camera = obj.data
    camera.sensor_fit = "VERTICAL"
    camera.sensor_height = usd.GetVerticalApertureAttr().Get()
    camera.lens = usd.GetFocalLengthAttr().Get()
    near, far = usd.GetClippingRangeAttr().Get()
    camera.clip_start, camera.clip_end = near, far
    scene = bpy.context.scene
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = width, height


def _fixed_view(view: list[float], hfov: float | None = None) -> None:
    """Look from (x, y, z) at heading and pitch in degrees, instead of the robot.

    Heading is from +x toward +y, pitch up from level; the lens is the
    robot camera's unless hfov, the horizontal field of view in degrees,
    gives a photograph's. For stills taken where a photograph was, to compare.
    """
    x, y, z, heading, pitch = view
    scene = bpy.context.scene
    robot = scene.camera
    camera = bpy.data.objects.new("fixed_view", robot.data.copy())
    scene.collection.objects.link(camera)
    camera.location = (x, y, z)
    # A Blender camera looks down its -Z with +Y up: tip it level, then turn.
    camera.rotation_euler = (math.radians(90 + pitch), 0.0, math.radians(heading - 90))
    if hfov is not None:
        camera.data.sensor_fit = "HORIZONTAL"
        camera.data.angle = math.radians(hfov)
    scene.camera = camera


def _sky_lux() -> float | None:
    """What the world background gives a level floor under open sky, in lux."""
    world = bpy.context.scene.world
    if world is None:
        return None
    background = world.node_tree.nodes["Background"]
    r, g, b, _ = background.inputs["Color"].default_value
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b  # Rec. 709
    strength = background.inputs["Strength"].default_value
    return round(math.pi * LUMENS_PER_WATT * strength * luminance, 1)


def _meter(path: Path) -> tuple[float, float]:
    """A quick render's exposure in EV (AE_TARGET) and white point in K (AWB)."""
    scene = bpy.context.scene
    settings = (
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.cycles.samples,
        scene.render.image_settings.file_format,
        scene.render.filepath,
    )
    scene.render.resolution_x, scene.render.resolution_y = METERING_SIZE
    scene.cycles.samples = METERING_SAMPLES
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    (
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.cycles.samples,
        scene.render.image_settings.file_format,
        scene.render.filepath,
    ) = settings
    image = bpy.data.images.load(str(path))
    pixels = list(image.pixels)
    bpy.data.images.remove(image)
    path.unlink()
    rgb = list(zip(pixels[0::4], pixels[1::4], pixels[2::4], strict=True))
    luminance = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in rgb]
    return _exposure_ev(luminance), _grey_world_k(rgb, luminance)


def _grey_world_k(
    rgb: list[tuple[float, float, float]], luminance: list[float]
) -> float:
    """Correlated colour temperature of the mean of all but the brightest pixels."""
    cut = sorted(luminance)[int(len(luminance) * (1 - AWB_HIGHLIGHTS))]
    kept = [c for c, y in zip(rgb, luminance, strict=True) if y < cut]
    r, g, b = (sum(c[i] for c in kept) / max(len(kept), 1) for i in range(3))
    return _cct_k(r, g, b)


def _cct_k(r: float, g: float, b: float) -> float:
    """McCamy's CCT of a linear Rec.709 colour, clamped to AWB_RANGE_K."""
    x_ = 0.4124 * r + 0.3576 * g + 0.1805 * b
    y_ = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z_ = 0.0193 * r + 0.1192 * g + 0.9505 * b
    total = x_ + y_ + z_
    if total <= 0:
        return 6500.0
    x, y = x_ / total, y_ / total
    n = (x - 0.3320) / (0.1858 - y)
    cct = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
    return min(max(cct, AWB_RANGE_K[0]), AWB_RANGE_K[1])


def _encoded(linear: float) -> float:
    """sRGB transfer function, clipped at white."""
    v = min(max(linear, 0.0), 1.0)
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def _exposure_ev(luminance: list[float]) -> float:
    """EV at which the clipped, encoded image averages AE_TARGET (bisection)."""
    low, high = -12.0, 12.0
    for _ in range(40):
        ev = (low + high) / 2
        gain = 2**ev
        mean = sum(_encoded(v * gain) for v in luminance) / len(luminance)
        low, high = (ev, high) if mean < AE_TARGET else (low, ev)
    return (low + high) / 2


def _cycles(samples: int, exposure_ev: float | None) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            preferences.compute_device_type = backend
        except TypeError:
            continue
        preferences.get_devices()
        if any(d.type == backend for d in preferences.devices):
            for device in preferences.devices:
                device.use = True
            scene.cycles.device = "GPU"
            break
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    # Small bright lights seen in the polished floor make fireflies; clamping
    # indirect light and blurring glossy paths a little is Cycles' usual cure.
    scene.cycles.sample_clamp_indirect = 10.0
    scene.cycles.blur_glossy = 1.0
    scene.view_settings.view_transform = "AgX"
    # Medium high contrast: of AgX's looks, the closest to the photos'
    # tones (photo 51: 8-bit luminance p5/p50/p95 45/108/212, std 51;
    # this look 52/114/205, std 42; base contrast 60/114/194, std 37).
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = exposure_ev or 0.0
    scene.render.image_settings.file_format = "PNG"


def render(
    world_path: Path,
    out: Path,
    times: list[float],
    width: int,
    height: int,
    samples: int,
    exposure_ev: float | None,
    save_blend: bool,
    view: list[float] | None = None,
    view_hfov: float | None = None,
) -> dict:
    """Render stills at the given times; exposure_ev None meters each frame.

    view, (x, y, z, heading, pitch), renders from there instead of the robot,
    with view_hfov degrees across if given.
    """
    began = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(
        filepath=str(world_path),
        import_proxy=True,
        import_render=True,
        import_guide=False,
        import_skeletons=True,
        import_all_materials=True,
        import_lights=True,
        import_cameras=True,
        set_frame_range=True,
    )
    stage = Usd.Stage.Open(str(world_path))
    rate = stage.GetTimeCodesPerSecond()
    bpy.context.scene.render.fps = round(rate)
    objects = _object_paths()
    report = {
        "materials_bound": _bind_materials(stage, objects),
        "proxies_parented": _parent_proxies(stage, objects),
        "materials_relief": _relief(stage),
        "materials_bevelled": _bevel_edges(),
        "translucent": _apply_opacity(stage),
    }
    _lights(stage, objects)
    report["sky_lux"] = _sky_lux()
    _camera(stage, objects, width, height)
    if view is not None:
        _fixed_view(view, view_hfov)
    _cycles(samples, exposure_ev)
    report["import_s"] = round(time.perf_counter() - began, 1)
    out.mkdir(parents=True, exist_ok=True)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "world.blend"))
    scene = bpy.context.scene
    frames = []
    for t in times:
        code = t * rate
        frame = math.floor(code)
        scene.frame_set(frame, subframe=code - frame)
        path = out / f"t{t:08.3f}.png"
        started = time.perf_counter()
        exposure, white = exposure_ev, None
        if exposure is None:
            exposure, white = _meter(out / "metering.exr")
        scene.view_settings.exposure = exposure
        scene.view_settings.use_white_balance = white is not None
        if white is not None:
            scene.view_settings.white_balance_temperature = white
            scene.view_settings.white_balance_tint = 0.0
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        frames.append(
            {
                "t_s": t,
                "file": path.name,
                "exposure_ev": round(exposure, 2),
                "white_balance_k": round(white) if white is not None else None,
                "render_s": round(time.perf_counter() - started, 1),
            }
        )
    report |= {
        "frames": frames,
        "samples": samples,
        "resolution": [width, height],
        "exposure": "metered" if exposure_ev is None else "fixed",
        "view": view or "robot",
        "view_hfov_deg": view_hfov,
        "device": scene.cycles.device,
        "blender": bpy.app.version_string,
        "usd": ".".join(map(str, Usd.GetVersion())),
    }
    (out / "cycles.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world", type=Path, help="world.usdc from record_world.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", default=[0.0])
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--exposure", type=float, help="fixed exposure in EV; default: metered"
    )
    parser.add_argument(
        "--view",
        type=float,
        nargs=5,
        metavar=("X", "Y", "Z", "HEADING", "PITCH"),
        help="render from here (m, degrees) instead of the robot's camera",
    )
    parser.add_argument(
        "--view-hfov",
        type=float,
        metavar="DEG",
        help="with --view: horizontal field of view, to match a photograph",
    )
    parser.add_argument("--save-blend", action="store_true", help="keep world.blend")
    args = parser.parse_args(argv)
    if args.view_hfov is not None and args.view is None:
        parser.error("--view-hfov needs --view")
    report = render(
        args.world.resolve(),
        args.out.resolve(),
        args.times,
        args.width,
        args.height,
        args.samples,
        args.exposure,
        args.save_blend,
        args.view,
        args.view_hfov,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

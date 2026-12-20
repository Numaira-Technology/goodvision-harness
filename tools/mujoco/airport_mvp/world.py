"""The world recording W(t): one OpenUSD stage that every observer reads.

See docs/architecture/sim-world-format-20261205.md. Producers write W through
WorldWriter; renderers and label writers read it with the helpers below. This
module and the observer adapters are the only code that touches `pxr`.

Layout of a world stage (Z up, metres, 50 time codes per second):

    /World                  default prim
      /Looks/<material>     UsdPreviewSurface materials
      /Lights/<light>       UsdLux lights with GoodvisionPhotometricAPI
      /Layout/<object>      static gprims: class label, instance id, material;
                            UsdPhysics CollisionAPI when the gprim is its own
                            collision shape
      /Colliders/<name>     collision-only gprims (purpose guide) with
                            GoodvisionColliderAPI naming their Layout entity
      /Motions/<clip>       shared SkelAnimation clips (walk, stand)
      /People/<name>        UsdSkel.Root per person: xform over time, skeleton,
                            animation (a clip referenced with a time offset, or
                            its own samples), proxy gprims bound to joints
      /Robot                camera mount, translate and orient over time
        /front              UsdGeom.Camera with GoodvisionLensAPI
      /Events/<event>       GoodvisionEvent prims

Our own schemas (instance id, provenance, lens, photometric intensity, MuJoCo
material hints, colliders, events) are codeless and live in usd_schema/; they must be
registered before pxr builds its schema registry, so import this module before
any other use of pxr.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Plug, Usd

_SCHEMA_DIR = Path(__file__).resolve().parent / "usd_schema"
Plug.Registry().RegisterPlugins(str(_SCHEMA_DIR))
if not Usd.SchemaRegistry().FindAppliedAPIPrimDefinition("GoodvisionInstanceAPI"):
    raise ImportError(
        "pxr built its schema registry before world.py registered "
        f"{_SCHEMA_DIR}; import world before any other pxr use, or set "
        f"PXR_PLUGINPATH_NAME={_SCHEMA_DIR}"
    )

from pxr import (  # noqa: E402
    Gf,
    Sdf,
    UsdGeom,
    UsdLux,
    UsdPhysics,
    UsdSemantics,
    UsdShade,
    UsdSkel,
    Vt,
)

WORLD_SCHEMA_VERSION = 2  # 2: what collides is recorded (/World/Colliders)
# Shared points of every ellipsoid's collision hull. A class prim: composed
# into each hull by reference, never traversed as a prim of its own.
UNIT_BALL = "/_class_UnitBall"
TIME_CODES_PER_SECOND = 50  # the Go1 policy's control rate
EVENT_TYPES = ("fall", "fight", "weapon")
LENS_MODELS = ("pinhole", "opencv", "kannala_brandt")
COLLIDER_ENTITY = "goodvision:collider:entity"
# UsdPreviewSurface's emissiveColor is radiance in units of 683 cd/m2: a white
# emissiveColor of 1 is 683 cd/m2 (1 W/sr/m2 at the luminous efficacy of 555
# nm light). WorldWriter writes it and read_look reads it back in cd/m2.
LUMINOUS_EFFICACY = 683.0
# Rec. 709 luminance of linear RGB.
LUMINANCE_RGB = (0.2126, 0.7152, 0.0722)
# Metadata every world carries in its root layer's customLayerData.
REQUIRED_METADATA = (
    "goodvision:worldSchemaVersion",
    "goodvision:seed",
    "goodvision:gitCommit",
)


def code(t_s: float) -> float:
    """Time code of a time in seconds."""
    return t_s * TIME_CODES_PER_SECOND


def seconds(time_code: float) -> float:
    return time_code / TIME_CODES_PER_SECOND


def quat(wxyz: Sequence[float]) -> Gf.Quatf:
    w, x, y, z = wxyz
    return Gf.Quatf(float(w), float(x), float(y), float(z))


class WorldWriter:
    """Builds one world stage; save() writes it."""

    def __init__(self, path: Path, duration_s: float, metadata: dict) -> None:
        missing = [
            k
            for k in REQUIRED_METADATA
            if k != "goodvision:worldSchemaVersion" and k not in metadata
        ]
        if missing:
            raise ValueError(
                f"world metadata lacks {missing}; pass them to WorldWriter"
            )
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        self.stage = Usd.Stage.CreateNew(str(path))
        stage = self.stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetTimeCodesPerSecond(TIME_CODES_PER_SECOND)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(code(duration_s))
        root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(root)
        for scope in (
            "Looks",
            "Lights",
            "Layout",
            "Colliders",
            "Motions",
            "People",
            "Events",
        ):
            UsdGeom.Scope.Define(stage, f"/World/{scope}")
        layer_data = {"goodvision:worldSchemaVersion": WORLD_SCHEMA_VERSION, **metadata}
        stage.GetRootLayer().customLayerData = layer_data
        self._next_instance = 1
        self._looks: dict[tuple, UsdShade.Material] = {}

    # -- materials ---------------------------------------------------------
    def material(
        self,
        name: str,
        rgb: Sequence[float],
        roughness: float,
        metallic: float = 0.0,
        opacity: float = 1.0,
        glow_nits: float = 0.0,
        reflectance: float = 0.0,
        textures: dict[str, Path] | None = None,
        texture_metres: float | None = None,
        relief_m: float = 0.0,
    ) -> UsdShade.Material:
        """A UsdPreviewSurface material, shared by every prim with these values.

        glow_nits: a self-luminous surface glows its colour times this, so
        white at glow_nits cd/m2. textures maps diffuseColor/roughness/normal
        to image files, laid out in world space: one image covers
        texture_metres on the floor. A texture for emissiveColor is a
        screen's picture, glowing likewise over the prim's own texture
        coordinates (texture_metres 1).
        """
        emission = glow_nits / LUMINOUS_EFFICACY
        key = (
            name,
            tuple(round(v, 4) for v in rgb),
            roughness,
            metallic,
            opacity,
            emission,
            tuple(sorted((k, str(v)) for k, v in (textures or {}).items())),
        )
        if key in self._looks:
            return self._looks[key]
        suffix = (
            "" if not any(k[0] == name for k in self._looks) else f"_{len(self._looks)}"
        )
        path = f"/World/Looks/{name}{suffix}"
        mat = UsdShade.Material.Define(self.stage, path)
        mat.GetPrim().SetCustomDataByKey("goodvision:material", name)
        if relief_m:  # a renderer's bump; not in UsdPreviewSurface
            mat.GetPrim().SetCustomDataByKey("goodvision:relief_m", float(relief_m))
        shader = UsdShade.Shader.Define(self.stage, f"{path}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        colour = Gf.Vec3f(*(float(v) for v in rgb))
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(colour)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        if opacity < 1:
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
        if emission and "emissiveColor" not in (textures or {}):
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                colour * emission
            )
        if reflectance:
            mat.GetPrim().ApplyAPI("GoodvisionMujocoMaterialAPI")
            mat.GetPrim().GetAttribute("goodvision:mujoco:reflectance").Set(
                float(reflectance)
            )
        if textures:
            if texture_metres is None:
                raise ValueError(f"{name}: textures need texture_metres")
            self._textures(path, shader, textures, texture_metres, emission)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        self._looks[key] = mat
        return mat

    def _textures(
        self,
        path: str,
        shader,
        textures: dict[str, Path],
        metres: float,
        emission: float = 0.0,
    ) -> None:
        st = UsdShade.Shader.Define(self.stage, f"{path}/WorldUV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tr = UsdShade.Shader.Define(self.stage, f"{path}/Tiling")
        tr.CreateIdAttr("UsdTransform2d")
        tr.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st.ConnectableAPI(), "result"
        )
        tr.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(
            Gf.Vec2f(1 / metres, 1 / metres)
        )
        outputs = {
            "diffuseColor": ("rgb", Sdf.ValueTypeNames.Color3f, "sRGB"),
            "roughness": ("r", Sdf.ValueTypeNames.Float, "raw"),
            "normal": ("rgb", Sdf.ValueTypeNames.Normal3f, "raw"),
            "emissiveColor": ("rgb", Sdf.ValueTypeNames.Color3f, "sRGB"),
        }
        for role, file in textures.items():
            channel, value_type, colour_space = outputs[role]
            tex = UsdShade.Shader.Define(self.stage, f"{path}/{role}Texture")
            tex.CreateIdAttr("UsdUVTexture")
            relative = Path(_relpath(file, self.path.parent))
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(relative.as_posix())
            )
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
                colour_space
            )
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                tr.ConnectableAPI(), "result"
            )
            if role == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(2, 2, 2, 1)
                )
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(-1, -1, -1, 0)
                )
            if role == "emissiveColor":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(emission, emission, emission, 1)
                )
            tex.CreateOutput(channel, value_type)
            shader.CreateInput(role, value_type).ConnectToSource(
                tex.ConnectableAPI(), channel
            )

    # -- labels ------------------------------------------------------------
    def label(self, prim: Usd.Prim, semantic_class: str) -> int:
        """Standard semantic class label plus our unique instance id."""
        labels = UsdSemantics.LabelsAPI.Apply(prim, "class")
        labels.CreateLabelsAttr().Set(Vt.TokenArray([semantic_class]))
        prim.ApplyAPI("GoodvisionInstanceAPI")
        instance = self._next_instance
        prim.GetAttribute("goodvision:instanceId").Set(instance)
        self._next_instance += 1
        return instance

    # -- static layout -----------------------------------------------------
    def box(
        self, parent: str, name: str, centre, half, euler_deg=(0.0, 0.0, 0.0)
    ) -> UsdGeom.Cube:
        """euler_deg: about X, then Y, then Z, fixed axes (rotateXYZ)."""
        cube = UsdGeom.Cube.Define(self.stage, f"{parent}/{name}")
        cube.CreateSizeAttr(2.0)  # unit half-extent, scaled to the box
        _place(cube, centre, euler_deg)
        cube.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in half)))
        return cube

    def textured_box(
        self, parent: str, name: str, centre, half, euler_deg=(0.0, 0.0, 0.0)
    ) -> UsdGeom.Mesh:
        """A box as a mesh with texture coordinates st in metres.

        Each face is mapped straight onto its plane (x y on top and bottom,
        x z and y z on the sides), measured from the box's centre plus its
        position, so tiles line up across boxes. A UsdTransform2d in the
        material turns metres into texture repeats.
        """

        def st(face, corner):
            return [
                float(centre[a]) + corner[a] * float(half[a])
                for a in range(3)
                if a != face[4]
            ]

        return self._box_mesh(parent, name, centre, half, euler_deg, st)

    def screen_box(
        self,
        parent: str,
        name: str,
        centre,
        half,
        euler_deg=(0.0, 0.0, 0.0),
        u_range=(0.0, 1.0),
    ) -> UsdGeom.Mesh:
        """A box whose -y face shows u_range of a picture, full height.

        Seen from outside that face, u runs left to right with the box's +x
        and v bottom to top with its +z. The other faces sample the
        picture's left edge; a screen is thin and backed, so they are slivers.
        """
        u0, u1 = u_range

        def st(face, corner):
            v = (corner[2] + 1) / 2
            if face[4] == 1 and face[0] == 0:  # the -y face
                return [u0 + (corner[0] + 1) / 2 * (u1 - u0), v]
            return [u0, v]

        return self._box_mesh(parent, name, centre, half, euler_deg, st)

    def _box_mesh(self, parent, name, centre, half, euler_deg, st_of) -> UsdGeom.Mesh:
        """A unit cube mesh (points at +-1) scaled to half, with st_of's UVs.

        Readers that want a box primitive find the unit cube under the same
        transform. st_of(face, corner) gives a corner's st on one face.
        """
        mesh = UsdGeom.Mesh.Define(self.stage, f"{parent}/{name}")
        corners = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        faces = (
            (0, 2, 3, 1, 2),  # bottom, -z: indices, then the axis kept constant
            (4, 5, 7, 6, 2),  # top, +z
            (0, 1, 5, 4, 1),  # -y
            (2, 6, 7, 3, 1),  # +y
            (0, 4, 6, 2, 0),  # -x
            (1, 3, 7, 5, 0),  # +x
        )
        mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
        mesh.CreateFaceVertexCountsAttr([4] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f[:4]])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([Gf.Vec3f(-1), Gf.Vec3f(1)])
        st = [Gf.Vec2f(*st_of(face, corners[i])) for face in faces for i in face[:4]]
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set(st)
        _place(mesh, centre, euler_deg)
        mesh.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in half)))
        return mesh

    def cylinder(
        self,
        parent: str,
        name: str,
        centre,
        radius: float,
        half_height: float,
        euler_deg=(0.0, 0.0, 0.0),
    ):
        cyl = UsdGeom.Cylinder.Define(self.stage, f"{parent}/{name}")
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        cyl.CreateRadiusAttr(float(radius))
        cyl.CreateHeightAttr(float(2 * half_height))
        _place(cyl, centre, euler_deg)
        return cyl

    def capsule(
        self, parent: str, name: str, centre, radius: float, half_length: float
    ):
        cap = UsdGeom.Capsule.Define(self.stage, f"{parent}/{name}")
        cap.CreateAxisAttr(UsdGeom.Tokens.z)
        cap.CreateRadiusAttr(float(radius))
        cap.CreateHeightAttr(float(2 * half_length))
        cap.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in centre)))
        return cap

    def ellipsoid(
        self, parent: str, name: str, centre, radii, euler_deg=(0.0, 0.0, 0.0)
    ):
        """A unit sphere scaled to radii, the semi-axes along its own x, y, z."""
        sph = UsdGeom.Sphere.Define(self.stage, f"{parent}/{name}")
        sph.CreateRadiusAttr(1.0)
        _place(sph, centre, euler_deg)
        sph.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in radii)))
        return sph

    def sphere(self, parent: str, name: str, centre, radius: float):
        sph = UsdGeom.Sphere.Define(self.stage, f"{parent}/{name}")
        sph.CreateRadiusAttr(float(radius))
        sph.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in centre)))
        return sph

    # -- collision ---------------------------------------------------------
    def solid(self, gprim: Usd.Prim) -> Usd.Prim:
        """Record that a Layout gprim collides; returns the colliding prim.

        UsdPhysics has no ellipsoid, and its validator and PhysX both refuse
        an unevenly scaled Sphere. An ellipsoid therefore keeps its Sphere for
        rendering and gets a convex hull under /World/Colliders.
        """
        ops = UsdGeom.Xformable(gprim).GetOrderedXformOps()
        scale = next(
            (op.Get() for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeScale),
            None,
        )
        if not gprim.IsA(UsdGeom.Sphere) or scale is None or len(set(scale)) == 1:
            UsdPhysics.CollisionAPI.Apply(gprim)
            return gprim
        if UsdGeom.Sphere(gprim).GetRadiusAttr().Get() != 1.0:
            raise ValueError(
                f"{gprim.GetPath()}: a scaled Sphere must have radius 1 "
                "(WorldWriter.ellipsoid) for its hull to match"
            )
        hull = self._collider(gprim.GetName(), "Mesh", gprim)
        hull.GetReferences().AddInternalReference(self._unit_ball())
        UsdPhysics.MeshCollisionAPI.Apply(hull).CreateApproximationAttr(
            UsdPhysics.Tokens.convexHull
        )
        placed = UsdGeom.Xformable(hull)
        for op in ops:
            placed.AddXformOp(op.GetOpType(), op.GetPrecision()).Set(op.Get())
        return hull

    def contact(self, name: str, entity: Usd.Prim, centre, half) -> Usd.Prim:
        """An axis-aligned collision box that entity has besides its own shape.

        A contact with it reports the entity's instance id.
        """
        box = UsdGeom.Cube(self._collider(name, "Cube", entity))
        box.CreateSizeAttr(2.0)
        double = UsdGeom.XformOp.PrecisionDouble
        box.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in centre)))
        # Double: the Go1 walks against exactly the size the hall computed.
        box.AddScaleOp(double).Set(Gf.Vec3d(*(float(v) for v in half)))
        return box.GetPrim()

    def _collider(self, name: str, kind: str, entity: Usd.Prim) -> Usd.Prim:
        prim = self.stage.DefinePrim(f"/World/Colliders/{name}", kind)
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.ApplyAPI("GoodvisionColliderAPI")
        prim.CreateRelationship(COLLIDER_ENTITY).SetTargets([entity.GetPath()])
        return prim

    def _unit_ball(self) -> str:
        if not self.stage.GetPrimAtPath(UNIT_BALL):
            points, faces = _icosphere(2)
            self.stage.CreateClassPrim(UNIT_BALL).SetTypeName("Mesh")
            ball = UsdGeom.Mesh(self.stage.GetPrimAtPath(UNIT_BALL))
            ball.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
            ball.CreateFaceVertexCountsAttr([3] * len(faces))
            ball.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            ball.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            ball.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
        return UNIT_BALL

    @staticmethod
    def bind(prim: Usd.Prim, material: UsdShade.Material) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    # -- lights ------------------------------------------------------------
    def light(
        self, kind: str, name: str, intensity: float, unit: str, **pose
    ) -> Usd.Prim:
        """kind: distant (pose: direction), dome, spot (pose: position, cone_deg,
        direction: optional, straight down unless given).

        cone_deg is the beam's half angle; colour_temperature_k, optional,
        sets UsdLux's colour temperature.
        """
        path = f"/World/Lights/{name}"
        if kind == "distant":
            light = UsdLux.DistantLight.Define(self.stage, path)
            light.AddOrientOp().Set(_look_along(pose["direction"]))
        elif kind == "dome":
            light = UsdLux.DomeLight.Define(self.stage, path)
        elif kind == "spot":
            light = UsdLux.SphereLight.Define(self.stage, path)
            light.CreateRadiusAttr(0.1)
            light.AddTranslateOp().Set(Gf.Vec3d(*pose["position"]))
            if pose.get("direction") is not None:
                light.AddOrientOp().Set(_look_along(pose["direction"]))
            shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
            shaping.CreateShapingConeAngleAttr(float(pose["cone_deg"]))
        else:
            raise ValueError(f"unknown light kind {kind!r}; use distant, dome or spot")
        if pose.get("colour_temperature_k"):
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(float(pose["colour_temperature_k"]))
        prim = light.GetPrim()
        prim.ApplyAPI("GoodvisionPhotometricAPI")
        prim.GetAttribute("goodvision:photometric:intensity").Set(float(intensity))
        prim.GetAttribute("goodvision:photometric:unit").Set(unit)
        return prim

    # -- people ------------------------------------------------------------
    def motion_clip(
        self,
        name: str,
        joints: Sequence[str],
        translations,
        samples: Iterable[tuple[float, list, list | None]],
    ) -> UsdSkel.Animation:
        """A shared clip from (time code, joint rotations, root translation) samples."""
        anim = UsdSkel.Animation.Define(self.stage, f"/World/Motions/{name}")
        _write_animation(anim, joints, translations, samples)
        return anim

    def person(
        self,
        name: str,
        joints: Sequence[str],
        rest_translations: Sequence[Sequence[float]],
        scale: float,
        semantic_class: str = "person",
    ) -> tuple[UsdSkel.Root, UsdSkel.Skeleton]:
        root = UsdSkel.Root.Define(self.stage, f"/World/People/{name}")
        root.AddTranslateOp()
        root.AddOrientOp()
        root.AddScaleOp().Set(Gf.Vec3f(scale))
        self.label(root.GetPrim(), semantic_class)
        skel = UsdSkel.Skeleton.Define(self.stage, f"/World/People/{name}/Skeleton")
        skel.CreateJointsAttr(list(joints))
        rest = [
            Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*map(float, t)))
            for t in rest_translations
        ]
        skel.CreateRestTransformsAttr(rest)
        skel.CreateBindTransformsAttr(_world_transforms(joints, rest))
        UsdSkel.BindingAPI.Apply(root.GetPrim()).CreateSkeletonRel().SetTargets(
            [skel.GetPath()]
        )
        return root, skel

    def person_motion_from_clip(
        self, skel: UsdSkel.Skeleton, clip: str, clip_code_at_zero: float, rate: float
    ) -> None:
        """Animate a person with a shared clip.

        The clip's time code is clip_code_at_zero + rate * the stage's time code.
        """
        anim_path = skel.GetPath().AppendChild("Motion")
        prim = self.stage.DefinePrim(anim_path, "SkelAnimation")
        prim.GetReferences().AddInternalReference(
            f"/World/Motions/{clip}",
            Sdf.LayerOffset(offset=-clip_code_at_zero / rate, scale=1 / rate),
        )
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets(
            [anim_path]
        )

    def person_motion_baked(
        self, skel: UsdSkel.Skeleton, joints, translations, samples
    ) -> None:
        anim = UsdSkel.Animation.Define(
            self.stage, skel.GetPath().AppendChild("Motion")
        )
        _write_animation(anim, joints, translations, samples)
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets(
            [anim.GetPath()]
        )

    @staticmethod
    def person_pose(
        root: UsdSkel.Root, time_code: float, position, orientation_wxyz
    ) -> None:
        ops = root.GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*map(float, position)), time_code)
        ops[1].Set(quat(orientation_wxyz), time_code)

    def proxy(
        self, root: UsdSkel.Root, joint_index: int, gprim, material: UsdShade.Material
    ) -> None:
        """Bind a proxy gprim rigidly to one joint; it is authored in bind pose."""
        prim = gprim.GetPrim()
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.proxy)
        binding = UsdSkel.BindingAPI.Apply(prim)
        binding.CreateJointIndicesPrimvar(constant=True, elementSize=1).Set(
            [joint_index]
        )
        binding.CreateJointWeightsPrimvar(constant=True, elementSize=1).Set([1.0])
        self.bind(prim, material)

    # -- robot camera ------------------------------------------------------
    def camera(
        self, fovy_deg: float, aspect: float, near_m: float, far_m: float, axes_in_mount
    ) -> UsdGeom.Camera:
        """The robot camera on /World/Robot; axes_in_mount rows are its x, y, z axes."""
        mount = UsdGeom.Xform.Define(self.stage, "/World/Robot")
        mount.AddTranslateOp()
        mount.AddOrientOp()
        cam = UsdGeom.Camera.Define(self.stage, "/World/Robot/front")
        x, y, z = (Gf.Vec3d(*map(float, a)) for a in axes_in_mount)
        cam.AddTransformOp().Set(Gf.Matrix4d(*x, 0, *y, 0, *z, 0, 0, 0, 0, 1))
        vertical = 20.25  # mm; only the ratio to the focal length matters
        cam.CreateVerticalApertureAttr(vertical)
        cam.CreateHorizontalApertureAttr(vertical * aspect)
        cam.CreateFocalLengthAttr((vertical / 2) / math.tan(math.radians(fovy_deg) / 2))
        cam.CreateClippingRangeAttr(Gf.Vec2f(near_m, far_m))
        prim = cam.GetPrim()
        prim.ApplyAPI("GoodvisionLensAPI")
        prim.GetAttribute("goodvision:lens:model").Set("pinhole")
        prim.GetAttribute("goodvision:lens:distortion").Set(Vt.FloatArray())
        return cam

    def camera_pose(self, time_code: float, position, orientation_wxyz) -> None:
        ops = UsdGeom.Xform(
            self.stage.GetPrimAtPath("/World/Robot")
        ).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*map(float, position)), time_code)
        ops[1].Set(quat(orientation_wxyz), time_code)

    # -- events ------------------------------------------------------------
    def event(
        self,
        name: str,
        event_type: str,
        start_s: float,
        end_s: float,
        actors: Sequence[str],
        **extra,
    ) -> None:
        if event_type not in EVENT_TYPES:
            raise ValueError(
                f"event type {event_type!r}; add it to world.EVENT_TYPES first"
            )
        prim = self.stage.DefinePrim(f"/World/Events/{name}", "GoodvisionEvent")
        prim.GetAttribute("goodvision:eventType").Set(event_type)
        prim.GetAttribute("goodvision:startTime").Set(float(start_s))
        prim.GetAttribute("goodvision:endTime").Set(float(end_s))
        if "robot_passes_s" in extra:
            prim.GetAttribute("goodvision:robotPassesTime").Set(
                float(extra["robot_passes_s"])
            )
        if "position" in extra:
            prim.GetAttribute("goodvision:position").Set(Gf.Vec2d(*extra["position"]))
        prim.GetRelationship("goodvision:actors").SetTargets(
            [Sdf.Path(f"/World/People/{a}") for a in actors]
        )

    def save(self) -> Path:
        self.stage.GetRootLayer().Save()
        return self.path


# -- reading -----------------------------------------------------------------


def open_world(path: Path) -> Usd.Stage:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise FileNotFoundError(
            f"{path} is not a USD stage; record it with record_world.py"
        )
    version = stage.GetRootLayer().customLayerData.get("goodvision:worldSchemaVersion")
    if version != WORLD_SCHEMA_VERSION:
        raise ValueError(
            f"{path} is world schema v{version}; this code reads "
            f"v{WORLD_SCHEMA_VERSION}. Record the world again with record_world.py"
        )
    return stage


def collider_entity(prim: Usd.Prim) -> Sdf.Path | None:
    """The Layout entity a /World/Colliders prim belongs to."""
    targets = prim.GetRelationship(COLLIDER_ENTITY).GetTargets()
    return targets[0] if targets else None


def metadata(stage: Usd.Stage) -> dict:
    return dict(stage.GetRootLayer().customLayerData)


def events(stage: Usd.Stage) -> list[dict]:
    """Events in the order recorded, as dicts like events.json."""
    out = []
    for prim in stage.GetPrimAtPath("/World/Events").GetChildren():
        position = prim.GetAttribute("goodvision:position").Get()
        event = {
            "type": prim.GetAttribute("goodvision:eventType").Get(),
            "actors": [
                t.name for t in prim.GetRelationship("goodvision:actors").GetTargets()
            ],
            "start_s": prim.GetAttribute("goodvision:startTime").Get(),
            "end_s": prim.GetAttribute("goodvision:endTime").Get(),
        }
        passes = prim.GetAttribute("goodvision:robotPassesTime").Get()
        if passes is not None:
            event["robot_passes_s"] = passes
        if position is not None:
            event["x"], event["y"] = position[0], position[1]
        out.append(event)
    return out


def camera_times(stage: Usd.Stage) -> list[float]:
    """Seconds at which the robot camera pose was recorded."""
    mount = UsdGeom.Xform(stage.GetPrimAtPath("/World/Robot"))
    return [
        seconds(c) for c in mount.GetOrderedXformOps()[0].GetAttr().GetTimeSamples()
    ]


def semantic_class(prim: Usd.Prim) -> str | None:
    labels = UsdSemantics.LabelsAPI(prim, "class").GetLabelsAttr().Get()
    return labels[0] if labels else None


def instance_id(prim: Usd.Prim) -> int:
    return prim.GetAttribute("goodvision:instanceId").Get() or 0


def validate(stage: Usd.Stage) -> list[str]:
    """Problems with this world, each saying how to fix it; empty when valid."""
    problems = []
    data = metadata(stage)
    for key in REQUIRED_METADATA:
        if key not in data:
            problems.append(
                f"root layer customLayerData lacks {key}; "
                "WorldWriter sets it from its metadata"
            )
    if (
        UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
        or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
    ):
        problems.append("world must be Z up in metres; create it with WorldWriter")
    if stage.GetTimeCodesPerSecond() != TIME_CODES_PER_SECOND:
        problems.append(f"timeCodesPerSecond must be {TIME_CODES_PER_SECOND}")
    seen: dict[int, str] = {}
    labelled = [
        *stage.GetPrimAtPath("/World/Layout").GetChildren(),
        *stage.GetPrimAtPath("/World/People").GetChildren(),
    ]
    for prim in labelled:
        path = str(prim.GetPath())
        if semantic_class(prim) is None:
            problems.append(
                f"{path} has no class label; WorldWriter.label gives it one"
            )
        iid = instance_id(prim)
        if iid <= 0:
            problems.append(f"{path} has no instance id; WorldWriter.label assigns one")
        elif iid in seen:
            problems.append(
                f"{path} repeats instance id {iid} of {seen[iid]}; ids must be unique"
            )
        else:
            seen[iid] = path
    for prim in stage.GetPrimAtPath("/World/Colliders").GetChildren():
        entity = collider_entity(prim)
        if entity is None or not stage.GetPrimAtPath(entity):
            problems.append(
                f"{prim.GetPath()} names no recorded entity; create it with "
                "WorldWriter.solid or WorldWriter.contact"
            )
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or UsdGeom.Imageable(prim).GetPurposeAttr().Get() != UsdGeom.Tokens.guide
        ):
            problems.append(
                f"{prim.GetPath()} must be a guide-purpose collider; create it "
                "with WorldWriter.solid or WorldWriter.contact"
            )
    for prim in stage.GetPrimAtPath("/World/Events").GetChildren():
        event = prim.GetAttribute("goodvision:eventType").Get()
        if event not in EVENT_TYPES:
            problems.append(
                f"{prim.GetPath()} has event type {event!r}; use one of {EVENT_TYPES}"
            )
        if (
            prim.GetAttribute("goodvision:startTime").Get()
            > prim.GetAttribute("goodvision:endTime").Get()
        ):
            problems.append(f"{prim.GetPath()} ends before it starts")
        for target in prim.GetRelationship("goodvision:actors").GetTargets():
            if not stage.GetPrimAtPath(target):
                problems.append(f"{prim.GetPath()} names missing actor {target}")
    camera = stage.GetPrimAtPath("/World/Robot/front")
    if not camera or not camera.HasAPI("GoodvisionLensAPI"):
        problems.append(
            "/World/Robot/front needs a camera with GoodvisionLensAPI; "
            "use WorldWriter.camera"
        )
    elif camera.GetAttribute("goodvision:lens:model").Get() not in LENS_MODELS:
        problems.append(f"/World/Robot/front lens model must be one of {LENS_MODELS}")
    return problems


def daylight(stage: Usd.Stage) -> tuple[float, tuple[float, float, float], float]:
    """(the sun's lux, the direction toward it, the sky's lux) from
    /World/Lights; nothing for a world without them."""
    sun, to_sun, sky = 0.0, (0.0, 0.0, 1.0), 0.0
    for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
        value = prim.GetAttribute("goodvision:photometric:intensity").Get()
        if prim.IsA(UsdLux.DistantLight):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            aim = matrix.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
            sun, to_sun = value, (-aim[0], -aim[1], -aim[2])
        elif prim.IsA(UsdLux.DomeLight):
            sky = value
    return sun, to_sun, sky


# -- looks and surfaces -------------------------------------------------------


@dataclass(frozen=True)
class Look:
    """A material as renderers and the light bake need it.

    rgb is the diffuse colour, linear (a texture's mean); glow the emitted
    luminance per channel in cd/m2 (a screen picture's mean); textures maps
    diffuseColor, roughness, normal and emissiveColor to resolved files;
    tiling is how often a world-space texture repeats per metre."""

    name: str
    rgb: tuple[float, float, float]
    opacity: float
    roughness: float
    metallic: float
    glow: tuple[float, float, float]
    reflectance: float
    textures: dict[str, str]
    tiling: tuple[float, float] | None

    @property
    def albedo(self) -> float:
        return luminance(self.rgb)

    @property
    def glow_nits(self) -> float:
        return luminance(self.glow)


def luminance(rgb: Sequence[float]) -> float:
    return float(sum(w * c for w, c in zip(LUMINANCE_RGB, rgb, strict=True)))


@functools.cache
def image_mean_linear(path: str) -> tuple[float, float, float]:
    """An sRGB image's mean colour in linear RGB."""
    srgb = np.asarray(Image.open(path).convert("RGB"), float) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return tuple(round(float(v), 4) for v in linear.reshape(-1, 3).mean(axis=0))


def bound_look(prim: Usd.Prim) -> UsdShade.Material:
    look, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not look:
        raise ValueError(f"{prim.GetPath()} has no material; WorldWriter.bind one")
    return look


def read_look(material: UsdShade.Material) -> Look:
    """What WorldWriter.material wrote, read back."""
    shader = UsdShade.Shader(material.GetPrim().GetChild("Surface"))
    textures = {}
    for role in ("diffuseColor", "roughness", "normal", "emissiveColor"):
        source = _shader_input(shader, role)
        if isinstance(source, UsdShade.ConnectionSourceInfo):
            texture = UsdShade.Shader(source.source.GetPrim())
            path = texture.GetInput("file").Get()
            if not path.resolvedPath:
                raise FileNotFoundError(
                    f"{material.GetPath()}: texture {path} is missing; record "
                    "again, or with --no-textures"
                )
            textures[role] = path.resolvedPath
    rgb = _shader_input(shader, "diffuseColor", Gf.Vec3f(0.5))
    if "diffuseColor" in textures:
        rgb = image_mean_linear(textures["diffuseColor"])
    glow = _shader_input(shader, "emissiveColor", Gf.Vec3f(0))
    if "emissiveColor" in textures:
        picture = UsdShade.Shader(
            _shader_input(shader, "emissiveColor").source.GetPrim()
        )
        scale = picture.GetInput("scale").Get()[0]
        glow = [c * scale for c in image_mean_linear(textures["emissiveColor"])]
    roughness = _shader_input(shader, "roughness", 0.5)
    tiling = material.GetPrim().GetChild("Tiling")
    reflectance = material.GetPrim().GetAttribute("goodvision:mujoco:reflectance")
    return Look(
        name=material.GetPrim().GetName(),
        rgb=tuple(float(c) for c in rgb),
        opacity=float(_shader_input(shader, "opacity", 1.0)),
        roughness=1.0 if "roughness" in textures else float(roughness),
        metallic=float(_shader_input(shader, "metallic", 0.0)),
        glow=tuple(float(c) * LUMINOUS_EFFICACY for c in glow),
        reflectance=float(reflectance.Get() or 0.0) if reflectance else 0.0,
        textures=textures,
        tiling=tuple(UsdShade.Shader(tiling).GetInput("scale").Get())
        if tiling
        else None,
    )


def _shader_input(shader: UsdShade.Shader, name: str, default=None):
    """An input's value, its texture's connection, or default when unset."""
    value = shader.GetInput(name)
    if not value:
        return default
    sources = value.GetConnectedSources()[0]
    if sources:
        return sources[0]
    got = value.Get()
    return default if got is None else got


def surface(
    prim: Usd.Prim, slices: int = 16, stacks: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A layout gprim's surface in its own frame: points, normals and
    triangles; round shapes in slices around and stacks from pole to pole."""
    if prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Mesh):
        half = (
            UsdGeom.Cube(prim).GetSizeAttr().Get() / 2 if prim.IsA(UsdGeom.Cube) else 1
        )
        points, normals, faces = [], [], []
        for axis in range(3):
            for sign in (-1.0, 1.0):
                n = np.zeros(3)
                n[axis] = sign
                u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
                if sign < 0:
                    u, v = v, u
                base = len(points)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    points.append((n + a * u + b * v) * half)
                    normals.append(n)
                faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        return np.array(points), np.array(normals), np.array(faces)
    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        r, h = cyl.GetRadiusAttr().Get(), cyl.GetHeightAttr().Get() / 2
        k = slices
        angles = 2 * math.pi * np.arange(k) / k
        ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(k)], 1)
        points = [*(ring * r + [0, 0, -h]), *(ring * r + [0, 0, h])]
        normals = [*ring, *ring]
        faces = []
        for i in range(k):
            j = (i + 1) % k
            faces += [(i, j, k + j), (i, k + j, k + i)]
        for z, sign in ((-h, -1.0), (h, 1.0)):
            base = len(points)
            points += [np.array([0, 0, z]), *(ring * r + [0, 0, z])]
            normals += [np.array([0, 0, sign])] * (k + 1)
            for i in range(k):
                a, b = base + 1 + i, base + 1 + (i + 1) % k
                faces.append((base, a, b) if sign > 0 else (base, b, a))
        points, normals = np.array(points), np.array(normals)
        axis = cyl.GetAxisAttr().Get()
        if axis != "Z":  # USD's cylinder axis: turn Z onto it
            order = {"X": [2, 0, 1], "Y": [1, 2, 0]}[axis]
            points, normals = points[:, order], normals[:, order]
        return points, normals, np.array(faces)
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        theta = math.pi * np.arange(stacks + 1) / stacks
        phi = 2 * math.pi * np.arange(slices + 1) / slices
        t, f = np.meshgrid(theta, phi, indexing="ij")
        normals = np.stack(
            [np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)], -1
        ).reshape(-1, 3)
        cols = slices + 1
        faces = []
        for i in range(stacks):
            for j in range(slices):
                a, b = i * cols + j, (i + 1) * cols + j
                faces += [(a, b, b + 1), (a, b + 1, a + 1)]
        return normals * radius, normals, np.array(faces)
    raise ValueError(
        f"{prim.GetPath()}: no surface for {prim.GetTypeName()}; add it to "
        "world.surface"
    )


def world_surface(
    prim: Usd.Prim, matrix: Gf.Matrix4d, slices: int = 16, stacks: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """surface() in the world, under the prim's local-to-world matrix."""
    points, normals, faces = surface(prim, slices, stacks)
    m = np.array(matrix)  # row vectors: world = [p, 1] @ m
    world_points = points @ m[:3, :3] + m[3, :3]
    world_normals = normals @ np.linalg.inv(m[:3, :3]).T
    world_normals /= np.linalg.norm(world_normals, axis=1, keepdims=True)
    if np.linalg.det(m[:3, :3]) < 0:
        faces = faces[:, ::-1]
    return world_points, world_normals, faces


# -- helpers -----------------------------------------------------------------


def _write_animation(anim: UsdSkel.Animation, joints, translations, samples) -> None:
    anim.CreateJointsAttr(list(joints))
    anim.CreateScalesAttr().Set(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))
    base = [Gf.Vec3f(*map(float, t)) for t in translations]
    rotations = anim.CreateRotationsAttr()
    moved = anim.CreateTranslationsAttr()
    static = True
    for time_code, rots, root_translation in samples:
        rotations.Set(Vt.QuatfArray([quat(q) for q in rots]), time_code)
        if root_translation is not None:
            static = False
            frame = list(base)
            frame[0] = base[0] + Gf.Vec3f(*map(float, root_translation))
            moved.Set(Vt.Vec3fArray(frame), time_code)
    if static:
        moved.Set(Vt.Vec3fArray(base))


def _icosphere(level: int) -> tuple[list[tuple], list[tuple]]:
    """Unit-sphere points and triangles. Level 2: 162 points, and their hull
    reaches at least 0.982 of the radius everywhere."""
    t = (1 + 5**0.5) / 2
    points = [
        np.array(p) / math.hypot(1, t)
        for p in (
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
            (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        )
    ]  # fmt: skip
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]  # fmt: skip
    for _ in range(level):
        middle: dict[tuple[int, int], int] = {}
        split = []
        for a, b, c in faces:
            ab, bc, ca = (
                _midpoint(points, middle, i, j) for i, j in ((a, b), (b, c), (c, a))
            )
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = split
    return [tuple(float(v) for v in p) for p in points], faces


def _midpoint(points: list, middle: dict, a: int, b: int) -> int:
    """Index of the unit point halfway along an edge, added on first use."""
    key = (min(a, b), max(a, b))
    if key not in middle:
        point = points[a] + points[b]
        points.append(point / np.linalg.norm(point))
        middle[key] = len(points) - 1
    return middle[key]


def _place(xformable: UsdGeom.Xformable, centre, euler_deg) -> None:
    xformable.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in centre)))
    rx, ry, rz = (float(v) for v in euler_deg)
    if rx or ry:
        xformable.AddRotateXYZOp().Set(Gf.Vec3f(rx, ry, rz))
    elif rz:
        xformable.AddRotateZOp().Set(rz)


def _world_transforms(
    joints: Sequence[str], local: Sequence[Gf.Matrix4d]
) -> list[Gf.Matrix4d]:
    world: dict[str, Gf.Matrix4d] = {}
    for joint, matrix in zip(joints, local, strict=True):
        parent = joint.rsplit("/", 1)[0] if "/" in joint else None
        world[joint] = matrix * world[parent] if parent else matrix
    return [world[j] for j in joints]


def _look_along(direction) -> Gf.Quatf:
    """Orientation turning a light's -Z onto direction."""
    d = Gf.Vec3d(*map(float, direction)).GetNormalized()
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, -1), d)
    q = rotation.GetQuat()
    return Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary()))


def _relpath(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(Path(path).resolve(), start.resolve())

"""A rigged render appearance and a matching set of ray proxies."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import people
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

from . import assets, avatar
from .daypack import FABRIC, daypack


def assign(actors: list[dict], file: Path, seed: int = 0):
    """Assign appearances explicitly, independent of scenario labels."""
    from .motion import ACTIONS

    roles = (
        assets.seeded_cast(actors, seed)
        if file.is_dir()
        else json.loads(file.read_text(encoding="utf-8"))
    )
    if isinstance(roles, list):
        roles = assets.seeded_cast(actors, seed, roles)
    unknown = roles.keys() - {a["name"] for a in actors}
    if unknown:
        raise ValueError(f"Unknown actors in {file}: {sorted(unknown)}")
    result = []
    for actor in actors:
        name = actor["name"]
        if name not in roles:
            result.append(actor)
            continue
        role = dict(roles[name])
        if actor.get("event") and actor["event"]["type"] != "fall":
            raise ValueError(f"{name}: unsupported event for this rig")
        if role.get("model") not in assets.MODELS:
            raise ValueError(f"{name}: unknown traveler model")
        if not (
            0.75 <= role.get("build", 1.0) <= 1.35 and 0 <= role.get("grey", 0.0) <= 1
        ):
            raise ValueError(f"{name}: build must be 0.75-1.35 and grey 0-1")
        actor = dict(actor)
        if "height_m" in role:
            height = role.pop("height_m")
            if not 1.0 <= height <= 2.2:
                raise ValueError(f"{name}: height_m must be 1.0-2.2")
            actor["scale"] = height / people.STANDARD_HEIGHT_M
        if "action" in role:
            if actor["kind"] != "stand" or actor.get("event"):
                raise ValueError(f"{name}: an action needs a free standing actor")
            action = role.pop("action")
            if (
                action.get("type") not in ACTIONS
                or not 0 <= action.get("start_s", -1) < math.inf
            ):
                raise ValueError(
                    f"{name}: expected one of {sorted(ACTIONS)} and start_s >= 0"
                )
            action.setdefault("duration_s", ACTIONS[action["type"]][1])
            if (
                not 0 < action["duration_s"] < math.inf
                or not isinstance(action.get("mirror", False), bool)
                or set(action) - {"type", "start_s", "duration_s", "mirror"}
            ):
                raise ValueError(f"{name}: invalid action fields")
            actor["activity"] = action
        if "fall_style" in role:
            if (
                not actor.get("event")
                or role.pop("fall_style") != "side"
                or "fall_capture" in role
            ):
                raise ValueError(
                    f"{name}: side fall requires a staged fall without a capture"
                )
            actor["event"] = dict(actor["event"], fall_style="side", duration_s=6.6)
        if "fall_capture" in role:
            from .capture import FPS, load

            event = actor.get("event")
            if (
                not event
                or event["type"] != "fall"
                or role.pop("fall_capture") != "90_18"
            ):
                raise ValueError(f"{name}: CMU 90_18 requires a staged fall")
            capture = load(file.parent / "avatars" / "90_18.bvh")
            actor["event"] = dict(
                event, capture=capture, duration_s=(len(capture[0]) - 1) / FPS
            )
        if "walk_in_s" in role:
            lead = role.pop("walk_in_s")
            act = actor.get("activity") or actor.get("event")
            if not act or not 0 < lead <= act["start_s"]:
                raise ValueError(f"{name}: walk_in_s must fit before the action")
            actor["walk_in_s"] = lead
        if role.pop("keyframes", False):
            from .keyframes import FILES, load

            field = "event" if actor.get("event") else "activity"
            act = actor.get(field, {})
            if (
                act.get("type") not in FILES
                or act.get("mirror")
                or "fall_style" in act
                or "capture" in act
                or "walk_in_s" in actor
            ):
                raise ValueError(
                    f"{name}: keyframes require an unmodified fall or kneeling_laces"
                )
            fall_seed = role.pop("fall_seed", None)
            track = load(act["type"], fall_seed)
            actor["walk_in_s"] = min(act["start_s"], -float(track[0][0]))
            actor[field] = dict(act, keyframes=track, duration_s=float(track[0][-1]))
            if fall_seed is not None:
                actor[field]["fall_seed"] = fall_seed
        if "pack" in role and role["pack"] not in FABRIC:
            raise ValueError(f"{name}: pack must be one of {sorted(FABRIC)}")
        if "skin" in role:
            skin = Path(role["skin"])
            if skin.name != role["skin"] or skin.suffix != ".usdz":
                raise ValueError(f"{name}: expected a local .usdz filename")
        if extra := set(role) - {"model", "build", "grey", "pack", "skin"}:
            raise ValueError(f"{name}: unknown appearance fields {sorted(extra)}")
        actor["appearance"] = role
        result.append(actor)
    return result


def _surface(writer, path, part, key):
    mesh = UsdGeom.Mesh.Define(writer.stage, path.AppendChild(part.name))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    points = Vt.Vec3fArray.FromNumpy(part.vertices.astype("f4"))
    mesh.CreatePointsAttr(points)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(part.faces), 3))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(part.faces.ravel()))
    # Faceted default normals make the same head look different on import.
    a, b, c = part.vertices[part.faces].transpose(1, 0, 2)
    normals = np.zeros_like(part.vertices)
    np.add.at(normals, part.faces, np.cross(b - a, c - a)[:, None, :])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    if part.name == "opacity":
        # Hair cards alternate directions. Bias normals toward the scalp to
        # avoid alternating strips of black and white in side light.
        radial = part.vertices - [0.018, 0.0, 1.58]
        radial[:, 2] = np.maximum(radial[:, 2], -0.04)
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
        side = np.where((radial * normals).sum(1) < 0, -1.0, 1.0)
        normals += 1.25 * radial * side[:, None]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f4")))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(part.uv)))
    binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
    binding.CreateJointIndicesPrimvar(False, 4).Set(
        Vt.IntArray.FromNumpy(part.joints.ravel())
    )
    binding.CreateJointWeightsPrimvar(False, 4).Set(
        Vt.FloatArray.FromNumpy(part.weights.ravel())
    )
    name = f"skin_{key}_{part.name}"
    texture = writer.path.parent / "avatars" / (name + ".png")
    part.color.save(texture)
    look = writer.material(
        name,
        (1, 1, 1),
        0.88 if part.name == "opacity" else 0.65,
        textures={"diffuseColor": texture},
        texture_metres=1.0,
    )
    writer.bind(mesh.GetPrim(), look)


def _reuse_skin(writer, target, package, key, selected):
    """Copy only the fitted surface of a T1 export, never its recorded motion."""
    import world

    src = Usd.Stage.Open(str(package))
    (person,) = src.GetPrimAtPath("/World/People").GetChildren()
    recipe = json.loads(person.GetCustomDataByKey("goodvision:appearance"))
    for field, default in (("model", None), ("pack", None), ("build", 1), ("grey", 0)):
        if recipe.get(field, default) != selected.get(field, default):
            raise ValueError(f"{package.name} was fitted with a different {field}")
    skeleton = person.GetChild("Skeleton")
    rig = target.GetParent().GetChild("Skeleton")
    for attr in ("joints", "bindTransforms"):
        if skeleton.GetAttribute(attr).Get() != rig.GetAttribute(attr).Get():
            raise ValueError(f"{package.name} uses a different skeleton")
    dest = writer.stage.GetRootLayer()
    meshes = list(person.GetChild("Appearance").GetChildren())
    if not meshes:
        raise ValueError(f"{package.name} has no fitted meshes")
    with ZipFile(package) as archive:
        for mesh in meshes:
            path = target.GetPath().AppendChild(mesh.GetName())
            if not Sdf.CopySpec(src.GetRootLayer(), mesh.GetPath(), dest, path):
                raise ValueError(f"Missing mesh {mesh.GetName()} in {package.name}")
            name = f"skin_{key}_{mesh.GetName()}"
            texture = writer.path.parent / "avatars" / f"{name}.png"
            mat = world.bound_look(mesh).GetPrim()
            image = mat.GetChild("diffuseColorTexture").GetAttribute("inputs:file")
            texture.write_bytes(archive.read(image.Get().path))
            shader = mat.GetChild("Surface")
            look = writer.material(
                name,
                (1, 1, 1),
                shader.GetAttribute("inputs:roughness").Get(),
                shader.GetAttribute("inputs:metallic").Get(),
                textures={"diffuseColor": texture},
                texture_metres=1,
            )
            writer.bind(writer.stage.GetPrimAtPath(path), look)


class TravelerBody(people.CapsuleBody):
    def __init__(self, folder: Path):
        self.folder = folder
        self.appearances = {}

    @staticmethod
    def shapes(actor):
        # Anchor the proxies on the same links as the surface. A pitched chest
        # must carry the head and shoulders with it even while the hips stay up.
        for joint, name, shape, centre, size, material, rgb in people.proxies(actor):
            x, y, z = centre
            if name in {"torso", "shoulders", "neck"}:
                joint = "chest"
            elif name in {"head", "hair"}:
                joint, centre = "head", (x, y, z - 0.535)
            elif name.startswith("shoe_"):
                joint, centre = "ankle_" + name[-1], (0.065, 0, -0.052)
                size = (0.135, 0.051, 0.038)
            elif name.startswith("hand_"):
                joint, centre = "wrist_" + name[-1], (x, y, z + 0.24)
            if name in {"torso", "hips"}:
                build = actor["appearance"].get("build", 1.0)
                size = (size[0] * build, size[1] * build, size[2])
            yield joint, name, shape, centre, size, material, rgb
        if "pack" in actor["appearance"]:
            yield (
                "chest",
                "pack",
                "box",
                (-0.2, 0.0, 0.25),
                (0.103, 0.16, 0.218),
                "cloth",
                (0.1, 0.2, 0.22),
            )

    def dress(self, writer, root, actor, bind, looks):
        super().dress(writer, root, actor, bind, looks)
        spec = actor["appearance"]
        if "activity" in actor:
            root.GetPrim().SetCustomDataByKey(
                "goodvision:activity", actor["activity"]["type"]
            )
        model = spec["model"]
        name = next(assets.files(model))
        prim = root.GetPrim()
        prim.ApplyAPI("GoodvisionProvenanceAPI")
        for attr, value in (
            ("assetId", model),
            ("assetSource", assets.SOURCE + name),
            ("licence", "MIT"),
        ):
            prim.GetAttribute("goodvision:" + attr).Set(value)
        prim.SetCustomDataByKey("goodvision:sha256", assets.MODELS[model][2])
        activity = actor.get("activity") or {}
        kneeling = activity.get("type") == "kneeling_laces" and "keyframes" in activity
        if "skin" not in spec:
            if kneeling:
                spec = dict(spec, blend_bends=True, kneeling=True)
            elif "fall_seed" in (actor.get("event") or {}):
                spec = dict(spec, blend_bends=True)
        recipe = json.dumps(spec, sort_keys=True)
        prim.SetCustomDataByKey("goodvision:appearance", recipe)
        scope = UsdGeom.Scope.Define(
            writer.stage, root.GetPath().AppendChild("Appearance")
        )
        scope.CreatePurposeAttr(UsdGeom.Tokens.render)
        if recipe in self.appearances:
            scope.GetPrim().GetReferences().AddInternalReference(
                self.appearances[recipe]
            )
            return
        self.appearances[recipe] = scope.GetPath()
        key = hashlib.sha256(recipe.encode()).hexdigest()[:16]
        folder = writer.path.parent / "avatars"
        folder.mkdir(exist_ok=True)
        license_file = folder / "LICENSE.md"
        if not license_file.exists():
            license_file.write_bytes((self.folder / "LICENSE.md").read_bytes())
        if "skin" in spec:
            _reuse_skin(writer, scope.GetPrim(), self.folder / spec["skin"], key, spec)
            return
        source, names, parts = avatar.unpack(self.folder / assets.archive(model))
        avatar.fit(parts, source, names, bind, spec.get("build", 1.0))
        if spec.get("blend_bends"):
            for part in parts:
                avatar.blend_bends(part, bind, kneeling=kneeling)
        if "pack" in spec:
            shirt = next(p for p in parts if p.name == "body")
            parts.append(daypack(shirt, bind, spec["pack"]))
        for part in parts:
            avatar.finish(part, spec.get("grey", 0.0))
            if len(part.faces):
                _surface(writer, scope.GetPath(), part, key)


def fit_contacts(prim, event):
    """Fit the recorded pose to the surface of the specific outfit in rig space."""
    if not event or event["type"] not in {"fall", "kneel", "kneeling_laces"}:
        return
    import world

    from .motion import ACTIONS, _fall, _idle, _kneel, _mirror

    cache = UsdSkel.Cache()
    root = UsdSkel.Root(prim)
    cache.Populate(root, Usd.PrimDefaultPredicate)
    skeleton = UsdSkel.Skeleton(prim.GetChild("Skeleton"))
    rig = cache.GetSkelQuery(skeleton)
    move, _, size = root.GetOrderedXformOps()
    parts = [
        (cache.GetSkinningQuery(p), UsdGeom.Mesh(p).GetPointsAttr().Get())
        for p in prim.GetChild("Appearance").GetChildren()
    ]

    def points(transforms):
        for query, rest in parts:
            vertices = Vt.Vec3fArray(rest)
            if not query.ComputeSkinnedPoints(transforms, vertices):
                raise ValueError(f"Unable to skin {prim.GetName()}")
            yield np.asarray(vertices)

    def measure(q):
        # Evaluate the contact pose independently of the recording's end.
        local = skeleton.GetRestTransformsAttr().Get()
        for i, rotation in enumerate(q.values()):
            local[i] = local[i].SetRotateOnly(Gf.Quatd(*map(float, rotation)))
        posed = UsdSkel.ConcatJointTransforms(rig.GetTopology(), local)
        transforms = Vt.Matrix4dArray(
            [
                b.GetInverse() * p
                for b, p in zip(rig.GetJointWorldBindTransforms(), posed, strict=True)
            ]
        )
        return np.vstack(list(points(transforms))).T.astype(float)

    keys = move.GetTimeSamples()
    attr = skeleton.GetPrim().GetChild("Motion").GetAttribute("rotations")
    scale = size.Get()[0]
    captured = "capture" in event
    keyed = "keyframes" in event
    if (
        captured
        or keyed
        or event.get("fall_style") == "side"
        or event["type"] == "kneeling_laces"
    ):
        # The scripted poses keep a point of support. Only the captured
        # slip has airborne frames, so preserve its height above the floor.
        if captured:
            prim.SetCustomDataByKey("goodvision:motionSource", "CMU 90_18")
        resting = False
        for t in keys:
            elapsed = world.seconds(t) - event["start_s"]
            if not keyed and (
                elapsed <= 0
                or (
                    event["type"] == "kneeling_laces" and elapsed >= event["duration_s"]
                )
            ):
                continue
            if not resting:
                transforms = rig.ComputeSkinningTransforms(t)
                floor = -scale * min(float(a[:, 2].min()) for a in points(transforms))
                resting = elapsed >= event["duration_s"]
            x, y, z = move.Get(t)
            move.Set(
                Gf.Vec3d(x, y, max(z, floor) if captured and not resting else floor), t
            )
        return
    if event["type"] == "kneel":
        # Match the trailing shoe, knee and fingertips to this outfit.
        turn = event.get("mirror")
        knee, toe, hand = 0.354, 0.19, 0.036
        for _ in range(3):
            q = _idle(0.0, 0.0)
            _, dz = _kneel(q, 2.15, knee, toe, hand)
            x, y, z = measure(_mirror(q) if turn else q)
            z += dz
            toe -= z[x < -0.21].min() - 0.001
            delta = z[abs(x) < 0.16].min() - 0.002
            knee += delta
            hand += delta + 0.004 - z[(x > 0.22) & (y > 0 if turn else y < 0)].min()
        for t in keys:
            u = (
                (world.seconds(t) - event["start_s"])
                / event["duration_s"]
                * ACTIONS["kneel"][1]
            )
            if not 0.59 < u < 3.51:
                continue
            q = _idle(0.0, 0.0)
            _, dz = _kneel(q, u, knee, toe, hand)
            if turn:
                q = _mirror(q)
            attr.Set(Vt.QuatfArray([world.quat(row) for row in q.values()]), t)
            x, y, _ = move.Get(t)
            move.Set(Gf.Vec3d(x, y, scale * dz), t)
        return

    # The prone pose extends along +X. Query its dressed surface in skeleton
    # space once, so thick clothes need not lift palms or shoes off the floor.
    q = _idle(0.0, 0.0)
    _fall(q, 1.14)
    x, _, z = measure(q)
    support = z[abs(x) < 0.45].min()
    palm = support - z[x > 0.45].min()
    toe = support - z[x < -0.66].min()
    settled = None
    for t in keys:
        u = (world.seconds(t) - event["start_s"]) / event["duration_s"]
        if u <= 0:
            continue
        if settled is None:
            if u > 0.60:
                q = _idle(0.0, 0.0)
                _fall(q, u, palm, toe)
                attr.Set(Vt.QuatfArray([world.quat(row) for row in q.values()]), t)
            transforms = rig.ComputeSkinningTransforms(t)
            low = min(float(a[:, 2].min()) for a in points(transforms))
            if u >= 1.13:
                settled = attr.Get(t), low
        else:
            rotations, low = settled
            attr.Set(rotations, t)
        pos = move.Get(t)
        move.Set(Gf.Vec3d(pos[0], pos[1], -scale * low), t)

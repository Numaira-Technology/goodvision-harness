"""Hang her T-shirt on the walk with a cloth simulation.

Skinned to the skeleton alone, Epic's shirt keeps the smooth shape it was fitted
in and looks inflated. The simulation runs in her own moving frame: at a steady
pace that changes nothing, and she can be put anywhere afterwards.
"""

import numpy as np

# Video frames in which she goes from the fitting pose into the walk, then more
# for the cloth to forget it.
BLEND, SETTLE = 14, 14
STEPS = 2  # Simulated frames per video frame, for the sake of the collisions.
# Blender's cloth takes a frame for 1/25 s.
CLOTH_FPS = 25
# Room for the waist of the trousers between skin and shirt, and how far off the
# skin the cloth starts. Closer than OUTER_M, the hips squeeze it upwards.
OUTER_M, START_M = 0.006, 0.013


def schedule(first, last, fps):
    """(time, share of the walking pose, video frame or None) for each step."""
    out = []
    for step in range(-(BLEND + SETTLE) * STEPS, (last - first) * STEPS + 1):
        frame = first + step / STEPS
        share = min(1.0, (step / STEPS + BLEND + SETTLE) / BLEND)
        whole = step >= 0 and step % STEPS == 0
        out.append((frame / fps, share, int(frame) if whole else None))
    return out


def collar(points, neck):
    """1 on the ribbed collar, 0 below. The rest of the shirt hangs from it."""
    points, neck = np.asarray(points, float), np.asarray(neck, float)
    away = np.linalg.norm(points[:, :2] - neck[:2], axis=1)
    near = np.clip((0.105 - away) / 0.02, 0, 1)
    return near * np.clip((points[:, 2] - neck[2] + 0.10) / 0.03, 0, 1)


def solid(skin, body, lowest):
    """A light copy of the skin to collide with, without legs and forearms.

    A forearm that brushes past the hem carries it up a little with every swing.
    """
    import bmesh
    from metahuman_local import hang

    out = skin.copy()
    out.data = skin.data.copy()
    out.hide_render = True
    body.users_collection[0].objects.link(out)
    parts = ("hand_", "lowerarm_")
    arms = [g.index for g in out.vertex_groups if g.name.startswith(parts)]
    work = bmesh.new()
    work.from_mesh(out.data)
    weights = work.verts.layers.deform.verify()
    gone = [
        v
        for v in work.verts
        if v.co.z < lowest or sum(v[weights].get(g, 0) for g in arms) > 0.5
    ]
    bmesh.ops.delete(work, geom=gone, context="VERTS")
    work.to_mesh(out.data)
    work.free()
    hang(out, body)
    thin = out.modifiers.new("Fewer", "DECIMATE")
    thin.ratio = 0.25
    out.modifiers.move(len(out.modifiers) - 1, 0)
    return out


def lift_off(shirt, skin, neck):
    """Start every point of the shirt but its collar clear of the body."""
    from metahuman_local import tree_of

    tree = tree_of(skin)
    fixed = collar([v.co for v in shirt.data.vertices], neck)
    for v, held in zip(shirt.data.vertices, fixed, strict=True):
        spot, normal, *_ = tree.find_nearest(v.co)
        out = (v.co - spot).dot(normal)
        if out < START_M:
            v.co += normal * (START_M - out) * (1 - held)


def simulate(walk, shirt, solids, frames, fps):
    """Vertex positions of the shirt in her frame, per video frame."""
    import bpy
    from mathutils import Matrix

    body = walk.body
    scene = bpy.data.scenes.new("Fitting")
    for obj in (shirt, *solids):
        scene.collection.objects.link(obj)
    points = np.array([v.co for v in shirt.data.vertices])
    pin = shirt.vertex_groups.new(name="Collar")
    neck = body.data.bones["neck_01"].head_local
    for i, weight in enumerate(collar(points, neck)):
        pin.add([i], float(weight), "REPLACE")
    for obj in solids:
        obj.modifiers.new("Solid", "COLLISION")
        obj.collision.thickness_outer = OUTER_M
        obj.collision.cloth_friction = 1
    modifier = shirt.modifiers.new("Cloth", "CLOTH")
    settings, contact = modifier.settings, modifier.collision_settings
    # Blender's own numbers for cotton.
    settings.mass = 0.3
    settings.tension_stiffness = settings.compression_stiffness = 15
    settings.shear_stiffness, settings.bending_stiffness = 15, 0.5
    settings.tension_damping = settings.compression_damping = 5
    settings.shear_damping, settings.bending_damping = 5, 0.5
    settings.quality = 8
    settings.time_scale = CLOTH_FPS / fps / STEPS
    settings.vertex_group_mass = "Collar"
    # Epic fits it closely. A size up gives the folds something to be made of.
    settings.shrink_min = -0.03
    contact.collision_quality = 3
    contact.distance_min = 0.002
    contact.use_self_collision = False
    plan = schedule(min(frames), max(frames), fps)
    modifier.point_cache.frame_start, modifier.point_cache.frame_end = 1, len(plan) + 1
    still = Matrix.Identity(4)
    for bone in body.pose.bones:
        bone.matrix_basis = still
    scene.frame_set(1)
    out = {}
    for step, (time, share, frame) in enumerate(plan, 2):
        walk.pose(time)
        if share < 1:
            for bone in body.pose.bones:
                bone.matrix_basis = still.lerp(bone.matrix_basis, share)
        # The clip changes feet with a jolt of 2 g. It would throw the hem up,
        # and friction would keep it there, higher with every step.
        rise = walk.at["pelvis"][2] - walk.joints["pelvis"][2]
        body.location.z = -rise * share
        scene.frame_set(step)
        if frame is not None:
            graph = scene.view_layers[0].depsgraph
            hung = shirt.evaluated_get(graph).data.vertices
            at = np.empty(len(hung) * 3, np.float32)
            hung.foreach_get("co", at)
            out[frame] = at.reshape(-1, 3)
    body.location.z = 0
    shirt.modifiers.remove(modifier)
    shirt.vertex_groups.remove(pin)
    for obj in solids:
        obj.modifiers.remove(obj.modifiers["Solid"])
    bpy.data.scenes.remove(scene)
    return out


def drape(walk, shirt, solids, frames, fps, path):
    """Simulated positions per frame, from the file if it already has them."""
    if path.is_file():
        with np.load(path) as saved:
            done = {int(k): saved[k] for k in saved.files}
        if set(frames) <= done.keys():
            return done
    done = simulate(walk, shirt, solids, frames, fps)
    away = max(np.linalg.norm(p, axis=1).max() for p in done.values())
    if not away < 2:
        raise ValueError(f"The shirt came off: a point is {away:.1f} m away")
    np.savez_compressed(path, **{str(k): v for k, v in done.items()})
    return done

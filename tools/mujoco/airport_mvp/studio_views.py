"""Level architectural cameras, anchored to the F-island column.

F01-F05 approximate the local survey contact sheet. Heights, yaw, focal
length and sensor shifts are estimates from image landmarks. A shifted
horizontal sensor keeps verticals parallel, including in portrait mode.
"""

import json
import math


def anchor_pos(parts):
    """Keep camera paths on the column grid as the desk and core move."""
    by_name = {p["name"]: p for p in parts}
    return by_name.get("column_0_2", by_name["island_5_pod_wall"])["pos"]


def cameras(parts):
    fx, fy, _ = anchor_pos(parts)
    result = {}

    def camera(name, x, y, z, yaw, focal, shift, aspect=9 / 16):
        result[name] = dict(
            eye=[fx + x, fy + y, z],
            target=[fx + x + math.sin(yaw), fy + y + math.cos(yaw), z],
            lens=focal,
            shift_y=shift,
            aspect=aspect,
        )

    camera("F04", -12.744, -15.629, 1.799, 0.27013, 18.083, 0.10321)
    camera("F03", -16.289, -16.087, 1.329, 0.78011, 17.287, 0.09763, 2 / 3)
    camera("F02", -12.696, -17.28, 1.806, 0.51086, 42.987, 0.23128, 4 / 3)
    camera("F01", -8.359, -14.674, 1.555, 0.535, 34.821, 0.103, 479 / 832)
    camera("F05", 14.81, 7.41, 1.652, -math.pi / 2 - 0.013, 12.16, 0.069)
    camera("edge", -6.6, -8.46, 1.55, math.atan2(6.9, 6.68), 27, 0.099)
    camera("walk", -11.38, -1.62, 1.56, math.atan2(10.38, 8.97), 22.1, 0.109)
    camera("low", -9.51, 6.3, 0.65, math.atan2(6.41, 6.27), 22.8, 0.131)
    camera("side", -8.85, 10, 1.63, math.atan2(7.85, -0.05), 27, 0.107)
    camera("atrium", -12.7, 26, 1.57, math.atan2(3.35, 22), 15.8, 0.133)
    return result


def load_track(path):
    """Validate the uncut concourse camera before starting Blender."""
    frames = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(frames, list) or len(frames) != 720:
        raise ValueError("Expected exactly 720 camera poses")
    for i, (pos, quat, fov) in enumerate(frames):
        if (
            len(pos) != 3
            or len(quat) != 4
            or not 0 < fov < 180
            or not all(math.isfinite(v) for v in (*pos, *quat))
            or abs(math.hypot(*quat) - 1) > 1e-5
        ):
            raise ValueError(f"Invalid camera pose at frame {i}")
    return frames


def across_bridge(fx, fy):
    """V13, 40.50 to 45 s. Fit four views, 1.5 s apart, with a smooth cubic."""
    # Offsets from the F head, followed by yaw from -Y and elevation.
    # This camera is provisional. The fourth column and the edge of
    # the opening still do not agree at all four timestamps.
    knots = (
        (104.544705, 67.203822, 4.945435, -0.4676701, -0.0727699),
        (99.667846, 57.820743, 4.936016, -0.4673265, -0.0715393),
        (93.406285, 41.547953, 4.902138, -0.4694293, -0.0743159),
        (86.686743, 30.753292, 5.009575, -0.4422516, -0.0748290),
    )
    frames = []
    for frame in range(55):
        t = frame / 18
        weights = [
            math.prod((t - j) / (i - j) for j in range(4) if j != i) for i in range(4)
        ]
        dx, dy, z, yaw, tilt = [
            sum(w * a for w, a in zip(weights, channel, strict=True))
            for channel in zip(*knots, strict=True)
        ]
        x, y = fx + dx, fy + dy
        aim = [x + 30 * math.sin(yaw), y - 30 * math.cos(yaw), z + 30 * math.tan(tilt)]
        frames.append([[x, y, z], aim, 28.4675423])
    return dict(fps=12, poses=frames)


def island_turn(fx, fy):
    """TVBS 12.5 to 16.0 seconds. Trial camera near the centre of the hall."""
    # Triples are yaw from +Y, elevation and roll, in radians. Deltas were
    # estimated from consecutive frame pairs, excluding the bottom third.
    # Use only the camera rotations. The original lens and island are unknown.
    angles = (
        (1.156937, 0.215715, -0.018303),
        (1.163572, 0.213990, -0.016118),
        (1.170829, 0.211978, -0.013995),
        (1.183287, 0.208738, -0.011022),
        (1.192409, 0.206436, -0.009246),
        (1.206957, 0.202557, -0.006814),
        (1.217225, 0.199662, -0.004974),
        (1.233959, 0.195058, -0.002059),
        (1.245417, 0.191687, -0.000399),
        (1.264201, 0.186495, 0.002449),
        (1.277231, 0.182888, 0.004072),
        (1.298549, 0.177528, 0.006446),
        (1.313464, 0.173876, 0.008114),
        (1.337433, 0.168257, 0.010539),
        (1.352878, 0.164582, 0.012386),
        (1.376937, 0.158889, 0.014834),
        (1.393032, 0.155206, 0.016725),
        (1.417976, 0.149894, 0.019137),
        (1.434092, 0.146508, 0.020629),
        (1.458760, 0.141581, 0.022111),
        (1.474760, 0.138372, 0.023117),
        (1.499000, 0.134000, 0.025000),
        (1.514688, 0.131163, 0.026308),
        (1.538137, 0.127215, 0.027767),
        (1.553303, 0.124910, 0.028883),
        (1.576125, 0.121775, 0.030021),
        (1.590461, 0.119862, 0.030816),
        (1.612484, 0.117384, 0.032585),
        (1.626352, 0.115674, 0.033076),
        (1.646059, 0.113607, 0.034167),
        (1.658633, 0.112021, 0.034853),
        (1.677109, 0.110087, 0.035604),
        (1.688902, 0.109221, 0.036410),
        (1.706301, 0.107844, 0.037018),
        (1.717422, 0.107309, 0.037638),
        (1.734029, 0.106632, 0.038487),
        (1.744680, 0.106076, 0.039157),
        (1.760751, 0.105506, 0.039801),
        (1.770846, 0.105178, 0.039966),
        (1.785710, 0.105006, 0.040408),
        (1.796406, 0.104752, 0.040524),
        (1.812630, 0.104082, 0.041231),
        (1.823622, 0.103231, 0.041659),
    )
    x, y, z = fx + 84.08, fy + 35.21, 1.646
    poses = []
    for yaw, tilt, _ in angles:
        poses.append(
            [
                [x, y, z],
                [x + math.sin(yaw), y + math.cos(yaw), z + math.tan(tilt)],
                48.46,
            ]
        )
    return dict(fps=12, poses=poses, rolls=[roll for _, _, roll in angles])


def kiosk_pass(fx, fy):
    """F06, calibrated centre pose and a synthetic 1.8 m lateral check."""
    yaw, tilt = 0.88878128, -0.00610315
    dx, dy = math.sin(yaw), math.cos(yaw)
    fov = math.degrees(2 * math.atan(276.75 / 422.55846))
    poses = []
    for i in range(-18, 19):
        x = fx - 19.610666 + i * 0.05 * dy
        y = fy - 9.325315 - i * 0.05 * dx
        z = 1.853926
        poses.append([[x, y, z], [x + dx, y + dy, z + math.tan(tilt)], fov])
    return dict(poses=poses, fps=12, aspect_y=0.75, shift_y=27.454046 / 738)


def well_tilt(fx, fy):
    """V02, 16.00-19.25 s. Use the D/E aisle for the roof comparison.

    The two check-in islands below do not match the left-hand enquiry desk
    in the footage. The central alignment would look into the near pier.
    """
    poses = []
    x, y, z = fx + 54 + 1.901, fy + 37.72, 1.65
    fov = math.degrees(2 * math.atan(127.5 / 377))
    for i in range(40):
        t = i / 12
        pitch = (
            0.563
            - 0.113 * t
            - 0.022 * t * t
            + 0.00576 * t * t * t
            + 0.029 * math.sin(math.pi * t / 3.25) ** 2
        )
        yaw = -0.055 + 0.011 * (t / 3.25) ** 3
        target = [x + math.sin(yaw), y - math.cos(yaw), z + math.tan(pitch)]
        poses.append([[x, y, z], target, fov])
    return dict(poses=poses, fps=12)


def inspection_paths(parts):
    """Camera hypotheses relative to the recorded F desk, in metres.

    The cross-aisle shot follows CNS DU3n3RYGOm4 from 8.50 to 12.50 s.
    The separate west path deliberately changes direction at 19 s.
    """
    fx, fy, _ = anchor_pos(parts)
    pan = []
    vertical_fov = math.degrees(2 * math.atan(360 / 910.6197385652572))
    tilt = 0.141
    for i in range(49):
        remaining = 1 - i / 48
        yaw = 1.0791863650200517 - 0.0007 * remaining
        x = fx - 20.94114575551134 + 0.076 * remaining
        y = fy - 18.85017047040597 - 0.128 * remaining
        target = [
            x + math.cos(tilt) * math.sin(yaw),
            y + math.cos(tilt) * math.cos(yaw),
            1.55 + math.sin(tilt),
        ]
        pan.append([[x, y, 1.55], target, vertical_fov])
    west = []
    for i in range(120):
        t = i / 4
        if t < 19:
            a = t / 19
            x = fx - 12.2 + 1.65 * a
            y = fy + 30 + t * 1.75
            target = [
                x + 3.52 + 5.43 * math.sin(a * math.pi),
                y + 19.44,
                7.632 - 2 * a + 7.8 * math.sin(a * math.pi) ** 2,
            ]
        else:
            a = (t - 19) / 11
            x = fx - 11.23 + 1.21 * a
            y = fy + 62.7 - (t - 19) * 1.785
            target = [fx - 3.55, y - 18.11, 6.11 + 4.24 * math.sin(a * math.pi)]
        west.append([[x, y, 1.64], target, 54])
    # Two short tracks on opposite sides. Look back under the canopy at
    # screen stems, belt height and the counter sides at the cut.
    counter = []
    for i in range(24):
        t = i / 23
        eye = [fx - 6.92 + 0.68 * t, fy + 1.4 + 4.4 * t, 1.56]
        target = [fx - 1.48, fy + 6.91 + 3.18 * t, 1.47]
        counter.append([eye, target, 44.82])
    for i in range(24):
        t = i / 23
        eye = [fx + 5.46 - 0.64 * t, fy + 9.4 - 5.8 * t, 1.48]
        target = [fx + 1.7, fy + 7.54 - 2.45 * t, 1.34]
        counter.append([eye, target, 46.38])
    # First two shots are virtual views from mezzanine height. Third
    # shot stays on the bridge. The last is a ground-level return.
    court = []
    for origin, travel, aim, pan_delta, fov in [
        (
            (-14.0, 44.06, 7.78),
            (7.7, 0.31),
            (12.55, 44.21, 7.47),
            (7.7, 1.36, 1.22),
            55.4,
        ),
        (
            (3.76, 69.65, 7.59),
            (12.0, -0.91),
            (25.61, 43.86, 3.14),
            (8.0, -8.36, 1.78),
            58.22,
        ),
        (
            (45.42, 54.41, 1.67),
            (5.18, -0.83),
            (31.688, 41.53, -1.46),
            (-1.59, 2.32, 6.99),
            56.1,
        ),
        (
            (12.27, 36.59, 1.62),
            (1.28, 3.1),
            (30.67, 51.99, 3.76),
            (1.65, -4.36, 3.14),
            57.77,
        ),
    ]:
        for i in range(32):
            t = i / 31
            eye = [
                fx + origin[0] + travel[0] * t,
                fy + origin[1] + travel[1] * t,
                origin[2],
            ]
            target = [
                fx + aim[0] + pan_delta[0] * t,
                fy + aim[1] + pan_delta[1] * t,
                aim[2] + pan_delta[2] * t,
            ]
            court.append([eye, target, fov])
    # Second CNS reference, 124 to 128 s. Keep the camera in front of
    # the gallery face throughout this elevated, uninterrupted track.
    ledge = []
    for i in range(49):
        t = i / 48
        x, y, z = fx - 9.47 + 7.68 * t, fy + 30.82 + 1.62 * t, 7.95
        azimuth, tilt = 0.547 + 0.079 * t, 0.101
        target = [
            x + math.cos(azimuth) * math.cos(tilt),
            y + math.sin(azimuth) * math.cos(tilt),
            z + math.sin(tilt),
        ]
        ledge.append([[x, y, z], target, 61.7])
    # Fixed reverse angles used to compare the roof and mid-level court.
    ridge = []
    for ex, ey, ez, tx, ty, tz, fov in (
        (-24, 54, 1.5, 0, 54, 13.6, 79),
        (-12, 54, 1.53, 4, 54, 26, 78),
        (-18, 54, 1.6, 20, 54, 6.8, 61),
        (90, 28, 1.55, 90, 64, 4.55, 54),
        (57, 80.82, 7.02, 55.88, 39, 4.02, 50),
        (90, 72, 1.55, 90, 32, 4.55, 52),
        (44.5, 29.5, 1.61, 44, 65, 6.9, 66),
    ):
        ridge.append([[fx + ex, fy + ey, ez], [fx + tx, fy + ty, tz], fov])
    # Orbit the printed glazing at eye level. This inspection has no
    # matching handheld recording. Use it to catch ends crossing the glass.
    shell = []
    for i in range(73):
        t = i / 72
        eye = [fx - 13.79 + 21.16 * t, fy + 34.63 + 3.992 * t, 1.66 + 0.26 * t]
        target = [fx - 1.86 + 5.51 * t, fy + 24.5 + 2.96 * t, 1.988]
        shell.append([eye, target, 48.91])
    # 12.75 to 15.75 s: nearly stationary, with a slight upward tilt.
    eave = []
    for i in range(37):
        t = i / 36
        yaw = 0.621 + 0.014 * t
        pitch = 0.208 + 0.005 * t**1.6
        x, y, z = fx - 9.16, fy - 7.23, 1.79
        target = [
            x + math.cos(pitch) * math.sin(yaw),
            y + math.cos(pitch) * math.cos(yaw),
            z + math.sin(pitch),
        ]
        eave.append([[x, y, z], target, 37.4])
    # Track along the loading slots as in YZp4P-v0DO4 at 23.75 s.
    # This is a view of a comparable bank, without a visible island ID.
    loading = []
    for i in range(25):
        t = i / 24
        # The close screen enters from the right while the far stations
        # barely move. Track toward the curved head with a fixed lens.
        x, y, z = fx - 8.885, fy + 0.995 - 1.81 * t, 3.103
        target = [
            x + 20 * math.sin(0.664),
            y + 20 * math.cos(0.664),
            z - 20 * math.tan(0.184),
        ]
        loading.append([[x, y, z], target, 21.47])
    # TVBS RDeuYR7sJZc, 33-38 s, after the dissolve. The nearest
    # fork passes through the frame before the roof fills the view.
    tilt_up = []
    for i in range(61):
        t = i / 60
        # Fit to the motion of roof bars above the lower-third caption.
        # At 35 s the tilt still dominates. Most yaw is in the last 3 s.
        # Both curves are estimates for a constant 40-degree vertical FOV.
        x, y, z = fx + 6.354483, fy + 41.952456, 1.67
        pitch_delta = t * (
            0.29660645 + t * (0.68452797 + t * (-0.80516706 + t * 0.26515152))
        )
        side_delta = t * (
            -0.02770591 + t * (-0.15818765 + t * (0.75660451 - t * 0.40501166))
        )
        angle = 0.31037 + pitch_delta * (40 / 42)
        azimuth = 0.623407 + side_delta * (40 / 42) / math.cos((0.31037 + angle) / 2)
        vector = [
            x + math.cos(azimuth) * math.cos(angle),
            y + math.sin(azimuth) * math.cos(angle),
            z + math.sin(angle),
        ]
        tilt_up.append([[x, y, z], vector, 40.0])
    # A five-second inspection along the E-F row. C08 and C10
    # constrain its shape, but there is no matching live camera move.
    self_service = []
    yaw = -1.072

    def by_row(u, v, z):
        return [
            fx + 15.42 + math.cos(yaw) * u - math.sin(yaw) * v,
            fy - 3.27 + math.sin(yaw) * u + math.cos(yaw) * v,
            z,
        ]

    for i in range(61):
        t = i / 60
        u = -5.43 + 8.24 * t
        eye = by_row(u, -2.74 - 0.56 * math.cos(2 * t - 1), 1.44)
        target = by_row(u + 2.66 - 2.75 * t, 0, 1.042)
        self_service.append([eye, target, 39.54])
    # V10: T1UNRnoUtJw, 26-30 s. The nearer pier sweeps left
    # while the cable-stayed ring remains just left of centre.
    enquiry = []
    pier_y = next(
        (p["pos"][1] for p in parts if p["name"] == "centre_cabinet"), fy + 17.54
    )
    fov = 40.0
    slope = math.tan(math.radians(fov / 2))
    focal = 9 / 32 / slope
    for i in range(49):
        t = i / 48
        y = pier_y + 6.21 - 2.156 * t
        z = 4.108 + 0.023 * t
        u = -2.216 - 2.095 * t - 0.13 * t**2
        x = fx + 90 + u
        theta = math.atan2(-u, y - (fy + 0.42)) - math.atan(0.046 / focal)
        aim = [x + math.tan(theta) * 34, y - 34, z + 0.021 * 34 * slope]
        enquiry.append([[x, y, z], aim, fov])
    # T1UNRnoUtJw at 35.50-40.33 s. Use the next aisle as a lighting
    # analogue. The recording does not identify the islands unambiguously.
    entrance = []
    # The central axis between C and D has the separate enquiry counter.
    # The apparent width of the sign grows slowly until 38 s. Follow
    # that acceleration with a fixed lens, then check the row ends at 40 s.
    fov = 54.0
    slope = math.tan(math.radians(fov / 2))
    # The source cuts away before 40.417 s. Keep the last two frames out.
    for i in range(59):
        t = i / 12
        distance = (5.36 - 0.948 * t - 0.071 * t**2) / slope
        x, y, z = fx + 126.54, fy + 17.45 + distance, 5.016 + 0.129 * t
        entrance.append([[x, y, z], [x - 3.64, y - 64, z + 3.59 * slope], fov])
    return {
        "bridge": across_bridge(fx, fy),
        "enquiry": dict(fps=12, poses=enquiry),
        "entrance": dict(fps=12, poses=entrance),
        "self_service": dict(fps=12, poses=self_service),
        "tilt_up": dict(fps=12, poses=tilt_up),
        "loading": dict(fps=12, poses=loading),
        "eave": dict(fps=12, poses=eave),
        "shell": dict(fps=12, poses=shell),
        "ledge": dict(fps=12, poses=ledge),
        "island_turn": island_turn(fx, fy),
        "well_tilt": well_tilt(fx, fy),
        "kiosk_pass": kiosk_pass(fx, fy),
        "ridge": dict(fps=1, poses=ridge),
        "court": dict(fps=8, poses=court),
        "pan": dict(fps=12, poses=pan),
        "west": dict(fps=4, poses=west),
        "counter": dict(fps=8, poses=counter),
    }

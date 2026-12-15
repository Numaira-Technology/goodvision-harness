"""Isaac Lab 2.3.2 / Isaac Sim 5.1 PhysX cross-check. Never sends hardware commands."""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from cell import (
    DT,
    ENDS,
    HZ,
    KD,
    KP,
    NAMES,
    PAD_OFFSET,
    PAD_SIZE,
    ROOT,
    TOTAL,
    URDF,
    fixture,
    start,
    vec,
    within,
)


def convert(out):
    """Resolve package URLs and match finger colliders to the local simulation."""
    robot = ET.parse(URDF)
    root = robot.getroot()
    root.remove(root.find("joint[@name='base_to_dummy']"))
    root.remove(root.find("link[@name='dummy_link']"))
    for mesh in root.iter("mesh"):
        file = ROOT / "assets/meshes" / Path(mesh.get("filename")).name
        if not file.is_file():
            raise FileNotFoundError(file)
        mesh.set("filename", file.as_posix())
    for name in ("link7", "link8"):
        link = root.find(f"link[@name='{name}']")
        for original in link.findall("collision"):
            link.remove(original)
        for pos, dim in [
            (PAD_OFFSET, PAD_SIZE),
            ([0, -0.043, 0.012], [0.028, 0.046, 0.012]),
        ]:
            col = ET.SubElement(link, "collision")
            ET.SubElement(col, "origin", xyz=vec(pos), rpy="0 0 0")
            ET.SubElement(ET.SubElement(col, "geometry"), "box", size=vec(dim))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "piper_cell.urdf"
    robot.write(path, encoding="utf-8", xml_declaration=True)
    return str(path)


def simulate(args, app):
    import isaaclab.sim as sim
    import numpy as np
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import (
        Articulation,
        ArticulationCfg,
        RigidObject,
        RigidObjectCfg,
    )
    from isaaclab.sim.converters import UrdfConverterCfg

    packet = json.loads(args.case.read_text(encoding="utf-8"))
    c = packet["station"]
    cmd = np.asarray(packet["commands"])
    if (
        packet["joints"] != NAMES
        or packet["rate"] != HZ
        or cmd.shape != (round(TOTAL * HZ) + 1, 8)
    ):
        raise ValueError("Incompatible joint packet")
    dest = args.case.resolve().parent / ("physx_" + args.case.stem)
    urdf = convert(dest)
    context = sim.SimulationContext(
        sim.SimulationCfg(
            dt=DT,
            device=args.device,
            render_interval=20,
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0
            ),
        )
    )
    context.set_camera_view(eye=[0.97, -0.9, 0.82], target=[0.22, 0, 0.21])
    sky = sim.DomeLightCfg(intensity=2400.0)
    sky.func("/World/Light", sky)
    coll = sim.CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
    for label, pos, size in fixture(c):
        mesh = sim.CuboidCfg(
            size=tuple(size),
            collision_props=coll,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.18, 0.37, 0.46)),
        )
        mesh.func("/World/" + label, mesh, translation=tuple(pos))
    drive = UrdfConverterCfg.JointDriveCfg
    spawn = sim.UrdfFileCfg(
        asset_path=urdf,
        fix_base=True,
        merge_fixed_joints=True,
        force_usd_conversion=True,
        usd_dir=str(dest / "usd"),
        self_collision=False,
        joint_drive=drive(gains=drive.PDGainsCfg(stiffness=0.0, damping=0.0)),
        rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True),
        collision_props=coll,
        articulation_props=sim.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
    )
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Piper",
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, c["base_mm"] * 0.001),
                joint_pos={k: float(v) for k, v in zip(NAMES, cmd[0], strict=True)},
            ),
            actuators={
                n: ImplicitActuatorCfg(
                    joint_names_expr=[n],
                    stiffness=float(KP[i]),
                    damping=float(KD[i]),
                    armature=0.01 if i < 3 else 0.002,
                    effort_limit_sim=100.0 if i < 6 else float(c["force_per_pad_N"]),
                )
                for i, n in enumerate(NAMES)
            },
        )
    )
    # One PhysX material per shell. Mu also affects table contact.
    mu = c["pad_mu"]
    part = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Part",
            spawn=sim.CuboidCfg(
                size=tuple(v * 0.001 for v in c["shell_mm"]),
                collision_props=coll,
                rigid_props=sim.RigidBodyPropertiesCfg(
                    disable_gravity=False, solver_position_iteration_count=16
                ),
                mass_props=sim.MassPropertiesCfg(mass=c["mass_g"] * 0.001),
                physics_material=sim.RigidBodyMaterialCfg(
                    static_friction=mu,
                    dynamic_friction=mu,
                    friction_combine_mode="multiply",
                    restitution=0.0,
                ),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(1.0, 0.43, 0.04)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(start(c))),
        )
    )
    context.reset()
    order = [NAMES.index(n) for n in robot.joint_names]
    if sorted(order) != list(range(8)):
        raise RuntimeError(str(robot.joint_names))
    targets = torch.tensor(cmd[:, order], dtype=torch.float32, device=context.device)
    robot.write_joint_state_to_sim(targets[:1], torch.zeros_like(targets[:1]))
    robot.reset()
    part.reset()
    samples = []
    for step in range(round(TOTAL / DT)):
        if not app.is_running():
            raise RuntimeError("Interrupted physics run")
        u = step * DT * HZ
        k = int(u)
        robot.set_joint_position_target(
            targets[k : k + 1].lerp(targets[k + 1 : k + 2], u - k)
        )
        robot.write_data_to_sim()
        context.step(render=not args.headless and step % 20 == 0)
        robot.update(DT)
        part.update(DT)
        if (step + 1) % 10 == 0:
            state = part.data.root_state_w[0].detach().cpu().numpy()
            if not np.isfinite(state).all():
                raise RuntimeError("Invalid PhysX state")
            t = (step + 1) * DT
            xyz = state[:3] * 1000
            err = float(np.linalg.norm(xyz[:2] - c["drop_mm"]))
            z = float(xyz[2] - c["shell_mm"][2] / 2)
            angle = float(np.rad2deg(2 * np.arccos(min(1.0, abs(float(state[3]))))))
            samples.append((t, *xyz, z, err, angle, float(np.linalg.norm(state[7:10]))))
    with (dest / "trace.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["s", "x_mm", "y_mm", "z_mm", "lift_mm", "xy_mm", "angle_deg", "speed_mps"]
        )
        w.writerows(samples)
    carry = min(r[4] for r in samples if ENDS[3] <= r[0] <= ENDS[4])
    ok = all(within(c, r[5], r[4], r[6]) and r[7] < 0.005 for r in samples[-25:])
    report = {
        "engine": "Isaac Lab / PhysX",
        "case": args.case.stem,
        "metric_scope": "Path and pose only. Check contacts separately.",
        "min_carry_mm": carry,
        "final_xy_mm": samples[-1][5],
        "pose_screen": bool(ok and carry >= 0.8 * c["lift_mm"]),
        "local_reference_xy_mm": packet["reference"]["xy_mm"],
    }
    (dest / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=ROOT / "outputs/nominal.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        simulate(args, launcher.app)
    finally:
        launcher.app.close()

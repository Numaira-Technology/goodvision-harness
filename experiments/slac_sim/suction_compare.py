"""Pinch vs suction cup on the same tool path, station 1 (目检放料).

1. Run PR #150's PiPER cell once (pad_mu 0.5, 4 N; passes at the 100 g default)
   and record the gripper
   pose, the shell pose and the close/open schedule every physics step.
2. Rebuild the same scene (table, trays, shell) with the arm removed and a mocap
   tool commanded to follow the recorded pose through a compliant weld. Three tools:
     pinch   - two force-controlled finger pads, same size/place/contact params as PR #150
     suction - one 20 mm cup on the shell's upward face, MuJoCo adhesion actuator
     hook    - parallel fingers with under-bottom lips (fixture relief assumed)
3. Sweep friction x force. The default 100 g grid agrees with the arm sweep
   on pass/fail labels, not on exact dynamics or continuous measurements.

Suction = shell stands mouth-down, cup on the bottom face (the face pointing up).
The shell is a rigid solid box: no cup compliance, no vacuum leak on wet/oily
surfaces, no thin-wall deformation. physics.py etc. are not modified.

    .venv/bin/python suction_compare.py   -> outputs/pinch_vs_suction_vs_hook_job1_100g.csv
"""

import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import physics
from cell import HZ
from stations import parameters
from workcycle import plan

MUS = [(0.5, "干"), (0.25, "湿"), (0.2, "带油"), (0.1, "带油"), (0.08, "带油")]
FORCES = {
    "pinch": [2, 3, 4, 5, 6, 7, 8, 9, 10],  # N per finger
    "suction": [0.5, 1, 1.5, 2, 3, 4, 6, 8, 10],  # N total effective vacuum hold
    "hook": [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8],  # N per finger (closing force only)
}
MODES = {"pinch": "两指夹大面", "suction": "吸盘吸底面", "hook": "托底钩仿形指"}
CUP_R, CUP_H = 0.009, 0.004  # 18 x 18 mm pad (~ area of a 20 mm round cup), 8 mm tall

# Hook finger (托底钩仿形指): each finger carries a plate down the large face and a
# lip that slides under the shell's bottom edge when the fingers close.
LIP_IN = 0.004  # lip reaches 4 mm under the bottom edge
LIP_T = 0.003  # lip thickness
LIP_GAP = 0.0005  # lip top sits 0.5 mm below the shell's bottom face when closed
PLATE_RECESS = 0.001  # plate face 1 mm behind the pad face: only the pad clamps


def hook_drop(rec):
    """Distance from pad centre down to the shell's bottom face at the moment of closing."""
    g = int(np.argmax(rec["close"]))
    Rt = Rotation.from_quat(rec["quat"][g], scalar_first=True).as_matrix()
    down = Rt.T @ np.array([0, 0, -1.0])
    bottom = Rt.T @ (rec["shell"][g] - rec["pos"][g]) + down * rec["shell_mm"][2] / 2000
    pad = rec["pads"][7]
    return float((pad[1].T @ (bottom - pad[0]))[1])


def hook_parts(size, drop):
    """Plate and lip boxes in the pad's own frame (x width, +y down, +z outward)."""
    w, h, t = size
    top, low = h, drop + LIP_GAP
    return [
        ("plate", (w, (low - top) / 2, t - PLATE_RECESS / 2),
         np.array([0, (top + low) / 2, PLATE_RECESS / 2])),
        ("lip", (w, LIP_T / 2, t + LIP_IN / 2),
         np.array([0, low + LIP_T / 2, -LIP_IN / 2])),
    ]


def capture_xml(c):
    seen = []
    orig = mj.MjModel.from_xml_string

    def grab(xml, *a, **k):
        seen.append(xml)
        return orig(xml, *a, **k)

    mj.MjModel.from_xml_string = grab
    try:
        m = physics.make_model(c)
    finally:
        mj.MjModel.from_xml_string = orig
    return m, seen[0]


def record(c):
    cmd = plan(c)
    m, xml = capture_xml(c)
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    d.qpos[:8] = cmd[0]
    d.ctrl[:] = cmd[0]
    mj.mj_forward(m, d)
    steps = int(((len(cmd) - 1) / (HZ * c["rate"]) + 0.8) / m.opt.timestep)
    tool, shell = m.body("gripper_base"), m.body("shell")
    rec = dict(pos=[], quat=[], close=[], shell=[], shellq=[])
    mid = (cmd[:, 6].max() + cmd[:, 6].min()) / 2
    for _ in range(steps):
        u = min(d.time * c["rate"] * HZ, len(cmd) - 1)
        lo = int(u)
        hi = min(lo + 1, len(cmd) - 1)
        d.ctrl[:] = cmd[lo] + (u - lo) * (cmd[hi] - cmd[lo])
        rec["pos"].append(d.xpos[tool.id].copy())
        rec["quat"].append(d.xquat[tool.id].copy())
        rec["close"].append(d.ctrl[6] < mid)
        rec["shell"].append(d.xpos[shell.id].copy())
        rec["shellq"].append(d.xquat[shell.id].copy())
        mj.mj_step(m, d)
    rec = {k: np.array(v) for k, v in rec.items()}
    # Pad geometry in the gripper frame, taken at the first step (fingers open).
    mj.mj_resetData(m, d)
    d.qpos[:8] = cmd[0]
    mj.mj_forward(m, d)
    R = d.xmat[tool.id].reshape(3, 3)
    pads = {}
    for k in (7, 8):
        g = m.geom(f"pad{k}").id
        pads[k] = (
            R.T @ (d.geom_xpos[g] - d.xpos[tool.id]),
            R.T @ d.geom_xmat[g].reshape(3, 3),
            m.geom_size[g].copy(),
        )
    rec["pads"] = pads
    rec["xml"] = xml
    rec["dt"] = m.opt.timestep
    rec["shell_mm"] = c["shell_mm"]
    # The reference pinch may drop the shell at another mass/friction setting.
    # Score against the intended destination, never its observed endpoint.
    rec["goal"] = np.array([*c["drop_mm"], c["shell_mm"][2] / 2]) / 1000
    return rec


def quat(Rm):
    return " ".join(f"{v:.9g}" for v in Rotation.from_matrix(Rm).as_quat(scalar_first=True))


def vec(v):
    return " ".join(f"{x:.9g}" for x in v)


def build(rec, mode, mu, force):
    root = ET.fromstring(rec["xml"])
    world = root.find("worldbody")
    world.remove(world.find("body[@name='base_link']"))
    for tag in ("actuator", "asset", "contact", "equality", "sensor"):
        for el in root.findall(tag):
            root.remove(el)
    # A mocap body has no velocity, so pads on it cannot drag the shell by friction.
    # Drive a free, gravity-compensated tool body through a stiff weld instead.
    p0, q0 = vec(rec["pos"][0]), vec(rec["quat"][0])
    ET.SubElement(world, "body", name="target", mocap="true", pos=p0, quat=q0)
    tool = ET.SubElement(world, "body", name="tool", pos=p0, quat=q0, gravcomp="1")
    ET.SubElement(tool, "freejoint", name="tool_free")
    ET.SubElement(tool, "inertial", pos="0 0 0", mass=".5", diaginertia="1e-3 1e-3 1e-3")
    eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "weld", body1="tool", body2="target", relpose="0 0 0 1 0 0 0", solref=".002 1")
    act = ET.SubElement(root, "actuator")
    pad = dict(
        friction=f"{mu} .002 .0001", priority="2", condim="4",
        solref=".003 1", solimp=".95 .99 .001",
    )
    if mode in ("pinch", "hook"):
        p7, p8 = rec["pads"][7][0], rec["pads"][8][0]
        axis = (p8 - p7) / np.linalg.norm(p8 - p7)
        for k, sign in ((7, 1), (8, -1)):
            rel, Rm, size = rec["pads"][k]
            f = ET.SubElement(tool, "body", name=f"finger{k}", pos=vec(rel), gravcomp="1")
            ET.SubElement(f, "inertial", pos="0 0 0", mass=".02", diaginertia="1e-6 1e-6 1e-6")
            ET.SubElement(
                f, "joint", name=f"slide{k}", type="slide", axis=vec(sign * axis),
                range="-.005 .03", limited="true", damping="8", armature=".01",
            )
            ET.SubElement(f, "geom", name=f"pad{k}", type="box", size=vec(size), quat=quat(Rm), **pad)
            if mode == "hook":
                for part, sz, off in hook_parts(size, hook_drop(rec)):
                    # No tray collision: the trays need relief slots for the lips.
                    ET.SubElement(f, "geom", name=f"{part}{k}", type="box", size=vec(sz),
                                  pos=vec(Rm @ off), quat=quat(Rm), contype="0",
                                  conaffinity="0", rgba=".12 .4 .7 1")
                    ET.SubElement(root.find("contact") if root.find("contact") is not None
                                  else ET.SubElement(root, "contact"), "pair",
                                  geom1=f"{part}{k}", geom2="shell", condim="4",
                                  friction=f"{mu} {mu} .002 .0001 .0001",
                                  solref=".003 1", solimp=".95 .99 .001")
            ET.SubElement(act, "motor", name=f"m{k}", joint=f"slide{k}", ctrlrange=f"-2 {force}", ctrllimited="true")
        # Couple the fingers (symmetric parallel gripper). Two free sliders would let
        # the shell drift sideways along the closing axis under transfer acceleration.
        ET.SubElement(eq, "joint", joint1="slide7", joint2="slide8", polycoef="0 1 0 0 0")
    else:
        # Place the cup on the shell's upward face at the moment the tool closes.
        g = int(np.argmax(rec["close"]))
        top = rec["shell"][g] + np.array([0, 0, rec["shell_mm"][2] / 2000])
        cup_w = top + np.array([0, 0, CUP_H - 0.0003])
        Rt = Rotation.from_quat(rec["quat"][g], scalar_first=True).as_matrix()
        ET.SubElement(
            tool, "geom", name="cup", type="box", size=f"{CUP_R} {CUP_R} {CUP_H}",
            pos=vec(Rt.T @ (cup_w - rec["pos"][g])), quat=quat(Rt.T),
            margin=".003", gap=".003", rgba=".1 .55 .85 1", **pad,
        )
        ET.SubElement(act, "adhesion", name="vac", body="tool", ctrlrange="0 1", gain=str(force))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def run(rec, mode, mu, force, lift_mm, model=None):
    m = model or build(rec, mode, mu, force)
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    d.mocap_pos[0] = rec["pos"][0]
    d.mocap_quat[0] = rec["quat"][0]
    a = m.jnt_qposadr[m.joint("tool_free").id]
    d.qpos[a:a + 3] = rec["pos"][0]
    d.qpos[a + 3:a + 7] = rec["quat"][0]
    mj.mj_forward(m, d)
    sid = m.body("shell").id
    tid = m.body("tool").id
    z0 = rec["shell"][0][2]
    rel_ref, slip, rise = None, 0.0, 0.0
    on_since = None
    shell_geom = m.geom("shell").id
    target_geom = m.geom("target").id
    shell_dof = m.jnt_dofadr[m.body_jntadr[sid]]
    settle_steps = max(1, round(0.25 / m.opt.timestep))
    stable = True
    for i in range(len(rec["close"])):
        d.mocap_pos[0] = rec["pos"][i]
        d.mocap_quat[0] = rec["quat"][i]
        on = rec["close"][i]
        if mode in ("pinch", "hook"):
            d.ctrl[:] = force if on else -2
        else:
            d.ctrl[0] = 1.0 if on else 0.0
        on_since = (on_since if on_since is not None else i) if on else None
        mj.mj_step(m, d)
        # Slip is measured against the tool body itself, not the commanded path.
        Rt = d.xmat[tid].reshape(3, 3)
        rel = Rt.T @ (d.xpos[sid] - d.xpos[tid])
        # Slip reference once the tool has started lifting (shell off the tray).
        if on and on_since is not None and rec["pos"][i][2] - rec["pos"][on_since][2] > 0.005:
            if rel_ref is None:
                rel_ref = rel
            # Only while airborne: pressing the shell onto the drop tray is not slip.
            if (d.xpos[sid][2] - z0) * 1000 > 10:
                slip = max(slip, np.linalg.norm(rel - rel_ref) * 1000)
            rise = max(rise, (d.xpos[sid][2] - z0) * 1000)
        if i >= len(rec["close"]) - settle_steps:
            # Landing must be released, supported and stationary for the final
            # 250 ms. XY alone also accepts a shell that fell onto the table.
            supported = False
            touching_tool = False
            for contact in d.contact:
                geoms = set(contact.geom)
                if shell_geom not in geoms:
                    continue
                supported |= target_geom in geoms and contact.dist <= 0
                other = next((g for g in geoms if g != shell_geom), shell_geom)
                owner = m.geom_bodyid[other]
                while owner and owner != tid:
                    owner = m.body_parentid[owner]
                touching_tool |= owner == tid and contact.dist <= 0
            delta = (d.xpos[sid] - rec["goal"]) * 1000
            angle = np.degrees(2 * np.arccos(min(1, abs(d.xquat[sid][0]))))
            velocity = d.qvel[shell_dof:shell_dof + 6]
            stable &= bool(
                not on and supported and not touching_tool
                and np.linalg.norm(delta[:2]) < 3 and abs(delta[2]) < 1
                and angle < 3 and np.linalg.norm(velocity[:3]) < 0.005
                and np.linalg.norm(velocity[3:]) < 0.1
            )
    xy = np.linalg.norm(d.xpos[sid][:2] - rec["goal"][:2]) * 1000
    q = d.xquat[sid]
    tilt = np.degrees(2 * np.arccos(min(1, abs(q[0]))))
    lifted = rise >= 0.9 * lift_mm
    passed = bool(lifted and slip < 2 and stable)
    reasons = []
    if not lifted:
        reasons.append("未提起/掉件")
    elif slip >= 2:
        reasons.append("明显滑移")
    if not stable:
        reasons.append("未稳定落位")
    return dict(
        passed=passed, reason="、".join(reasons) or "通过",
        lift_mm=round(rise, 2), slip_mm=round(slip, 3),
        place_err_mm=round(xy, 2), tilt_deg=round(tilt, 2),
        placed=stable,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=int, default=1)
    p.add_argument("--mass", type=float, default=100)
    p.add_argument("--modes", default="pinch,suction,hook")
    a = p.parse_args()
    c = parameters(dict(job=a.job, pad_mu=0.5, force_per_pad_N=4.0, mass_g=a.mass)) | dict(arm="piper")
    rec = record(c)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    modes = a.modes.split(",")
    path = out / f"{'_vs_'.join(modes)}_job{a.job}_{a.mass:g}g.csv"
    rows = []
    for mode in modes:
        for mu, label in MUS:
            for f in FORCES[mode]:
                r = run(rec, mode, mu, float(f), c["lift_mm"])
                rows.append(dict(方式=MODES[mode], 表面=label, mu=mu, 力_N=f,
                                 力的含义="吸盘有效吸附力(合计)" if mode == "suction" else "每指夹紧力", **r))
                print(f"{mode:7} mu={mu:<5} F={f:>2}N  {r['reason']:10} "
                      f"lift={r['lift_mm']:6.1f} slip={r['slip_mm']:6.2f} place={r['place_err_mm']:5.2f}",
                      flush=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", path.resolve())


if __name__ == "__main__":
    main()

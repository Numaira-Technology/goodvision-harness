"""Open one Slac station in the MuJoCo 3D viewer with a chosen pad friction and grip force.

macOS needs mjpython for the passive viewer:
    .venv/bin/mjpython view_grasp.py --job 1 --mu 0.25 --force 4

Suction mode (cup on the shell's upward face, shell mouth-down, fingers held open):
    .venv/bin/mjpython view_grasp.py --mode suction --mu 0.08 --vac 2

Hook-finger mode (托底钩仿形指: plate down each large face, 4 mm lip under the bottom
edge; trays assumed slotted for the lips):
    .venv/bin/mjpython view_grasp.py --mode hook --mu 0.08 --force 0.5

Keys in the viewer window: Space pause/resume, R restart the cycle.
Mouse: left-drag rotate, right-drag pan, scroll zoom, double-click to select a body,
Ctrl + right-drag to push the selected body.
"""

import argparse
import math
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import mujoco.viewer
import numpy as np
from cell import HZ, TOTAL
from physics import make_model
from stations import RETURN, parameters, slots
from scipy.spatial.transform import Rotation
from workcycle import plan

JOBS = {1: "目检放料", 2: "清洗机接料", 3: "清洗机放料"}

# Light look for screenshots, injected only here; physics.py is untouched.
# The floor plane sits below the table and takes no part in contacts.
LIGHT_LOOK = """
  <visual>
    <headlight ambient=".45 .45 .45" diffuse=".55 .55 .55" specular=".1 .1 .1"/>
    <rgba haze=".97 .97 .97 1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="sky_light" type="skybox" builtin="flat" rgb1=".97 .97 .97"
             rgb2=".97 .97 .97" width="16" height="16"/>
    <texture name="floor_light" type="2d" builtin="checker" rgb1=".99 .99 .99"
             rgb2=".93 .93 .93" width="256" height="256"/>
    <material name="floor_light" texture="floor_light" texrepeat="8 8" reflectance="0"
              emission=".6"/>
  </asset>
"""
FLOOR = (
    '<worldbody><light pos=".3 0 1.5" dir="0 0 -1" diffuse=".5 .5 .5"/>'
    '<geom name="floor_view" type="plane" size="2 2 .01" pos="0 0 -.06"'
    ' material="floor_light" contype="0" conaffinity="0"/>'
)
_compile = mj.MjModel.from_xml_string


def light_model(c, extra=None, dark=False):
    def patched(xml, *args, **kw):
        if extra:
            xml = extra(xml)
        if dark:
            return _compile(xml, *args, **kw)
        xml = xml.replace("<worldbody>", FLOOR, 1).replace(
            "</mujoco>", LIGHT_LOOK + "</mujoco>", 1
        )
        return _compile(xml, *args, **kw)

    mj.MjModel.from_xml_string = patched
    try:
        m = make_model(c)
    finally:
        mj.MjModel.from_xml_string = _compile
    # Display colours only; rgba has no effect on contacts or dynamics.
    for i in range(m.ngeom):
        n = m.geom(i).name
        if n.startswith("shell"):
            m.geom_rgba[i] = [0.93, 0.45, 0.1, 1]  # workpiece: orange
        elif n.startswith("pad") or n == "cup":
            m.geom_rgba[i] = [0.1, 0.55, 0.85, 1]  # finger pads: blue
        elif n.startswith(("link", "base", "gripper", "back", "cup_stem")):
            m.geom_rgba[i] = [0.32, 0.34, 0.38, 1]  # arm: dark grey
        elif n == "table":
            m.geom_rgba[i] = [0.8, 0.74, 0.64, 1]  # bench: light wood
        elif n != "floor_view":
            m.geom_rgba[i] = [0.55, 0.6, 0.66, 1]  # trays, baskets, riser
    return m


def soft_pads(ms, depth_mm):
    """XML transform: softer finger-pad contact (rigid default is solref .003, width 1 mm).

    ms: contact time constant (bigger = softer). depth_mm: compression range over which
    the pad stiffens (solimp width). Friction limit mu*N is unchanged by softness.
    """

    def patch(xml):
        root = ET.fromstring(xml)
        for gm in root.iter("geom"):
            if gm.get("name") in ("pad7", "pad8"):
                if ms:
                    gm.set("solref", f"{ms / 1000:g} 1")
                if depth_mm:
                    gm.set("solimp", f".9 .99 {depth_mm / 1000:g}")
        return ET.tostring(root, encoding="unicode")

    return patch


def chain(*fs):
    fs = [f for f in fs if f]
    return (lambda x: [x := f(x) for f in fs][-1] if fs else x) if fs else None


def _v(x):
    return " ".join(f"{v:.9g}" for v in x)


def suction_patch(c, a):
    """Return an XML transform that turns the PiPER gripper into a suction tool.

    The cup hangs below gripper_base so that its face meets the shell's upward
    face exactly where the planned grasp pose puts the tool. Finger pads stop
    colliding; the fingers stay open. Optional cup compliance: a spring along the
    cup axis (soft lip) and a stiff-ish ball joint (tilt).
    """
    from suction_compare import CUP_H, CUP_R, record

    rec = record(c | dict(pad_mu=0.5, force_per_pad_N=4.0))
    g = int(np.argmax(rec["close"]))
    Rt = Rotation.from_quat(rec["quat"][g], scalar_first=True).as_matrix()
    top = rec["shell"][g] + np.array([0, 0, c["shell_mm"][2] / 2000])
    cup = top + np.array([0, 0, CUP_H - 0.0005])
    rel = Rt.T @ (cup - rec["pos"][g])
    stem = (Rt.T @ (cup + [0, 0, 0.07] - rec["pos"][g]), Rt.T @ (cup + [0, 0, CUP_H] - rec["pos"][g]))
    q = Rotation.from_matrix(Rt.T).as_quat(scalar_first=True)

    def patch(xml):
        root = ET.fromstring(xml)
        for gm in root.iter("geom"):
            if gm.get("name", "").startswith(("pad", "back")):
                gm.set("contype", "0")
                gm.set("conaffinity", "0")
        gb = next(b for b in root.iter("body") if b.get("name") == "gripper_base")
        ET.SubElement(gb, "geom", name="cup_stem", type="cylinder", size=".004",
                      fromto=_v(stem[0]) + " " + _v(stem[1]), contype="0", conaffinity="0")
        cb = ET.SubElement(gb, "body", name="cup_body", pos=_v(rel), quat=_v(q))
        ET.SubElement(cb, "inertial", pos="0 0 0", mass=".01", diaginertia="1e-6 1e-6 1e-6")
        if a.cup_k > 0:
            ET.SubElement(cb, "joint", name="cup_z", type="slide", axis="0 0 1",
                          stiffness=str(a.cup_k), damping="3", armature=".001",
                          range="-.006 .006", limited="true")
        if a.cup_rot_k > 0:
            ET.SubElement(cb, "joint", name="cup_tilt", type="ball",
                          stiffness=str(a.cup_rot_k), damping=".02", armature=".001")
        ET.SubElement(
            cb, "geom", name="cup", type="box", size=f"{CUP_R} {CUP_R} {CUP_H}",
            friction=f"{a.mu} .002 .0001", priority="2", condim="4",
            solref=".003 1", solimp=".95 .99 .001", margin=".003", gap=".003",
        )
        act = root.find("actuator")
        ET.SubElement(act, "adhesion", name="vac", body="cup_body",
                      ctrlrange="0 1", gain=str(a.vac))
        return ET.tostring(root, encoding="unicode")

    return patch


def hook_patch(c):
    """Return an XML transform that adds a plate + under-bottom lip to each finger."""
    from physics import PAD_OFFSET, PAD_SIZE
    from suction_compare import hook_drop, hook_parts, record

    drop = hook_drop(record(c | dict(pad_mu=0.5, force_per_pad_N=4.0)))
    size = np.array(PAD_SIZE) / 2

    def patch(xml):
        root = ET.fromstring(xml)
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for k in (7, 8):
            body = next(b for b in root.iter("body") if b.find(f"geom[@name='pad{k}']") is not None)
            for part, sz, off in hook_parts(size, drop):
                ET.SubElement(body, "geom", name=f"{part}{k}", type="box", size=_v(sz),
                              pos=_v(np.array(PAD_OFFSET) + off), contype="0",
                              conaffinity="0", rgba=".12 .4 .7 1")
                ET.SubElement(contact, "pair", geom1=f"{part}{k}", geom2="shell", condim="4",
                              friction=f"{c['pad_mu']} {c['pad_mu']} .002 .0001 .0001",
                              solref=".003 1", solimp=".95 .99 .001")
        return ET.tostring(root, encoding="unicode")

    return patch


def frame_gripper(m, d, cam):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.body("shell").xpos + [0, 0, 0.05]
    cam.distance = 0.75
    cam.azimuth = 140
    cam.elevation = -22


def save_shot(m, d, path, camera=None):
    from PIL import Image

    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1600)
    m.vis.global_.offheight = max(m.vis.global_.offheight, 1000)
    r = mj.Renderer(m, 1000, 1600)
    try:
        cam = camera
        if cam is None:
            cam = mj.MjvCamera()
            frame_gripper(m, d, cam)
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(path)
    finally:
        r.close()
    print(f"截图已保存：{path}（t={d.time:.2f}s）", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--mu", type=float, default=0.55, help="指垫与壳体摩擦系数 pad_mu")
    p.add_argument("--force", type=float, default=4.0, help="每指夹力 force_per_pad_N，0.5-10")
    p.add_argument("--mass", type=float, default=100, help="工件质量 g")
    p.add_argument("--count", type=int, default=1, help="目检放料连续件数 1-3")
    p.add_argument("--carrier", type=int, default=0, help="1 = 带柄子篮（工位 2、3）")
    p.add_argument("--arm", default="piper", help="piper / elite / jaka / aubo / cs612")
    p.add_argument("--rate", type=float, default=1.0, help="动作倍率 0.5-1.6")
    p.add_argument("--dark", action="store_true", help="用 MuJoCo 默认的深色背景")
    p.add_argument("--shot", help="第一轮在 --shot-at 秒时按查看器视角存 PNG")
    p.add_argument("--shot-at", type=float, default=2.8)
    p.add_argument("--mode", choices=["pinch", "suction", "hook"], default="pinch",
                   help="pinch = 两指夹大面；suction = 吸盘吸底面（口部朝下）；hook = 托底钩仿形指")
    p.add_argument("--vac", type=float, default=4.0, help="吸盘有效吸附力合计 N（suction）")
    p.add_argument("--vac-ms", type=float, default=150, help="抽真空到满吸力的时间 ms")
    p.add_argument("--cup-k", type=float, default=400, help="吸盘软唇轴向刚度 N/m，0 = 刚性")
    p.add_argument("--cup-rot-k", type=float, default=0.5, help="吸盘摆动刚度 N·m/rad，0 = 刚性")
    p.add_argument("--pad-ms", type=float, default=0,
                   help="软指垫：接触时间常数 ms，越大越软（刚性默认 3）")
    p.add_argument("--pad-depth", type=float, default=0,
                   help="软指垫：可压缩深度 mm（刚性默认 1）")
    p.add_argument("--headless", action="store_true", help="不开窗口，跑一轮打印结果")
    a = p.parse_args()

    body = dict(
        job=a.job,
        pad_mu=a.mu,
        force_per_pad_N=a.force,
        mass_g=a.mass,
        count=a.count,
        carrier=a.carrier,
        rate=a.rate,
    )
    c = parameters(body) | dict(arm=a.arm)
    cmd = plan(c)
    suction = a.mode == "suction"
    hook = a.mode == "hook"
    if (suction or hook) and (a.count != 1 or a.carrier):
        p.error("吸盘、托底钩模式目前只做单件、不带篮（--count 1 --carrier 0）")
    extra = chain(suction_patch(c, a) if suction else None,
                  hook_patch(c) if hook else None,
                  soft_pads(a.pad_ms, a.pad_depth) if (a.pad_ms or a.pad_depth) else None)
    m = light_model(c, extra, dark=a.dark)
    d = mj.MjData(m)
    vac = m.actuator("vac").id if suction else None
    mid = (cmd[:, 6].max() + cmd[:, 6].min()) / 2
    level = [0.0]
    n = len(slots(c))
    duration = ((n - 1) * (TOTAL + RETURN) + TOTAL) / c["rate"]
    if a.shot and (not math.isfinite(a.shot_at) or not 0 <= a.shot_at <= duration):
        p.error(f"--shot-at must be within the first cycle (0–{duration:g} seconds)")
    pads = {m.geom(f"pad{k}").id for k in (7, 8)}
    lips = {m.geom(f"lip{k}").id for k in (7, 8)} if hook else set()
    shells = {
        i for i in range(m.ngeom) if m.geom(i).name.startswith("shell")
    }

    def target(t):
        u = min(t * c["rate"] * HZ, len(cmd) - 1)
        lo = int(u)
        hi = min(lo + 1, len(cmd) - 1)
        return cmd[lo] + (u - lo) * (cmd[hi] - cmd[lo])

    def reset():
        mj.mj_resetData(m, d)
        d.qpos[:8] = cmd[0]
        d.ctrl[:8] = cmd[0]
        level[0] = 0.0
        mj.mj_forward(m, d)

    def step():
        t = target(d.time)
        d.ctrl[:8] = t
        if suction:
            on = t[6] < mid
            d.ctrl[6:8] = cmd[0][6:8]  # fingers stay open
            dt = m.opt.timestep
            level[0] = min(1.0, level[0] + dt / max(a.vac_ms / 1000, dt)) if on else max(0.0, level[0] - dt / 0.03)
            d.ctrl[vac] = level[0]
        mj.mj_step(m, d)

    def status():
        z = d.body("shell").xpos[2] * 1000 - c["shell_mm"][2] / 2
        if suction:
            return f"t={d.time:5.2f}s  真空 {level[0] * 100:4.0f}%（{level[0] * a.vac:4.2f} N）  工件抬高 {z:6.1f} mm"
        held = f"  钩托力 {grip_force(lips):5.2f} N" if hook else ""
        return f"t={d.time:5.2f}s  指垫法向力合计 {grip_force():5.2f} N{held}  工件抬高 {z:6.1f} mm"

    state = dict(paused=False, restart=False)

    def keys(code):
        if code == 32:
            state["paused"] = not state["paused"]
        elif code in (82, 114):
            state["restart"] = True

    def grip_force(which=pads):
        f = np.empty(6)
        total = 0.0
        for i, con in enumerate(d.contact):
            g = set(con.geom)
            if g & which and g & shells:
                mj.mj_contactForce(m, d, i, f)
                total += f[0]
        return total

    how = (f"吸盘吸底面 · 吸附 {a.vac} N · 抽真空 {a.vac_ms:g} ms · 软唇 {a.cup_k:g} N/m"
           if suction else ("托底钩仿形指" if hook else "两指夹") + f" · 每指 {a.force} N"
           + (f" · 软垫 {a.pad_ms or 3:g} ms / {a.pad_depth or 1:g} mm" if (a.pad_ms or a.pad_depth) else ""))
    print(
        f"{JOBS[a.job]} · {a.arm} · {how} · μ={a.mu} · {a.mass:g} g"
        f" · 一轮 {duration:.1f} s。空格暂停，R 重来。",
        flush=True,
    )
    reset()
    if a.headless:
        peak = pen = 0.0
        while d.time < duration + 0.5:
            step()
            if a.shot and d.time >= a.shot_at:
                save_shot(m, d, a.shot)
                a.shot = None
            lift = d.body("shell").xpos[2] * 1000 - c["shell_mm"][2] / 2
            peak = max(peak, lift)
            if not suction and lift > 10:
                pen = max([pen] + [-d.contact[i].dist for i in range(d.ncon)
                                   if set(d.contact[i].geom) & pads])
            if abs(d.time % 0.5) < m.opt.timestep / 2:
                print(status(), flush=True)
        if not suction:
            print(f"搬运中指垫最大压入 {pen * 1000:.2f} mm")
        end = d.body("shell").xpos
        print(f"最高抬起 {peak:.1f} mm；终点 x={end[0]*1000:.1f} y={end[1]*1000:.1f} z={end[2]*1000:.1f} mm")
        return
    last_print = 0.0
    with mujoco.viewer.launch_passive(m, d, key_callback=keys) as v:
        with v.lock():
            frame_gripper(m, d, v.cam)
        wall0, sim0 = time.monotonic(), d.time
        while v.is_running():
            if state["restart"] or d.time > duration + 1.0:
                state["restart"] = False
                reset()
                wall0, sim0 = time.monotonic(), d.time
            if state["paused"]:
                wall0, sim0 = time.monotonic(), d.time
                v.sync()
                time.sleep(0.02)
                continue
            goal = sim0 + (time.monotonic() - wall0)
            with v.lock():
                while d.time < goal:
                    step()
            if a.shot and d.time >= a.shot_at:
                with v.lock():
                    save_shot(m, d, a.shot, camera=v.cam)
                a.shot = None
            if d.time - last_print > 0.5 or d.time < last_print:
                last_print = d.time
                print(status(), flush=True)
            v.sync()
            time.sleep(0.005)


if __name__ == "__main__":
    main()

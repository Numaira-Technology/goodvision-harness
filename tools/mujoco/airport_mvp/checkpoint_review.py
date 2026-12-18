"""Sample the centre of each synthetic gate with a finite box in MuJoCo.

These are kinematic contact checks on the model, not locomotion trials,
a route planner or claims about access at the airport.
"""

import math

import layout_bridge
import mujoco as mj


def sweep(stage, *, width=0.48, length=0.8, height=0.66, step=0.04, start_y=None):
    """Check the straight segment from the approach through each recorded gate.

    The default start is one metre before the front of the gate cases.
    Stop with 10 cm of clearance to the artificial backstop, then verify
    contact with that boundary in a separate measurement.
    """
    if not all(math.isfinite(n) and n > 0 for n in (width, length, height, step)):
        raise ValueError("Expected positive finite probe dimensions and step")
    spec = mj.MjSpec.from_string(f"""
    <mujoco><worldbody><body><freejoint/>
      <geom name="probe" group="3" type="box" contype="0" conaffinity="0"
            size="{width / 2} {length / 2} {height / 2}"/>
    </body></worldbody></mujoco>""")
    layout_bridge.add_obstacles(spec, stage)
    model = spec.compile()
    data = mj.MjData(model)
    stop = model.geom("layout_security_screen")
    limit = float(stop.pos[1] - stop.size[1])
    finish = limit - length / 2 - 0.1
    probe = model.geom("probe").id

    def hits(x, y):
        data.qpos[:3] = [x, y, 0.03 + height / 2]
        mj.mj_forward(model, data)
        return sorted(
            {
                model.geom(i).name
                for contact in data.contact
                if probe in contact.geom
                for i in contact.geom
                if i != probe
            }
        )

    lanes = []
    for i in range(model.ngeom):
        left = model.geom(i)
        if not left.name.startswith("layout_gate_") or not left.name.endswith("_l"):
            continue
        right = model.geom(left.name[:-1] + "r")
        x = float((left.pos[0] + right.pos[0]) / 2)
        start = float(left.pos[1] - left.size[1] - 1 if start_y is None else start_y)
        samples = math.ceil((finish - start) / step)
        if samples < 1:
            raise ValueError("No public approach to this gate")
        first = None
        for j in range(samples + 1):
            y = start + (finish - start) * j / samples
            touched = hits(x, y)
            if touched:
                first = dict(y=y, objects=touched)
                break
        boundary = hits(x, limit - length / 2 + 0.01)
        lanes.append(
            dict(
                x=x,
                start=start,
                finish=finish,
                sampled=j + 1,
                first=first,
                stop=stop.name in boundary,
            )
        )
    if not lanes:
        raise ValueError("No gate pairs in the recorded stage")
    return dict(
        width=width,
        length=length,
        height=height,
        max_step=step,
        lanes=sorted(lanes, key=lambda v: v["x"]),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import world

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--start-y", type=float, default=None)
    parser.add_argument("--width", type=float, default=0.48)
    args = parser.parse_args()
    result = sweep(world.open_world(args.stage), width=args.width, start_y=args.start_y)
    print(json.dumps(result, indent=2))

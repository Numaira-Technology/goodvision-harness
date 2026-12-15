"""Loopback-only, client-driven MuJoCo workbench for the three Slac priorities."""

import json
import math
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import mujoco as mj
import numpy as np
from cell import ENDS, KD, KP, ROOT, STAGES, fixture
from compare.source import verify
from rig import models, spec
from stations import (
    JOBS,
    LIMITS,
    NOMINAL,
    C,
    base_params,
    describe,
    parameters,
    part_name,
)
from workcycle import BODIES, make_model, plan, simulate

HOST, PORT = "127.0.0.1", 8771
URL = f"http://{HOST}:{PORT}"
APP = "mujoco-workcells-v2"
LOCK = threading.Lock()


def checked(v, lo, hi):
    if type(v) not in (float, int) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"数值需在 {lo} 到 {hi} 之间")
    return v


def select(k):
    if not isinstance(k, str) or k not in models:
        raise ValueError("未识别的机械臂")
    return k


@lru_cache(maxsize=1)
def metadata():
    verify()
    rigs = {}
    for k in models:
        a = spec(k)
        q = plan(parameters({}) | {"arm": k})
        limits = [
            [
                math.ceil(math.degrees(j[3]) * 10 - 1e-7) / 10,
                math.floor(math.degrees(j[4]) * 10 + 1e-7) / 10,
            ]
            for j in a["joints"]
        ]
        rigs[k] = dict(
            name=a["name"],
            url=a["url"],
            start=np.rad2deg(q[0, :6]).round(1).tolist(),
            jointLimits=limits,
        )
    return dict(
        rigs=rigs,
        version=mj.__version__,
        limits=LIMITS,
        defaults=base_params(1),
        shell_mm=C["shell_mm"],
        tol=C["xy_tolerance_mm"],
        angle=C["angle_tolerance_deg"],
        fixtures=list(fixture(C)),
        states=[
            [label, float(end)] for (label, _), end in zip(STAGES, ENDS, strict=True)
        ],
        start=rigs["piper"]["start"],
        jointLimits=rigs["piper"]["jointLimits"],
        kp=KP[:6],
        kd=KD[:6],
    )


def setup():
    info = dict(metadata())
    for k, r in info["rigs"].items():
        r["payload"] = NOMINAL[k]
    info.update(jobs=JOBS, defaults=[base_params(i) for i in (1, 2, 3)], limits=LIMITS)
    return info


@lru_cache(maxsize=3)
def preview_model(key):
    return make_model(dict(key))


def pose(b):
    c = parameters(b.get("p"))
    k = select(b.get("arm", "piper"))
    angles = b.get("angles")
    if not isinstance(angles, list) or len(angles) != 6:
        raise ValueError("需要 6 个关节角")
    key = tuple(
        (n, tuple(v) if isinstance(v, list) else v)
        for n, v in (c | dict(arm=k)).items()
    )
    m = preview_model(key)
    d = mj.MjData(m)
    for i, v in enumerate(angles):
        lo, hi = np.rad2deg(m.jnt_range[i])
        d.qpos[i] = math.radians(checked(v, lo - 1e-7, hi + 1e-7))
    w = checked(b.get("gap"), 0, 70) / 2000
    d.qpos[6:8] = [w, -w]
    d.qpos[10::7] = c["shell_mm"][2] / 2000
    d.ctrl[:] = d.qpos[:8]
    mj.mj_forward(m, d)
    ids = [m.body(n).id for n in BODIES + [part_name(i) for i in range(c["count"])]]
    return describe(c) | dict(
        poses=np.c_[d.xpos[ids], d.xquat[ids]].round(7).tolist(),
        tcp=(d.site("tcp").xpos * 1000).round(1).tolist(),
    )


def encode(obj):
    return json.dumps(
        obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


@lru_cache(maxsize=40)
def solve(key):
    return encode(simulate(dict(key)))


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(
                body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; frame-ancestors 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return  # User switched settings and cancelled the previous request.

    def log_message(self, *args):
        return

    def do_GET(self):
        if self.headers.get("Host") != URL[7:]:
            return self.send(403, {})
        path = self.path.split("?")[0]
        if path == "/health":
            return self.send(200, dict(app=APP, version=mj.__version__))
        if path == "/info":
            return self.send(200, INFO)
        mapping = {
            "/": ("workbench.html", "text/html"),
            "/app.js": ("workbench.bundle.js", "text/javascript"),
            "/arms": ("compare/meshes.json", "application/json"),
            "/mesh": ("live-mesh.json", "application/json"),
            "/credits": ("compare/credits.txt", "text/plain"),
            "/matrix": ("outputs/job_matrix.json", "application/json"),
            "/distance": ("outputs/position_matrix.json", "application/json"),
            "/distance.csv": ("outputs/三工位距离测试.csv", "text/csv"),
            "/cases.csv": ("outputs/三工位工况对照.csv", "text/csv"),
        }
        if path not in mapping:
            return self.send(404, {})
        filename, mime = mapping[path]
        f = ROOT / filename
        if not f.is_file():
            if path in ("/matrix", "/distance"):
                return self.send(200, [])
            return self.send(404, {})
        return self.send(200, f.read_bytes(), mime)

    def do_POST(self):
        if (
            self.headers.get("Host") != URL[7:]
            or self.headers.get("Origin") != URL
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send(403, {})
        if self.path not in ("/pose", "/run"):
            return self.send(404, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4096:
                raise ValueError("请检查请求大小")
            b = json.loads(self.rfile.read(n))
            if not isinstance(b, dict):
                raise ValueError("请检查参数")
            with LOCK:
                if self.path == "/pose":
                    result = pose(b)
                else:
                    k = select(b.pop("arm", None))
                    parameters(b)
                    # Keep Python's bool/int equality from bypassing validation above.
                    result = solve((*sorted(b.items()), ("arm", k)))
            return self.send(200, result)
        except (ValueError, RuntimeError, TypeError, OverflowError) as e:
            return self.send(400, dict(error=str(e)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    PORT = args.port
    URL = f"http://{HOST}:{PORT}"
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        with urlopen(URL + "/health", timeout=4) as resp:
            if json.load(resp).get("app") != APP:
                raise
        if args.open:
            webbrowser.open(URL)
        raise SystemExit(0) from None
    INFO = setup()
    print(
        f"三工位 / 五款机械臂    MuJoCo {mj.__version__}    {URL}    Ctrl+C 停止",
        flush=True,
    )
    if args.open:
        threading.Timer(0.2, webbrowser.open, args=(URL,)).start()
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Simulation closed.")

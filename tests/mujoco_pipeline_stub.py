"""A stand-in for the steps produce.py runs: files only, no simulation.

Each step writes the outputs its real script would, where its arguments
point, and checks the arguments that later steps rely on. Tests replace
produce._run with a Pipeline and read what ran from .calls or .steps.
"""

from __future__ import annotations

import json


class Pipeline:
    def __init__(self, views: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self.views = views  # the stills render_stills.py must be asked for

    @property
    def steps(self) -> list[str]:
        return [step for step, _ in self.calls]

    def __call__(self, step: str, *args) -> None:
        self.calls.append((step, args))
        getattr(self, step.removesuffix(".py"))(*args)

    def scenario(self, *args) -> None:
        build = args[args.index("--out") + 1]
        profile = "train" if "--vary" in args else "demo"
        (build / "scene.json").write_text(
            json.dumps({"events": [], "variation": {"profile": profile}}),
            encoding="utf-8",
        )
        for name in ("layout.json", "people.json", "events.json", "route.json"):
            (build / name).write_text("{}", encoding="utf-8")

    def record_world(self, build, flag) -> None:
        assert flag == "--go1"
        (build / "go1").mkdir()
        for name in ("world.usdc", "go1/robot-trace.csv", "go1/walk.json"):
            (build / name).write_text("stub", encoding="utf-8")

    def preview_fall(self, world, *args) -> None:
        web = args[args.index("--out") + 1]
        assert world.name == "world.usdc" and web == world.parent / "web"
        if "--stills" in args:
            assert args[-1] == world.parent / "stills"
            assert self.steps[-2] == "render_stills.py"
        web.mkdir(exist_ok=True)
        for name in ("track.json", "replay.html", "layout.json"):
            (web / name).write_text("stub", encoding="utf-8")

    def render_route(self, world, *args) -> None:
        folder = world.parent
        assert args[:4] == ("--out", folder / "run", "--sensor", folder / "scene.json")
        assert args[4:] in ((), ("--labels-only",))
        (folder / "run").mkdir()
        (folder / "run/result.json").write_text('{"frames": 2}', encoding="utf-8")
        (folder / "run/labels.json").write_text("{}", encoding="utf-8")
        if not args[4:]:
            (folder / "run/walk.mp4").write_bytes(b"mock video, not a rendered clip")

    def render_stills(self, world, *args) -> None:
        assert args == ("--views", *self.views)
        (world.parent / "stills").mkdir()
        for view in self.views:
            for suffix in ("png", "sha256"):
                (world.parent / "stills" / f"{view}.{suffix}").write_text(
                    "stub", encoding="utf-8"
                )

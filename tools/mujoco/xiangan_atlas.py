"""Build one offline Xiang'an review page from the existing simulation exports.

Run python tools/mujoco/xiangan_atlas.py from the repository root.
Only generated model assets and public source links go into the HTML.
If present, the adjacent xiangan-reference directory is read locally at runtime.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path("outputs/mujoco")
SCENE = ROOT / "current/xiangan-t1-0"
REPORTS = ROOT / "reports"
CAD = REPORTS / "xiangan-cad"
MODEL = REPORTS / "xiangan-3d"


def sub(page, original, updated):
    if page.count(original) != 1:
        raise ValueError(f"Check viewer integration for {original[:64]}")
    return page.replace(original, updated)


def encode(data):
    return base64.b64encode(data).decode("ascii")


def build():
    sha = hashlib.sha256((SCENE / "world.usdc").read_bytes()).hexdigest()
    study = json.loads((MODEL / "study.json").read_text(encoding="utf-8"))
    manifest = json.loads((CAD / "manifest.json").read_text(encoding="utf-8"))
    if not (
        study["source"] == manifest
        and sha == manifest["usd_sha256"]
        and sha
        == json.loads((SCENE / "web/track.json").read_text(encoding="utf-8"))[
            "world_sha256"
        ]
        and hashlib.sha256((CAD / "site.dxf").read_bytes()).hexdigest()
        == study["source_dxf_sha256"]
    ):
        raise ValueError("CAD, model and hall must refer to the same export")
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = []

    def add(key, data, compress=True):
        if isinstance(data, str):
            data = data.encode()
        if compress:
            data = gzip.compress(data, compresslevel=5, mtime=0)
        payload.append(
            f'<script id="data-{key}" type="application/octet-stream">'
            + encode(data)
            + "</script>"
        )

    # WebGL and the gallery use the same seven Cycles frames. Store each once.
    hall = (SCENE / "web/replay.html").read_text(encoding="utf-8")
    gallery = re.findall(r'id="photo(\d)" src="data:image/jpeg;base64,([^"]+)"', hall)
    if [i for i, _ in gallery] != list("0123456") or sha not in hall:
        raise ValueError("Missing hall camera set or world digest")
    for i, data in gallery:
        add("p" + i, base64.b64decode(data), False)
        hall = sub(hall, data, "@@PHOTO" + i + "@@")

    def embedded_hall(source):
        source = sub(
            source, "window.addEventListener('hashchange',()=>location.reload());", ""
        )
        source = sub(
            source, "()=>location.hash='patrol'", '()=>parent.atlasGo("patrol")'
        )
        source = sub(source, "()=>location.hash='4'", '()=>parent.atlasGo("roam")')
        source = sub(source, "</style>", "header{display:none!important}</style>")
        return source.replace("location.hash", "window.atlasHash")

    add("hall", embedded_hall(hall))

    plan = (REPORTS / f"xiangan-3f-{sha[:12]}.html").read_text(encoding="utf-8")
    if sha[:12] not in plan:
        raise ValueError("Missing matching 3F inspection record")
    plan = re.sub(
        r'<div class="row"><a href="http://127[.]0[.]0[.]1.*?</div></header>',
        "</header>",
        plan,
        count=1,
    )
    if "127.0.0.1" in plan:
        raise ValueError("Unresolved local links in floor report")
    add("floor", plan)

    model = (MODEL / "index.html").read_text(encoding="utf-8")
    glb = (MODEL / "xiangan.glb").read_bytes()
    add("glb", glb)
    model = sub(model, encode(glb), "@@GLB@@")
    model = sub(
        model,
        "</style>",
        """
header,nav,.stack{display:none!important}
#tour{display:none!important}
.box{padding:14px 16px;left:18px;bottom:36px}
.status{right:18px}
@media(max-width:700px){.box{left:8px;right:8px;width:auto}}
</style>""",
    )
    model = sub(model, "location.hash=b.dataset.id", "parent.atlasGo(b.dataset.id)")
    model = model.replace("location.hash.slice(1)", "window.atlasHash.slice(1)")
    model = sub(
        model,
        "window.onresize=resize;resize();",
        "window.atlasPick=pick;window.onresize=resize;resize();",
    )
    model = sub(
        model,
        'href="hall.html"',
        'href="#" onclick="parent.atlasGo(\'roam\');return false"',
    )
    add("model", model)

    cad = (CAD / "index.html").read_text(encoding="utf-8")
    cad = sub(
        cad,
        "</style>",
        """
main>header,main>nav{display:none}
main{max-width:1650px;padding:18px 3vw}
svg{height:clamp(430px,63vh,860px)}
@media(max-width:900px){svg{height:45vh}}
</style>""",
    )
    cad = sub(
        cad, "location.hash=b.dataset.key", 'parent.atlasGo("cad-"+b.dataset.key)'
    )
    cad = cad.replace("location.hash.slice(1)", "window.atlasHash.slice(1)")
    cad = sub(
        cad,
        "window.onhashchange=change;",
        "window.atlasPick=select;window.onhashchange=change;",
    )
    cad = sub(
        cad,
        "$('#download').href=key+'.dxf';",
        """$('#download').href='#';$('#download').removeAttribute('download');
            $('#download').onclick=e=>{e.preventDefault();parent.atlasSave(key)};""",
    )
    cad = sub(
        cad,
        'href="#section"',
        """href="#" onclick="parent.atlasGo('cad-section');return false" """,
    )
    add("cad", cad)
    for key in ("site", "t1", "section", "hall"):
        add("dxf-" + key, (CAD / (key + ".dxf")).read_bytes())
    add("cadzip", (CAD / "xiangan-cad.zip").read_bytes(), False)

    # A review may compare two successive architectural passes on the same atlas.
    revision = None
    review = REPORTS / "island-review"
    if (review / "review.json").is_file():
        info = json.loads((review / "review.json").read_text(encoding="utf-8"))
        if info.get("atlas_sha256", info["baseline_sha256"]) == sha:
            views = ["west", "island", "close"]
            if "apron" in info["cameras"]:
                views.extend(["apron", "weave"])
            for extra in ("bank", "queue", "belt", "arcade"):
                if extra in info["cameras"]:
                    views.append(extra)
            if "roam_sha256" in info:
                revision = hashlib.sha256(
                    (review / "world.usdc").read_bytes()
                ).hexdigest()
                roam = (review / "roam.html").read_bytes()
                if (
                    revision != info["revision_sha256"]
                    or revision.encode() not in roam
                    or hashlib.sha256(roam).hexdigest() != info["roam_sha256"]
                ):
                    raise ValueError("Architecture and walk-through differ")
                add("roam", embedded_hall(roam.decode()))
            occupied = info.get("occupied", [])
            if occupied:
                if info.get("passenger_source_sha256") != info["revision_sha256"]:
                    raise ValueError(
                        "Passengers and architecture are from different scenes"
                    )
                add(
                    "queue-license",
                    (review / "Rocketbox-LICENSE.md").read_bytes(),
                    False,
                )
            for view in views:
                sides = ["before", "after"]
                if view in occupied:
                    sides.append("occupied")
                for side in sides:
                    name = f"{view}-{side}"
                    jpeg = (review / (name + ".jpg")).read_bytes()
                    if hashlib.sha256(jpeg).hexdigest() != info["images"][name]:
                        raise ValueError(f"Review image changed: {name}")
                    add(name, jpeg, False)

    # A review movie belongs to the validated walk-through revision. Earlier
    # projects can still use their original movie against the recorded hall.
    take = REPORTS / "xiangan-island"
    stem = "island"
    expected = sha
    if revision and (review / "concourse.json").is_file():
        take, stem, expected = review, "concourse", revision
    meta = take / f"{stem}.json"
    video = take / f"{stem}.mp4"
    if meta.is_file() and video.is_file():
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info["world_sha256"] == expected:
            movie = video.read_bytes()
            if hashlib.sha256(movie).hexdigest() != info["video_sha256"]:
                raise ValueError("F island movie and manifest differ")
            add("island", movie, False)
            add("island-info", json.dumps(info), False)
            add("island-license", (take / "Rocketbox-LICENSE.md").read_bytes(), False)

    # Never enumerate the media directory into a payload. Titles and filenames only.
    names = [p.name for p in sorted((ROOT / "xiangan-reference").glob("*.jpg"))]
    html = sub(
        html,
        "@@SHEETS@@",
        json.dumps(names, ensure_ascii=False).replace("<", r"\u003c"),
    )
    html = sub(html, "@@PDF@@", study["source"]["section"]["source"].split("#")[0])
    html = sub(html, "@@SHA@@", sha[:12])
    html = sub(html, "<!-- PAYLOAD -->", "\n".join(payload))
    dest = ROOT / "xiang-an.html"
    dest.write_text(html, encoding="utf-8")
    print(f"{dest.resolve()} {dest.stat().st_size / 2**20:.1f} MiB · {sha[:12]}")


if __name__ == "__main__":
    build()

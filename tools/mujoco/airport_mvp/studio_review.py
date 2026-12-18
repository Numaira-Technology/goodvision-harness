"""Assemble a local, offline architectural review using only cited survey plates."""

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

TEMPLATE = Path(__file__).parent / "xiangan_web/studio_review.html"
SURVEY_KEYS = ("F04", "F03", "F02", "F01", "F05")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_size(path):
    with path.open("rb") as f:
        header = f.read(24)
    if not header.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected PNG: {path}")
    return struct.unpack(">II", header[16:24])


def import_plates(base, folder):
    """Copy the five stills only. Never embed a full contact sheet or run its JS."""
    index = (
        (base / "00 室内选图.html")
        .read_text(encoding="utf-8")
        .split("const data=", 1)[1]
    )
    records, _ = json.JSONDecoder().raw_decode(index)
    selected = {it["id"]: it for it in records if it["id"] in SURVEY_KEYS}
    photos = folder / "ref"
    photos.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key in SURVEY_KEYS:
        item = selected[key]
        src = (base / item["path"]).resolve()
        if not src.is_relative_to(base.resolve()) or src.suffix.lower() != ".webp":
            raise ValueError(f"Unexpected plate path for {key}")
        if not item["url"].startswith("https://"):
            raise ValueError(f"Missing source for {key}")
        target = photos / (key + ".webp")
        shutil.copyfile(src, target)
        manifest[key] = dict(source=item["url"], sha256=digest(target))
    (photos / "sources.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def build(folder):
    settings = json.loads((folder / "cameras.json").read_text(encoding="utf-8"))
    baseline = json.loads(
        (folder / "baseline/cameras.json").read_text(encoding="utf-8")
    )
    layout = settings["layout_sha256"]
    for field in ("layout_sha256", "width", "samples", "cameras"):
        if settings[field] != baseline[field]:
            raise ValueError(f"Comparison mismatch: {field}")
    if abs(settings["exposure"] - baseline["exposure"]) > 1e-5:
        raise ValueError("Comparison mismatch: exposure")
    reference = json.loads((folder / "ref/sources.json").read_text(encoding="utf-8"))
    review = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    latest = digest(folder / "F.blend")
    if review["study"] != latest:
        raise ValueError("Update the review for this .blend file")
    width = settings["width"]
    views = []
    for key in SURVEY_KEYS:
        aspect = settings["cameras"][key]["aspect"]
        for root in (folder, folder / "baseline"):
            if (root / f"{key}.sha256").read_text(encoding="utf-8").strip() != layout:
                raise ValueError(f"Stale layout for {root / key}")
            picture = root / f"{key}.png"
            if (
                digest(picture)
                != review["images"][picture.relative_to(folder).as_posix()]
            ):
                raise ValueError(f"Changed render for {root / key}")
            if image_size(picture) != (width, round(width * aspect)):
                raise ValueError(f"Unexpected dimensions for {root / key}")
        ref = reference[key]
        if digest(folder / "ref" / (key + ".webp")) != ref["sha256"] or not ref[
            "source"
        ].startswith("https://"):
            raise ValueError(f"Check the source photo for {key}")
        title, note, risk = review["views"][key]
        views.append(
            dict(
                key=key,
                title=title,
                note=note,
                risk=risk,
                aspect=aspect,
                source=ref["source"],
            )
        )
    for key, _ in review["details"]:
        if (
            key not in settings["cameras"]
            or (folder / f"{key}.sha256").read_text(encoding="utf-8").strip() != layout
        ):
            raise ValueError(f"Check detail image {key}")
        if digest(folder / f"{key}.png") != review["images"][key + ".png"]:
            raise ValueError(f"Changed detail image for {key}")
    heldout = review.get("heldout", [])
    if heldout:
        locks = dict(
            (name, sha)
            for sha, name in (
                line.split()
                for line in (folder / "locked.sha256")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        )
        if locks["F.blend"] != latest or locks["poses.json"] != digest(
            folder / "poses.json"
        ):
            raise ValueError("Study or holdout cameras have changed")
        expected = [
            p[0]
            for p in json.loads((folder / "poses.json").read_text(encoding="utf-8"))
        ]
        if [key for key, _, _ in heldout] != expected:
            raise ValueError("Include every holdout camera in its original order")
        for key, _, _ in heldout:
            if (
                not key.isalnum()
                or digest(folder / f"{key}.png") != review["images"][key + ".png"]
            ):
                raise ValueError(f"Changed holdout image for {key}")
    rugs = "carpet-before.png" in review["images"]
    if (
        rugs
        and digest(folder / "carpet-before.png")
        != review["images"]["carpet-before.png"]
    ):
        raise ValueError("Carpet comparison image changed")
    if review.get("movie"):
        clip = json.loads((folder / "track-render.json").read_text(encoding="utf-8"))
        if (
            clip["blend"] != latest
            or clip["track"] != settings["track_sha256"]
            or digest(folder / "walkthrough.mp4") != review["movie_sha256"]
        ):
            raise ValueError("Film does not match the reviewed version")
    if review.get("inspection"):
        clip = json.loads((folder / "east-render.json").read_text(encoding="utf-8"))
        plan = digest(folder / "east-camera.json")
        freeze = dict(
            (name, sha)
            for sha, name in (
                line.split()
                for line in (folder / "east.sha256")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        )
        if (
            clip["blend"] != latest
            or clip["track"] != plan
            or freeze["east-camera.json"] != plan
            or freeze["F.blend"] != latest
            or digest(folder / "inspection.mp4") != review["inspection_sha256"]
        ):
            raise ValueError("Check the inspection route and render")
    meta = (
        f"Blender {settings['blender']}　·　Cycles　·　静帧宽 {width} px　·　AgX"
        f"　·　曝光 {settings['exposure']:+.2f} EV"
        f"　·　每像素最多 {settings['samples']} 次采样"
    )
    info = dict(
        views=views,
        details=review["details"],
        heldout=heldout,
        rugs=rugs,
        hash=layout,
        study=latest,
        meta=meta,
        movie=review.get("movie", ""),
        mainNotes=review.get("mainNotes", []),
        eastNotes=review.get("eastNotes", []),
        mainMethod=review.get("mainMethod", ""),
        eastMethod=review.get("eastMethod", ""),
        cues=review.get("cues", []),
        inspection=review.get("inspection", ""),
        eastCues=review.get("eastCues", []),
    )
    body = json.dumps(info, ensure_ascii=False).replace("</", "<\\/")
    (folder / "index.html").write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__SURVEY__", body),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--survey", type=Path, help="Import five plates from the indoor survey"
    )
    args = parser.parse_args()
    if args.survey:
        import_plates(args.survey, args.folder)
    build(args.folder)

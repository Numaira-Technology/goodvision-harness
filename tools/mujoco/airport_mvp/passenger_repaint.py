"""Repaint the walking passenger with a video diffusion model.

The hall and the carry-on stay rendered. Only the passenger's silhouette is
generated, so the gait, camera and light come from the simulation. The prompt
describes an invented person: the scans show real people, and generating one of
them walking through a named airport would show something they never did.

    python passenger_repaint.py prepare FRAMES WORK      # Blender's Python
    python passenger_repaint.py describe MODEL WORK      # 12 GB, RAM plus GPU
    python passenger_repaint.py paint MODEL WORK OUT     # 8 GB GPU
    python passenger_repaint.py restore FRAMES WORK OUT  # Blender's Python

The standard is Wan 2.2, which splits the work between two 14B models, one for the
coarse steps and one for the fine ones. Give --weights and --lora both files, high
noise first, from QuantStack/Wan2.2-VACE-Fun-A14B-GGUF and
lightx2v/Wan2.2-Distill-Loras, which cut 30 guided steps to 4 plain ones, and
--config from Wan-AI/Wan2.1-VACE-14B-diffusers. MODEL is
Wan-AI/Wan2.1-VACE-1.3B-diffusers: it lends its VAE, text encoder and scheduler, and
paints by itself without --weights. One file each, from
QuantStack/Wan2.1_14B_VACE-GGUF and lightx2v/Wan2.1-Distill-Loras, still works; its
cloth looks flatter. All are Apache-2.0.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passenger_people import ACTIONS, TRAVELLERS

# Crop sizes the video models know, by height. The large one shows a face better
# but holds 2.25 times the pixels: in 8 GB it needs --longest 33.
# Wan 2.2 hands over to its second model below this share of the noise.
HANDOVER = 0.875
CROPS = {832: (480, 832), 1248: (720, 1248)}
ASPECT = 480 / 832
PERSON, CASE = 1, 2
# Cycles' passes, and the sum of both in a clip from passenger_index.py.
LIGHT = ("Diffuse Direct", "Diffuse Indirect", "Light")
# Crop pixels generated beyond the old silhouette. With 10 the sweater grew a
# halo of wool. The seam must fade out inside this band, or the old passenger
# shows through.
SPREAD, FEATHER = 6, 5
AROUND = "around"  # Folder of a clip with bodies and depths of the wider view.
PROMPT = (
    "Documentary video from a low camera in a modern airport departure hall. "
    "{look}, {action}. Natural skin, flat even light, muted colours, worn fabric "
    "with real folds that shift with every step, sharp photographic detail."
)
NEGATIVE = (
    "3D render, CGI, video game character, plastic skin, mannequin, doll, "
    "cartoon, painting, overexposed, blurry, deformed hands, extra fingers, "
    "extra limbs, fused legs, floating feet, sliding feet, fuzzy halo, "
    "oversaturated colours, text, watermark"
)


def glide(values, reach=32):
    """Smooth a track with a parabola fitted around each frame.

    One curve for the whole clip lost a passenger who starts, turns and stops.
    A plain moving average would cut the corner and lag at both ends.
    """
    values = np.asarray(values, float)
    t = np.arange(len(values))
    out = np.empty_like(values)
    for i in t:
        near = np.abs(t - i) < reach
        weight = np.cos((t[near] - i) * np.pi / 2 / reach)
        out[i] = np.polyfit(t[near] - i, values[near], 2, w=weight)[-1]
    return out


def eased(need, reach=3):
    """A curve that is never below `need` or 1, and turns within `reach` frames."""
    wide = np.pad(np.maximum(need, 1), 2 * reach, mode="edge")
    top = np.lib.stride_tricks.sliding_window_view(wide, 2 * reach + 1).max(axis=-1)
    share = np.hanning(2 * reach + 3)[1:-1]
    return np.convolve(top, share / share.sum(), mode="valid")


def chase(values, slack):
    """glide(), with a shorter reach around the frames that it misses by `slack`."""
    out = glide(values)
    for reach in (16, 8, 4):
        late = eased(1 + (np.abs(out - values) > slack)) - 1
        out = out * (1 - late) + glide(values, reach) * late
    return out


def chase_windows(boxes, heads, margin):
    """follow_windows() for someone who brushes past the camera.

    They grow fourfold in half a second, which no smooth curve follows, and their
    ears project to nowhere once they are beside the lens.
    """
    size = np.maximum(boxes[:, 3] - boxes[:, 1], (boxes[:, 2] - boxes[:, 0]) / ASPECT)
    middle = (boxes[:, :2] + boxes[:, 2:]) / 2
    before, after = middle[:-2], middle[2:]
    low, high = np.minimum(before, after), np.maximum(before, after)
    spike = np.maximum(low - middle[1:-1], middle[1:-1] - high).max(axis=1)
    spike /= np.minimum(size[:-2], size[2:])
    if spike.max() > 0.2:
        raise ValueError(f"Frame {spike.argmax() + 1} breaks the track")
    x, y = (
        chase(middle[:, i], 0.08 * size)
        + np.clip(heads[:, i] - glide(heads[:, i], 12), -0.05 * size, 0.05 * size)
        for i in (0, 1)
    )
    wide = 2 * np.maximum(boxes[:, 2] - x, x - boxes[:, 0]) / ASPECT
    need = np.maximum(wide, 2 * np.maximum(boxes[:, 3] - y, y - boxes[:, 1]))
    fit = np.exp(chase(np.log(need * margin), 0.08))
    fit *= eased(need * 1.04 / fit)
    half_w, half_h = fit * ASPECT / 2, fit / 2
    return np.stack([x - half_w, y - half_h, x + half_w, y + half_h], axis=1)


def follow_windows(boxes, heads, *, margin=1.18):
    """Crop windows that hold the passenger at one steady size and centre.

    She covers a third of the first frame and nearly all of the last. A small
    face gets too few latent cells to come out as a face. The windows follow
    smooth curves plus the bob of the head. Wan's VAE packs four frames into one,
    and a head that turned from sinking to rising between two packs lost its eyes
    even with no diffusion in between. So a window may also leave the frame:
    held at the edge, it stops and the head runs on.
    """
    boxes, heads = np.asarray(boxes, float), np.asarray(heads, float)
    x, y = (
        glide((boxes[:, i] + boxes[:, i + 2]) / 2)
        + heads[:, i]
        - glide(heads[:, i], reach=12)
        for i in (0, 1)
    )
    wide = 2 * np.maximum(boxes[:, 2] - x, x - boxes[:, 0]) / ASPECT
    tall = 2 * np.maximum(boxes[:, 3] - y, y - boxes[:, 1])
    need = np.maximum(tall, wide)
    fit = glide(need * margin)
    tight = need * 1.04 / fit
    if tight.max() > 1.25:
        return chase_windows(boxes, heads, margin)
    fit *= max(1, tight.max())
    half_w, half_h = fit * ASPECT / 2, fit / 2
    windows = np.stack([x - half_w, y - half_h, x + half_w, y + half_h], axis=1)
    return windows


def resample(image, window, size):
    """Bilinear crop of window (x0, y0, x1, y1) in pixels to size (w, h).

    Shrinking averages a grid of samples per output pixel to avoid aliasing.
    """
    image = np.asarray(image, np.float32)
    flat = image[..., None] if image.ndim == 2 else image
    x0, y0, x1, y1 = window
    w, h = size
    n = max(1, int(np.ceil(max((x1 - x0) / w, (y1 - y0) / h))))
    xs = x0 + (np.arange(w * n) + 0.5) * (x1 - x0) / (w * n) - 0.5
    ys = y0 + (np.arange(h * n) + 0.5) * (y1 - y0) / (h * n) - 0.5

    def taps(at, limit):
        at = np.clip(at, 0, limit - 1)
        low = np.minimum(at.astype(int), limit - 2)
        return low, (at - low).astype(np.float32)

    ix, u = taps(xs, flat.shape[1])
    iy, v = taps(ys, flat.shape[0])
    u, v = u[None, :, None], v[:, None, None]
    top = flat[iy][:, ix] * (1 - u) + flat[iy][:, ix + 1] * u
    low = flat[iy + 1][:, ix] * (1 - u) + flat[iy + 1][:, ix + 1] * u
    out = (top * (1 - v) + low * v).reshape(h, n, w, n, -1).mean(axis=(1, 3))
    return out[..., 0] if image.ndim == 2 else out


def soften(image, share=0.08):
    """Give each pixel a little of its neighbours, as the renderer's filter does.

    An enlarged crop holds more detail than the hall around it. Pasted back without
    this, a passenger had twice the render's fine contrast and looked cut out. With
    more than this, faces ten metres away are gone.
    """
    for axis in (0, 1):
        pad = [(0, 0)] * image.ndim
        pad[axis] = (1, 1)
        wide = np.moveaxis(np.pad(image, pad, mode="edge"), axis, 0)
        mixed = wide[1:-1] * (1 - 2 * share) + (wide[:-2] + wide[2:]) * share
        image = np.moveaxis(mixed, 0, axis)
    return image


def grow(mask, radius):
    """Square dilation of a boolean mask."""
    out = np.asarray(mask, bool)
    for axis in (0, 1):
        total = np.cumsum(np.pad(out, [(radius + 1, radius)] * 2), axis=axis)
        n = out.shape[axis]
        ahead = np.take(total, np.arange(n) + 2 * radius + 1, axis=axis)
        behind = np.take(total, np.arange(n), axis=axis)
        other = [slice(None)] * 2
        other[1 - axis] = slice(radius + 1, radius + 1 + out.shape[1 - axis])
        out = (ahead - behind)[tuple(other)] > 0
    return out


def soft_edge(mask, radius):
    """Blend weights that reach zero before the edge of the generated area."""
    inside = ~grow(~np.asarray(mask, bool), radius)
    weight = np.zeros(inside.shape, np.float32)
    for r in range(radius):
        weight += grow(inside, r) if r else inside
    return weight / radius


def area(mask, margin):
    """The part of the frame around a mask. The body is a tenth of it or less."""
    if not mask.any():
        return np.s_[:0, :0]
    rows, columns = (np.flatnonzero(mask.any(axis=a)) for a in (1, 0))
    return tuple(
        slice(max(k[0] - margin, 0), k[-1] + margin + 1) for k in (rows, columns)
    )


def in_front(index, depth, reach, *, gap=0.1):
    """Pixels of anything that hides part of the passenger, up to `reach` away.

    The generated band around the body runs over a post or a kiosk in front of
    her. The floor beside a shoe is nearer than the shoe too, but by less than
    `gap` metres.
    """
    out = np.zeros(index.shape, bool)
    if not (index == PERSON).any():
        return out
    part = area(index == PERSON, reach)
    body = np.where(index[part] == PERSON, depth[part], np.inf)
    for axis in (0, 1):
        near = np.pad(body, [(reach, reach)] * 2, constant_values=np.inf)
        near = near[:, reach:-reach] if axis == 0 else near[reach:-reach]
        near = np.lib.stride_tricks.sliding_window_view(near, 2 * reach + 1, axis)
        body = near.min(axis=-1)
    hides = np.isfinite(body) & (depth[part] < body - gap)
    out[part] = hides & (index[part] != PERSON)
    return out


def kept(index, depth, window):
    """Pixels that stay as rendered even inside the generated band."""
    band = SPREAD * (window[3] - window[1]) / 832  # In pixels of the full frame.
    return (index == CASE) | in_front(index, depth, int(np.ceil(2 * band)) + 1)


def around(image, mask, reach=3):
    """Mean of the masked pixels within `reach`, and where there are any."""
    total = np.zeros(image.shape, np.float32)
    count = np.zeros((*mask.shape, 1), np.float32)
    image, mask = image * mask[..., None], mask[..., None].astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (reach, reach)
        for source, out in ((image, total), (mask, count)):
            wide = np.lib.stride_tricks.sliding_window_view(
                np.pad(source, pad), 2 * reach + 1, axis
            )
            out[:] = wide.sum(axis=-1)
        image, mask = total.copy(), count.copy()
    return total / np.maximum(count, 1), count[..., 0] > 0


def rim(index, still):
    """The outermost pixels of what hides the passenger. She shines through them."""
    return still & grow(index == PERSON, 1)


def unmix(colour, painted, index, still):
    """Trade her old clothes for the new ones in pixels shared with an occluder.

    The object index gives an antialiased pixel to one side only. Left as
    rendered, the old white shirt stood as a bright line around a black post.
    """
    body, edge = index == PERSON, rim(index, still)
    shared = edge | (body & grow(still, 1))
    if not shared.any():
        return painted
    whole = painted.copy()
    part = area(shared, 4)
    colour, painted, body, edge, still, shared = (
        v[part] for v in (colour, painted, body, edge, still, shared)
    )
    old, some = around(colour, body & ~shared)
    new, _ = around(painted, body & ~shared)
    thing, solid = around(colour, still & ~shared)
    away = old - thing
    share = ((colour - thing) * away).sum(-1) / np.maximum((away**2).sum(-1), 1e-6)
    # Without contrast between the two, there is no line to see either.
    clear = shared & some & solid & (np.abs(away).max(axis=-1) > 12)
    share = np.where(clear, np.clip(share, 0, 1), 0)[..., None]
    out = whole[part]
    out[edge] = (colour + share * (new - old))[edge]
    hers = body & clear
    out[hers] = (share * painted + (1 - share) * thing)[hers]
    return whole


def near_depth(depth, mask):
    """Closer is brighter, as in the depth maps VACE was trained with.

    Brightness is metres from the body's middle. Stretching each frame to its
    own range makes the whole body flicker as a foot swings forward. Black
    stands for the far background, so the body stays well above it.

    A nose is worth four grey levels here, so the seed decides where the
    passenger looks: with hair over one shoulder, seed 7 painted a profile and
    seed 11 a face like the render's. passenger_repaint_check.py tells them
    apart; 17 frames do not predict 65. Raising the local relief printed the
    rendered folds on the new clothes.
    """
    depth = np.asarray(depth)
    return np.clip(0.72 - 0.55 * (depth - np.median(depth[mask])), 0.4, 1)


# OpenPose's limbs and colours, which the pose control was trained on.
LIMBS = (
    ("neck", "r_shoulder", (255, 0, 0)),
    ("neck", "l_shoulder", (255, 85, 0)),
    ("r_shoulder", "r_elbow", (255, 170, 0)),
    ("r_elbow", "r_wrist", (255, 255, 0)),
    ("l_shoulder", "l_elbow", (170, 255, 0)),
    ("l_elbow", "l_wrist", (85, 255, 0)),
    ("neck", "r_hip", (0, 255, 0)),
    ("r_hip", "r_knee", (0, 255, 85)),
    ("r_knee", "r_ankle", (0, 255, 170)),
    ("neck", "l_hip", (0, 255, 255)),
    ("l_hip", "l_knee", (0, 170, 255)),
    ("l_knee", "l_ankle", (0, 85, 255)),
    ("neck", "nose", (0, 0, 255)),
    ("nose", "r_eye", (85, 0, 255)),
    ("r_eye", "r_ear", (170, 0, 255)),
    ("nose", "l_eye", (255, 0, 255)),
    ("l_eye", "l_ear", (255, 0, 170)),
)


def stick_figure(points, size, *, thick=4.0):
    """OpenPose drawing of named points in pixels, on black.

    Limbs are painted far to near, so that the arm in front of the body stays
    whole. Depth is the third coordinate.
    """
    w, h = size
    grid = np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), axis=-1)
    image = np.zeros((h, w, 3), np.uint8)
    limbs = sorted(LIMBS, key=lambda x: -(points[x[0]][2] + points[x[1]][2]))
    for a, b, colour in limbs:
        a, b = np.array(points[a][:2]), np.array(points[b][:2])
        along = b - a
        u = np.clip(((grid - a) @ along) / max(along @ along, 1e-6), 0, 1)
        near = np.linalg.norm(grid - a - u[..., None] * along, axis=-1) < thick
        image[near] = np.array(colour) * 0.6
        for end in (a, b):
            image[np.linalg.norm(grid - end, axis=-1) < thick] = colour
    return image


def extent(index, points):
    """Box around someone, also where a post or the picture's edge hides them.

    Around the visible pixels alone, the crop would zoom in on the last hand to leave
    the picture. Joints beside or behind the camera project to nowhere. None once
    the passenger is gone.
    """
    h, w = index.shape
    ys, xs = np.nonzero(index == PERSON)
    sure = points[points[:, 2] > 0.3, :2]
    beyond = 0.5 * np.array([w, h])
    sure = np.clip(sure, -beyond, np.array([w, h]) + beyond)
    if not len(xs) and len(sure) < len(points) / 2:
        return None
    corners = np.concatenate([sure, np.stack([xs, ys], 1), np.stack([xs, ys], 1) + 1])
    return (*corners.min(0), *corners.max(0))


def passes(path):
    """Object index and depth of a rendered frame."""
    import OpenImageIO as oiio

    path, found = str(path), {}
    for part in range(oiio.ImageBuf(path).nsubimages):
        image = oiio.ImageBuf(path, part, 0)
        for k, name in enumerate(image.spec().channelnames):
            if name.endswith(("Depth.Z", "Object Index.X")):
                found[name.split(".")[-2]] = image.get_pixels(oiio.FLOAT)[..., k]
    return np.round(found["Object Index"]), found["Depth"]


def layers(folder, i):
    import OpenImageIO as oiio

    colour = oiio.ImageBuf(str(folder / f"{i:04d}.png")).get_pixels(oiio.UINT8)
    return colour[..., :3], *passes(folder / f"{i:04d}.exr")


def beyond(window, frame, size):
    """Pixels of a crop, `size` wide and tall, that lie outside the frame."""
    out = []
    for low, high, end, n in zip(window[:2], window[2:], frame, size, strict=True):
        at = low + (np.arange(n) + 0.5) * (high - low) / n
        out.append((at < 0) | (at > end))
    return out[1][:, None] | out[0][None]


def hall_only(image, body, outside):
    """Fill what lies beyond the frame with the hall's colours, row by row.

    resample() repeats the frame's last pixel there. Where that pixel was her sleeve,
    the model saw a red wall and painted a second hand in front of it.
    """
    known = ~(body | outside)
    if not known.any():
        return image
    count = known.sum(axis=1, keepdims=True)
    rows = (image * known[..., None]).sum(axis=1) / np.maximum(count, 1)
    rows = np.where(count > 0, rows, image[known].mean(axis=0))
    return np.where((outside & body)[..., None], rows[:, None], image)


def light_on(folder, i):
    """The diffuse light that Cycles found on everything, or None in old clips."""
    import OpenImageIO as oiio

    path, total = str(folder / f"{i:04d}.exr"), None
    for part in range(oiio.ImageBuf(path).nsubimages):
        image = oiio.ImageBuf(path, part, 0)
        names = image.spec().channelnames
        own = [k for k, n in enumerate(names) if n.split(".")[-2] in LIGHT]
        if own:
            found = image.get_pixels(oiio.FLOAT)[..., own]
            total = found if total is None else total + found
    return total


def save_png(path, image):
    import OpenImageIO as oiio

    image = np.ascontiguousarray(np.clip(np.round(image), 0, 255).astype(np.uint8))
    out = oiio.ImageBuf(oiio.ImageSpec(image.shape[1], image.shape[0], 3, oiio.UINT8))
    out.set_pixels(oiio.ROI(), image)
    if not out.write(str(path)):
        raise OSError(out.geterror())


def prepare(frames, work, spread, height):
    size = CROPS[height]
    zoom = height / 832
    count = len(list(frames.glob("*.exr")))
    if count % 4 != 1:
        raise ValueError(f"Video diffusion needs 4n + 1 frames, not {count}")
    with ThreadPoolExecutor(8) as pool:
        shots = list(pool.map(lambda i: layers(frames, i), range(count)))
        lights = list(pool.map(lambda i: light_on(frames, i), range(count)))
    joints = json.loads((frames / "joints.json").read_text(encoding="utf-8"))
    h, w = shots[0][1].shape
    if joints["size"] != [w, h]:
        raise ValueError(f"Joints are for {joints['size']}, frames are {[w, h]}")
    named = [
        dict(zip(joints["names"], np.array(joints["frames"][f"{i:04d}"]), strict=True))
        for i in range(count)
    ]
    boxes = [
        extent(index, np.array([*at.values()]))
        for (_, index, _), at in zip(shots, named, strict=True)
    ]
    here = [i for i, box in enumerate(boxes) if box is not None]
    if not here:
        raise ValueError("This passenger is never in view")
    boxes = [boxes[min(here, key=lambda k: abs(k - i))] for i in range(count)]
    heads = [(at["l_ear"][:2] + at["r_ear"][:2]) / 2 for at in named]
    windows = follow_windows(boxes, heads)

    def crop(i):
        (colour, index, z), window = shots[i], windows[i]
        hers = (index == PERSON).astype(np.float32)
        body = resample(hers, window, size) > 0.5
        video = resample(colour, window, size)
        near = np.zeros(size[::-1])
        view = window
        if (frames / AROUND / f"{i:04d}.exr").is_file():
            outside = beyond(window, (w, h), size)
            video = hall_only(video, body, outside)
            index, z = (np.pad(v, 1) for v in passes(frames / AROUND / f"{i:04d}.exr"))
            view = window + np.array([w, h, w, h]) / 2 + 1
            body = resample((index == PERSON).astype(np.float32), view, size) > 0.5
        if body.any():
            far = float(z[index == PERSON].max())
            z = resample(np.where(index == PERSON, z, far), view, size)
            near = near_depth(z, body) * body * 255
        scale = np.array(
            [size[0] / (window[2] - window[0]), size[1] / (window[3] - window[1])]
        )
        points = {
            k: (*((v[:2] - window[:2]) * scale), v[2]) for k, v in named[i].items()
        }
        out = {
            "video": video.round().astype("u1"),
            # The case stays rendered, but her hand must be free to close on it.
            "mask": grow(body, round(spread * zoom)),
            "depth": near.round().astype("u1"),
            "pose": stick_figure(points, size),
        }
        if lights[i] is not None:
            # Half the crop's size is plenty for light, and only her own counts.
            half = size[0] // 2, size[1] // 2
            share = resample(hers, window, half)[..., None]
            own = resample(lights[i] * hers[..., None], window, half)
            own = np.where(share > 0.02, own / np.maximum(share, 0.02), 0)
            out["light"] = own.astype(np.float16)
        return out

    with ThreadPoolExecutor(8) as pool:
        crops = list(pool.map(crop, range(count)))
    found = {k: np.array([c[k] for c in crops]) for k in crops[0]}
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / "control.npz", windows=windows, **found)
    print("PREPARED", count, "frames, mask", f"{found['mask'].mean():.3f}")


def prompt(who):
    """The words for a traveller and an action, `mei:away`, or with a case, `mei`."""
    name, _, action = who.partition(":")
    look = TRAVELLERS[name]
    action = ACTIONS[action or "case"]
    return PROMPT.format(look=look[0].upper() + look[1:], action=action)


def same_words(encoded, who):
    """Refuse a prompt that was encoded before the traveller's looks were changed.

    The clip would show a mix of the old words and the new photo.
    """
    with encoded.open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    if header.get("__metadata__", {}).get(who) != prompt(who):
        raise SystemExit(f"{encoded} has other words for {who}: run describe again")


def describe(model, work, who):
    """Encode the prompt of invented travellers."""
    import os

    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import ftfy
    import torch
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokens = AutoTokenizer.from_pretrained(model / "tokenizer")
    split = {}
    if torch.cuda.is_available():
        # 11 GB of weights: more than the GPU holds, and nearly all of the RAM.
        split = {"device_map": "auto", "max_memory": {0: "6GiB", "cpu": "9GiB"}}
    encoder = UMT5EncoderModel.from_pretrained(
        model / "text_encoder", dtype=torch.bfloat16, **split
    ).eval()
    out = {}
    said = {name: prompt(name) for name in who}
    for name, text in (said | {"negative": NEGATIVE}).items():
        text = " ".join(ftfy.fix_text(text).split())
        batch = tokens(
            text,
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            batch = batch.to(encoder.device)
            state = encoder(batch.input_ids, batch.attention_mask).last_hidden_state
        state = state.cpu()
        # Wan pads with zeros, not with the encoder's output for padding.
        length = int(batch.attention_mask.sum())
        state[:, length:] = 0
        out[name] = state.contiguous()
        print("ENCODED", name, length, "tokens")
    save_file(out, work / "prompt.safetensors", metadata=said)


def backdrop(image, body):
    """The render in the band around the body, without the rim she shines through."""
    rim = grow(body, 3) & ~body
    behind, known = around(image.astype(np.float32), ~(rim | body), 6)
    return np.where((rim & known)[..., None], behind.round(), image)


def control_image(data, control, count=None):
    """What the model sees inside the mask; the render stays around it.

    The skeleton stands alone. Drawn over the depth, its lines came out as straps
    across the face and stripes down the jeans.

    The band around the body shows the hall. Wan 2.1 fills a black band itself, but
    Wan 2.2 paints it as a black outline, and the depth of the hall as one too. A
    grey band works, but then her hand misses the handle.
    """
    video, mask = data["video"][:count], data["mask"][:count]
    if control == "mask":
        fill = np.full_like(video, 128)
    elif control == "depth":
        depth = data["depth"][:count]
        behind = [backdrop(*shot) for shot in zip(video, depth > 0, strict=True)]
        fill = np.where(depth[..., None] > 0, depth[..., None], behind)
    else:
        fill = data[control][:count]
    return np.where(mask[..., None], fill, video).astype(np.uint8), mask


def relay(total, longest):
    """Split a long clip so that each part starts on the last frame before it."""
    if total % 4 != 1 or longest % 4 != 1:
        raise ValueError("Video diffusion needs 4n + 1 frames")
    starts = range(0, max(total - 1, 1), longest - 1)
    return [(a, min(a + longest, total)) for a in starts]


def peak_memory():
    """The most memory that this process has held, in bytes."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def mapped_gguf(path):
    """GGUF tensors that stay in the file until a block needs them.

    Diffusers copies every tensor into RAM first. The 14B model then takes 12 GB
    before anything runs, and a 16 GB machine kills the process.
    """
    import gguf
    import torch
    from diffusers.quantizers.gguf.utils import GGUFParameter

    plain = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    out = {}
    for tensor in gguf.GGUFReader(path, mode="c").tensors:
        data = torch.from_numpy(tensor.data)
        kind = tensor.tensor_type
        if kind not in plain:
            data = GGUFParameter(data, quant_type=kind)
        out[tensor.name] = data
    return out


def in_pieces(forward, pieces=6):
    """Run a layer that treats every token alone on a few tokens at a time.

    The feed-forward layer widens all tokens at once. That is the memory peak,
    and with a reference photo it no longer fits in 8 GB.
    """

    def run(tokens, *args, **kwargs):
        import torch

        parts = [forward(t, *args, **kwargs) for t in tokens.chunk(pieces, dim=1)]
        return torch.cat(parts, dim=1)

    return run


def load_painter(model, weights, config, lora, shift, device):
    import torch
    from diffusers import (
        AutoencoderKLWan,
        GGUFQuantizationConfig,
        WanVACEPipeline,
        WanVACETransformer3DModel,
    )
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    vae = AutoencoderKLWan.from_pretrained(
        model, subfolder="vae", torch_dtype=torch.float32
    )
    parts = {"vae": vae, "text_encoder": None, "tokenizer": None}
    stages = ("transformer", "transformer_2")
    for stage, path in zip(stages, weights, strict=False):
        parts[stage] = WanVACETransformer3DModel.from_single_file(
            mapped_gguf(path),
            config=str(config),
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
        )
    pipe = WanVACEPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, **parts)
    if len(weights) == 2:
        pipe.register_to_config(boundary_ratio=HANDOVER)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=shift
    )
    for second, path in enumerate(lora):
        pipe.load_lora_weights(
            str(path.parent),
            weight_name=path.name,
            load_into_transformer_2=bool(second),
        )
    if device == "mps":
        pipe.to(device)
    elif weights:
        # The weights visit the GPU one block at a time. Only with a stream does
        # diffusers drop them afterwards; without it, it copies them back to RAM.
        pipe.vae.to(device)
        for net in filter(None, (pipe.transformer, pipe.transformer_2)):
            for block in [*net.blocks, *net.vace_blocks]:
                block.ffn.forward = in_pieces(block.ffn.forward)
            # Eight copies of the control features otherwise wait on the GPU all along.
            for block in net.vace_blocks:
                block.register_forward_hook(lambda _, __, out: (out[0].cpu(), out[1]))
            net.enable_group_offload(
                onload_device=torch.device(device),
                offload_device=torch.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=True,
                low_cpu_mem_usage=True,
            )
    else:
        pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_tiling()
    return pipe


def paint(
    model,
    work,
    out,
    control,
    steps,
    count,
    seed,
    strength,
    guidance,
    who,
    weights,
    config,
    lora,
    reference,
    shift,
    longest,
    keep,
):
    import os
    import time

    # 65 frames fit in 8 GB only without fragmentation, and torch reads this once.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Transformers 5 otherwise downloads unpinned kernel code from the Hub.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    same_words(work / "prompt.safetensors", who)
    video, mask = control_image(np.load(work / "control.npz"), control, count)
    parts, done = relay(len(video), longest), []
    if keep:
        parts = [part for part in parts if part[0] >= keep]
        if not parts or parts[0][0] != keep:
            raise SystemExit(f"No part of this clip starts on frame {keep}")
        with np.load(out / "painted.npz") as before:
            done = [*before["frames"][: keep + 1]]
    device = "cuda" if torch.cuda.is_available() else "mps"
    if device == "cuda":
        # The scheduler solves a small system from step three on. cuSOLVER needs
        # its own memory for that, and by then the model has taken all of it.
        torch.linalg.solve(torch.eye(2, device=device), torch.ones(2, device=device))
    pipe = load_painter(model, weights, config, lora, shift, device)
    words = load_file(work / "prompt.safetensors")
    start = time.time()
    for first, last in parts:
        seen, free = video[first:last].copy(), mask[first:last].copy()
        if done:
            seen[0], free[0] = done[-1], False
        frames = pipe(
            video=[Image.fromarray(f) for f in seen],
            mask=[Image.fromarray((m * 255).astype("u1")) for m in free],
            reference_images=[Image.open(p).convert("RGB") for p in reference] or None,
            prompt_embeds=words[who].to(device, torch.bfloat16),
            negative_prompt_embeds=words["negative"].to(device, torch.bfloat16),
            conditioning_scale=strength,
            height=video.shape[1],
            width=video.shape[2],
            num_frames=len(seen),
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="np",
        ).frames[0]
        fresh = (np.asarray(frames) * 255).round().astype("u1")
        done.extend(fresh[1:] if done else fresh)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "painted.npz", frames=done)
    note = {"control": control, "steps": steps, "frames": len(video), "seed": seed}
    note |= {"strength": strength, "guidance": guidance, "shift": shift, "who": who}
    note["weights"] = [p.name for p in weights] or [model.name]
    note["lora"] = [p.name for p in lora]
    note["reference"] = [p.name for p in reference]
    note["seconds"] = round(time.time() - start)
    if device == "cuda":
        note["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    else:
        note["mps_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    note["ram_gb"] = round(peak_memory() / 1e9, 2)
    (out / "run.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("PAINTED", note)


def restore(frames, work, out, feather=FEATHER):
    """Put the generated passenger back into the full rendered frame."""
    with np.load(work / "control.npz") as stored:
        data = {k: stored[k] for k in ("mask", "windows")}
    painted = np.load(out / "painted.npz")["frames"]
    folder = out / "full"
    folder.mkdir(exist_ok=True)

    def paste(i):
        image = painted[i]
        colour, index, depth = layers(frames, i)
        h, w = index.shape
        x0, y0, x1, y1 = data["windows"][i]
        # The part of the frame under the crop. Ten metres away that is 50 x 90
        # pixels, each an average of 14 x 14 samples: too slow for the whole frame.
        left, top = max(int(x0), 0), max(int(y0), 0)
        right, low = min(int(np.ceil(x1)), w), min(int(np.ceil(y1)), h)
        size, part = (right - left, low - top), np.s_[top:low, left:right]
        # Where it falls inside the crop, in crop pixels.
        tall, wide = data["mask"][i].shape
        sx, sy = wide / (x1 - x0), tall / (y1 - y0)
        back = (
            (left - x0) * sx,
            (top - y0) * sy,
            (right - x0) * sx,
            (low - y0) * sy,
        )
        weight = soft_edge(data["mask"][i], max(1, round(feather * tall / 832)))
        weight = np.pad(weight, 1)
        shifted = tuple(v + 1 for v in back)
        alpha = np.zeros((h, w, 1), np.float32)
        alpha[part] = resample(weight, shifted, size)[..., None]
        # The generated band around the body also covers the handle and the shell.
        still = kept(index, depth, data["windows"][i])
        alpha[still] = 0
        fresh = soften(resample(image, back, size))
        full = colour * (1 - alpha)
        full[part] += fresh * alpha[part]
        full = unmix(colour.astype(np.float32), full, index, still)
        save_png(folder / f"{i:04d}.png", full)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(paste, range(len(painted))))
    print("RESTORED", len(painted), "frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, places in (
        ("prepare", ("frames", "work")),
        ("describe", ("model", "work")),
        ("paint", ("model", "work", "out")),
        ("restore", ("frames", "work", "out")),
    ):
        command = commands.add_parser(name)
        for place in places:
            command.add_argument(place, type=Path)
        if name == "prepare":
            command.add_argument("--spread", type=int, default=SPREAD)
            command.add_argument("--height", type=int, choices=CROPS, default=832)
        if name == "describe":
            command.add_argument(
                "--who", nargs="+", default=[*TRAVELLERS], metavar="NAME[:ACTION]"
            )
        if name == "paint":
            command.add_argument(
                "--control", choices=("mask", "depth", "pose"), default="depth"
            )
            # For Wan 2.2 with its 4-step LoRAs. Undistilled models want 30 steps, a
            # guidance of 5 and a shift of 3.
            command.add_argument("--steps", type=int, default=4)
            command.add_argument("--count", type=int, help="Stop early, to preview")
            command.add_argument("--longest", type=int, default=65)
            command.add_argument(
                "--keep", type=int, default=0, help="Paint OUT again from this frame on"
            )
            command.add_argument("--seed", type=int, default=7)
            command.add_argument("--strength", type=float, default=1.0)
            command.add_argument("--guidance", type=float, default=1.0)
            command.add_argument("--shift", type=float, default=5.0)
            command.add_argument("--who", default="lin")
            command.add_argument(
                "--weights", type=Path, nargs="*", default=[], help="14B weights, GGUF"
            )
            command.add_argument("--config", type=Path, help="Folder of its config")
            command.add_argument("--lora", type=Path, nargs="*", default=[])
            command.add_argument("--reference", type=Path, nargs="*", default=[])
    args = vars(parser.parse_args())
    globals()[args.pop("command")](**args)


if __name__ == "__main__":
    main()

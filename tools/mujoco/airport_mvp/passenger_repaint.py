"""Repaint the walking passenger with a video diffusion model.

The hall and the carry-on stay rendered. Only the passenger's silhouette is
generated, so the gait, camera and light come from the simulation. The prompt
describes an invented person: the scans show real people, and generating one of
them walking through a named airport would show something they never did.

    python passenger_repaint.py prepare FRAMES WORK      # Blender's Python
    python passenger_repaint.py describe MODEL WORK      # 12 GB, RAM plus GPU
    python passenger_repaint.py paint MODEL WORK OUT     # 8 GB GPU
    python passenger_repaint.py restore FRAMES WORK OUT  # Blender's Python

MODEL is Wan-AI/Wan2.1-VACE-1.3B-diffusers (Apache-2.0).
"""

import argparse
import json
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 480, 832
PERSON = 1
# Crop pixels generated beyond the old silhouette. With 10 the sweater grew a
# halo of wool. The seam must fade out inside this band, or the old passenger
# shows through.
SPREAD, FEATHER = 6, 5
PROMPT = (
    "Documentary video from a low camera in a bright modern airport departure "
    "hall. A young Chinese woman with long straight black hair, wearing a plain "
    "off-white fine-knit sweater, faded light-wash blue straight-leg jeans and "
    "white sneakers, walks towards the camera at an easy pace, pulling a light "
    "blue suitcase beside her with her right hand. Natural skin, soft daylight "
    "from the glass roof, real fabric folds that shift with every step, sharp "
    "photographic detail."
)
NEGATIVE = (
    "3D render, CGI, video game character, plastic skin, mannequin, doll, "
    "cartoon, painting, overexposed, blurry, deformed hands, extra fingers, "
    "extra limbs, fused legs, floating feet, sliding feet, fuzzy halo, "
    "oversaturated colours, text, watermark"
)


def follow_windows(boxes, size, *, margin=1.18):
    """Crop windows that hold the passenger at one steady size and centre.

    She covers a third of the first frame and nearly all of the last. A small
    face gets too few latent cells to come out as a face. The windows follow
    smooth curves, because a window that jumps with each step shakes the hall.
    """
    boxes = np.asarray(boxes, float)
    width, height = size
    t = np.linspace(-1, 1, len(boxes))
    aspect = WIDTH / HEIGHT
    tall = boxes[:, 3] - boxes[:, 1]
    wide = (boxes[:, 2] - boxes[:, 0]) / aspect
    need = np.maximum(tall, wide) * margin
    # Fit the reciprocal: apparent size grows as one over the distance.
    fit = 1 / np.polyval(np.polyfit(t, 1 / need, 3), t)
    fit = np.minimum(fit * max(1, (need / margin * 1.04 / fit).max()), height)
    centre = [
        np.polyval(np.polyfit(t, (boxes[:, i] + boxes[:, i + 2]) / 2, 3), t)
        for i in (0, 1)
    ]
    half_w, half_h = fit * aspect / 2, fit / 2
    x = np.clip(centre[0], half_w, width - half_w)
    y = np.clip(centre[1], half_h, height - half_h)
    windows = np.stack([x - half_w, y - half_h, x + half_w, y + half_h], axis=1)
    # A window that reaches the edge of the frame stops dead. Averaging eases it
    # in, and an average of windows inside the frame is itself inside.
    kernel = np.hanning(17)[1:-1]
    padded = np.pad(windows, [(7, 7), (0, 0)], mode="edge")
    return np.stack(
        [np.convolve(c, kernel / kernel.sum(), mode="valid") for c in padded.T], axis=1
    )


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


def near_depth(depth, mask):
    """Closer is brighter, as in the depth maps VACE was trained with.

    Brightness is metres from the body's middle. Stretching each frame to its
    own range makes the whole body flicker as a foot swings forward. Black
    stands for the far background, so the body stays well above it.
    """
    depth = np.asarray(depth)
    return np.clip(0.72 - 0.55 * (depth - np.median(depth[mask])), 0.4, 1)


def layers(folder, i):
    import OpenImageIO as oiio

    path = str(folder / f"{i:04d}.exr")
    found = {}
    for part in range(oiio.ImageBuf(path).nsubimages):
        image = oiio.ImageBuf(path, part, 0)
        for k, name in enumerate(image.spec().channelnames):
            if name.endswith(("Depth.Z", "Object Index.X")):
                found[name.split(".")[-2]] = image.get_pixels(oiio.FLOAT)[..., k]
    colour = oiio.ImageBuf(str(folder / f"{i:04d}.png")).get_pixels(oiio.UINT8)
    return colour[..., :3], np.round(found["Object Index"]), found["Depth"]


def save_png(path, image):
    import OpenImageIO as oiio

    image = np.ascontiguousarray(np.clip(np.round(image), 0, 255).astype(np.uint8))
    out = oiio.ImageBuf(oiio.ImageSpec(image.shape[1], image.shape[0], 3, oiio.UINT8))
    out.set_pixels(oiio.ROI(), image)
    if not out.write(str(path)):
        raise OSError(out.geterror())


def prepare(frames, work, spread):
    count = len(list(frames.glob("*.exr")))
    if count % 4 != 1:
        raise ValueError(f"Video diffusion needs 4n + 1 frames, not {count}")
    shots = [layers(frames, i) for i in range(count)]
    boxes = []
    for _, index, _ in shots:
        ys, xs = np.nonzero(index == PERSON)
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    h, w = shots[0][1].shape
    windows = follow_windows(boxes, (w, h))
    video, mask, depth = [], [], []
    for (colour, index, z), window in zip(shots, windows, strict=True):
        person = resample((index == PERSON).astype(np.float32), window, (WIDTH, HEIGHT))
        body = person > 0.5
        video.append(resample(colour, window, (WIDTH, HEIGHT)).round().astype("u1"))
        # The case stays rendered, but her hand must be free to close on it.
        mask.append(grow(body, spread))
        far = float(z[index == PERSON].max())
        z = resample(np.where(index == PERSON, z, far), window, (WIDTH, HEIGHT))
        depth.append((near_depth(z, body) * body * 255).round().astype("u1"))
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        work / "control.npz", video=video, mask=mask, depth=depth, windows=windows
    )
    print("PREPARED", count, "frames, mask", f"{np.mean(mask):.3f}")


def describe(model, work):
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
    for name, text in (("prompt", PROMPT), ("negative", NEGATIVE)):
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
    save_file(out, work / "prompt.safetensors")


def paint(model, work, out, control, steps, count, seed, strength, guidance):
    import os
    import time

    # 65 frames fit in 8 GB only without fragmentation, and torch reads this once.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Transformers 5 otherwise downloads unpinned kernel code from the Hub.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from PIL import Image
    from safetensors.torch import load_file

    data = np.load(work / "control.npz")
    video, mask, depth = (data[k][:count] for k in ("video", "mask", "depth"))
    fill = {"mask": np.full_like(video, 128), "depth": np.stack([depth] * 3, -1)}
    video = np.where(mask[..., None], fill[control], video).astype(np.uint8)
    device = "cuda" if torch.cuda.is_available() else "mps"
    # The scheduler solves a small system from step three on. cuSOLVER needs its
    # own memory for that, and by then the model has taken all of it.
    torch.linalg.solve(torch.eye(2, device=device), torch.ones(2, device=device))
    vae = AutoencoderKLWan.from_pretrained(
        model, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanVACEPipeline.from_pretrained(
        model, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=3.0
    )
    pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_tiling()
    words = load_file(work / "prompt.safetensors")
    start = time.time()
    frames = pipe(
        video=[Image.fromarray(f) for f in video],
        mask=[Image.fromarray((m * 255).astype("u1")) for m in mask],
        prompt_embeds=words["prompt"].to(device, torch.bfloat16),
        negative_prompt_embeds=words["negative"].to(device, torch.bfloat16),
        conditioning_scale=strength,
        height=HEIGHT,
        width=WIDTH,
        num_frames=len(video),
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=torch.Generator("cpu").manual_seed(seed),
        output_type="np",
    ).frames[0]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "painted.npz", frames=(np.asarray(frames) * 255).round().astype("u1")
    )
    note = {"control": control, "steps": steps, "frames": len(video), "seed": seed}
    note |= {"strength": strength, "guidance": guidance}
    note["seconds"] = round(time.time() - start)
    if device == "cuda":
        note["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / "run.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("PAINTED", note)


def restore(frames, work, out, feather=FEATHER):
    """Put the generated passenger back into the full rendered frame."""
    data = np.load(work / "control.npz")
    painted = np.load(out / "painted.npz")["frames"]
    folder = out / "full"
    folder.mkdir(exist_ok=True)
    for i, image in enumerate(painted):
        colour, index, _ = layers(frames, i)
        h, w = index.shape
        x0, y0, x1, y1 = data["windows"][i]
        # Where the full frame falls inside the crop, in crop pixels.
        sx, sy = WIDTH / (x1 - x0), HEIGHT / (y1 - y0)
        back = (-x0 * sx, -y0 * sy, (w - x0) * sx, (h - y0) * sy)
        weight = soft_edge(data["mask"][i], feather)
        weight = np.pad(weight, 1)
        shifted = tuple(v + 1 for v in back)
        alpha = resample(weight, shifted, (w, h))[..., None]
        fresh = resample(image, back, (w, h))
        save_png(folder / f"{i:04d}.png", colour * (1 - alpha) + fresh * alpha)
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
        if name == "paint":
            command.add_argument(
                "--control", choices=("mask", "depth"), default="depth"
            )
            command.add_argument("--steps", type=int, default=30)
            command.add_argument("--count", type=int, default=65)
            command.add_argument("--seed", type=int, default=7)
            command.add_argument("--strength", type=float, default=1.0)
            command.add_argument("--guidance", type=float, default=5.0)
    args = vars(parser.parse_args())
    globals()[args.pop("command")](**args)


if __name__ == "__main__":
    main()

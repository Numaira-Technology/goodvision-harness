"""Repaint the walking passenger with a video diffusion model.

The hall and the carry-on stay rendered. Only the passenger's silhouette is
generated, so the gait, camera and light come from the simulation. The prompt
describes an invented person: the scans show real people, and generating one of
them walking through a named airport would show something they never did.

    python passenger_repaint.py prepare FRAMES WORK      # Blender's Python
    python passenger_repaint.py describe MODEL WORK      # 12 GB, RAM plus GPU
    python passenger_repaint.py paint MODEL WORK OUT     # 8 GB GPU
    python passenger_repaint.py restore FRAMES WORK OUT  # Blender's Python

MODEL is Wan-AI/Wan2.1-VACE-1.3B-diffusers (Apache-2.0). It also lends its VAE
and scheduler to the 14B model: --weights QuantStack/Wan2.1_14B_VACE-GGUF with
--config from Wan-AI/Wan2.1-VACE-14B-diffusers, and --lora from
lightx2v/Wan2.1-Distill-Loras, which cuts 30 guided steps to 4 plain ones. All
are Apache-2.0.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

# Crop sizes the video models know, by height. The large one shows a face better
# but holds 2.25 times the pixels: in 8 GB it needs --longest 33.
CROPS = {832: (480, 832), 1248: (720, 1248)}
ASPECT = 480 / 832
PERSON = 1
# Crop pixels generated beyond the old silhouette. With 10 the sweater grew a
# halo of wool. The seam must fade out inside this band, or the old passenger
# shows through.
SPREAD, FEATHER = 6, 5
# Extra brightness on the face per metre above its surroundings.
RELIEF = 1.5
PROMPT = (
    "Documentary video from a low camera in a bright modern airport departure "
    "hall. {look}, walks at an easy pace with the head up, looking straight ahead "
    "in the direction of travel, pulling a light blue suitcase with the right "
    "hand. Natural skin, soft daylight from the glass roof, real fabric folds that "
    "shift with every step, sharp photographic detail."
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


def follow_windows(boxes, size, *, margin=1.18):
    """Crop windows that hold the passenger at one steady size and centre.

    She covers a third of the first frame and nearly all of the last. A small
    face gets too few latent cells to come out as a face. The windows follow
    smooth curves, because a window that jumps with each step shakes the hall.
    """
    boxes = np.asarray(boxes, float)
    width, height = size
    x, y = (glide((boxes[:, i] + boxes[:, i + 2]) / 2) for i in (0, 1))
    wide = 2 * np.maximum(boxes[:, 2] - x, x - boxes[:, 0]) / ASPECT
    tall = 2 * np.maximum(boxes[:, 3] - y, y - boxes[:, 1])
    need = np.maximum(tall, wide)
    fit = glide(need * margin)
    fit = np.minimum(fit * max(1, (need * 1.04 / fit).max()), height)
    half_w, half_h = fit * ASPECT / 2, fit / 2
    x = np.clip(x, half_w, width - half_w)
    y = np.clip(y, half_h, height - half_h)
    windows = np.stack([x - half_w, y - half_h, x + half_w, y + half_h], axis=1)
    # A window that reaches the edge of the frame stops dead. Averaging eases it
    # in, and an average of windows inside the frame is itself inside.
    kernel = np.hanning(17)[1:-1]
    padded = np.pad(windows, [(7, 7), (0, 0)], mode="edge")
    windows = np.stack(
        [np.convolve(c, kernel / kernel.sum(), mode="valid") for c in padded.T], axis=1
    )
    out = np.maximum(windows[:, :2] - boxes[:, :2], boxes[:, 2:] - windows[:, 2:])
    if out.max() > 1:
        raise ValueError(f"Frame {out.max(axis=1).argmax()} leaves the crop window")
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


def local_mean(image, radius):
    """Two box blurs in a row, which cost the same at any radius."""
    out = np.asarray(image, np.float64)
    for _ in range(2):
        for axis in (0, 1):
            n = out.shape[axis]
            pad = [(0, 0), (0, 0)]
            pad[axis] = (radius + 1, radius)
            total = np.cumsum(np.pad(out, pad), axis=axis)
            high = np.take(total, np.arange(n) + 2 * radius + 1, axis=axis)
            out = (high - np.take(total, np.arange(n), axis=axis)) / (2 * radius + 1)
    return out


def near_depth(depth, mask, head=None, relief=0.0, radius=14):
    """Closer is brighter, as in the depth maps VACE was trained with.

    Brightness is metres from the body's middle. Stretching each frame to its
    own range makes the whole body flicker as a foot swings forward. Black
    stands for the far background, so the body stays well above it.

    On that scale a nose is worth four grey levels, and the model turned the head
    to look aside. Relief against the surroundings, weighted by head, brings the
    face back. On the whole body it printed the rendered sweater's folds on a
    T-shirt.
    """
    depth = np.asarray(depth)
    out = 0.72 - 0.55 * (depth - np.median(depth[mask]))
    if head is not None:
        inside = np.where(mask, depth, 0)
        # Radius one, because single strands of hair are noise at this size.
        smooth, around = (
            local_mean(inside, r) / np.maximum(local_mean(mask, r), 1e-6)
            for r in (1, radius)
        )
        out = out + np.clip(relief * (around - smooth), -0.15, 0.15) * head
    return np.clip(out, 0.4, 1)


def head_weight(points, size):
    """One on the head, fading out over the neck and the hair below it."""
    ears = (np.array(points["l_ear"][:2]) + points["r_ear"][:2]) / 2
    neck = np.array(points["neck"][:2])
    reach = 1.3 * np.linalg.norm(neck - ears)
    grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), axis=-1)
    away = np.linalg.norm(grid - (ears + 0.1 * (ears - neck)), axis=-1) / reach
    return np.clip(3 - 3 * away, 0, 1)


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


def prepare(frames, work, spread, height, relief):
    size = CROPS[height]
    zoom = height / 832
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
    video, mask, depth, pose = [], [], [], []
    joints = None
    if (frames / "joints.json").exists():
        joints = json.loads((frames / "joints.json").read_text(encoding="utf-8"))
        if joints["size"] != [w, h]:
            raise ValueError(f"Joints are for {joints['size']}, frames are {[w, h]}")
    for i, ((colour, index, z), window) in enumerate(zip(shots, windows, strict=True)):
        person = resample((index == PERSON).astype(np.float32), window, size)
        body = person > 0.5
        video.append(resample(colour, window, size).round().astype("u1"))
        # The case stays rendered, but her hand must be free to close on it.
        mask.append(grow(body, round(spread * zoom)))
        far = float(z[index == PERSON].max())
        z = resample(np.where(index == PERSON, z, far), window, size)
        head = None
        if joints:
            at = np.array(joints["frames"][f"{i:04d}"])
            at[:, 0] = (at[:, 0] - window[0]) * size[0] / (window[2] - window[0])
            at[:, 1] = (at[:, 1] - window[1]) * size[1] / (window[3] - window[1])
            points = dict(zip(joints["names"], at, strict=True))
            head = head_weight(points, size)
            pose.append(stick_figure(points, size))
        near = near_depth(z, body, head, relief, round(14 * zoom))
        depth.append((near * body * 255).round().astype("u1"))
    work.mkdir(parents=True, exist_ok=True)
    extra = {"pose": pose} if joints else {}
    np.savez_compressed(
        work / "control.npz",
        video=video,
        mask=mask,
        depth=depth,
        windows=windows,
        **extra,
    )
    print("PREPARED", count, "frames, mask", f"{np.mean(mask):.3f}")


def describe(model, work):
    """Encode the prompt of every invented traveller."""
    import os

    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import ftfy
    import torch
    from passenger_people import TRAVELLERS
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
    said = {
        who: PROMPT.format(look=look[0].upper() + look[1:])
        for who, look in TRAVELLERS.items()
    }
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
    save_file(out, work / "prompt.safetensors")


def control_image(data, control, count=None):
    """What the model sees inside the mask; the render stays around it.

    The skeleton stands alone. Drawn over the depth, its lines came out as straps
    across the face and stripes down the jeans.
    """
    video, mask = data["video"][:count], data["mask"][:count]
    if control == "mask":
        fill = np.full_like(video, 128)
    elif control == "depth":
        fill = np.stack([data["depth"][:count]] * 3, -1)
    else:
        fill = data[control][:count]
    return np.where(mask[..., None], fill, video).astype(np.uint8), mask


def relay(total, longest):
    """Split a long clip so that each part starts on the last frame before it."""
    if total % 4 != 1 or longest % 4 != 1:
        raise ValueError("Video diffusion needs 4n + 1 frames")
    starts = range(0, max(total - 1, 1), longest - 1)
    return [(a, min(a + longest, total)) for a in starts]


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
    if weights:
        parts["transformer"] = WanVACETransformer3DModel.from_single_file(
            mapped_gguf(weights),
            config=str(config),
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
        )
    pipe = WanVACEPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, **parts)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=shift
    )
    if lora:
        pipe.load_lora_weights(str(lora.parent), weight_name=lora.name)
    if device == "mps":
        pipe.to(device)
    elif weights:
        # The weights visit the GPU one block at a time. Only with a stream does
        # diffusers drop them afterwards; without it, it copies them back to RAM.
        pipe.vae.to(device)
        for block in [*pipe.transformer.blocks, *pipe.transformer.vace_blocks]:
            block.ffn.forward = in_pieces(block.ffn.forward)
        # Eight copies of the control features otherwise wait on the GPU all along.
        for block in pipe.transformer.vace_blocks:
            block.register_forward_hook(lambda _, __, out: (out[0].cpu(), out[1]))
        pipe.transformer.enable_group_offload(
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
):
    import os
    import resource
    import time

    # 65 frames fit in 8 GB only without fragmentation, and torch reads this once.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Transformers 5 otherwise downloads unpinned kernel code from the Hub.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    video, mask = control_image(np.load(work / "control.npz"), control, count)
    parts = relay(len(video), longest)
    device = "cuda" if torch.cuda.is_available() else "mps"
    if device == "cuda":
        # The scheduler solves a small system from step three on. cuSOLVER needs
        # its own memory for that, and by then the model has taken all of it.
        torch.linalg.solve(torch.eye(2, device=device), torch.ones(2, device=device))
    pipe = load_painter(model, weights, config, lora, shift, device)
    words = load_file(work / "prompt.safetensors")
    start = time.time()
    done = []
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
    note |= {"weights": weights.name if weights else model.name}
    note |= {"lora": lora.name if lora else None}
    note["reference"] = [p.name for p in reference]
    note["seconds"] = round(time.time() - start)
    if device == "cuda":
        note["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    else:
        note["mps_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    note["ram_gb"] = round(peak / (1e9 if sys.platform == "darwin" else 1e6), 2)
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
        tall, wide = data["mask"][i].shape
        sx, sy = wide / (x1 - x0), tall / (y1 - y0)
        back = (-x0 * sx, -y0 * sy, (w - x0) * sx, (h - y0) * sy)
        weight = soft_edge(data["mask"][i], round(feather * tall / 832))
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
            command.add_argument("--height", type=int, choices=CROPS, default=832)
            command.add_argument("--relief", type=float, default=RELIEF)
        if name == "paint":
            command.add_argument(
                "--control", choices=("mask", "depth", "pose"), default="depth"
            )
            command.add_argument("--steps", type=int, default=30)
            command.add_argument("--count", type=int, help="Stop early, to preview")
            command.add_argument("--longest", type=int, default=65)
            command.add_argument("--seed", type=int, default=7)
            command.add_argument("--strength", type=float, default=1.0)
            command.add_argument("--guidance", type=float, default=5.0)
            command.add_argument("--shift", type=float, default=3.0)
            command.add_argument("--who", default="lin")
            command.add_argument("--weights", type=Path, help="14B weights, GGUF")
            command.add_argument("--config", type=Path, help="Folder of its config")
            command.add_argument("--lora", type=Path)
            command.add_argument("--reference", type=Path, nargs="*", default=[])
    args = vars(parser.parse_args())
    globals()[args.pop("command")](**args)


if __name__ == "__main__":
    main()

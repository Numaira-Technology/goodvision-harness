"""Invented travellers: how they look, and a reference photo of each.

    python passenger_people.py MODEL GGUF OUT [--who lin] [--seed 1]

MODEL is Tongyi-MAI/Z-Image-Turbo and GGUF is unsloth/Z-Image-Turbo-GGUF, both
Apache-2.0. The photos come from text alone. A photo or scan of a real person
must not be used: the video would show them somewhere they never were.
"""

import argparse
import json
import time
from pathlib import Path

# The clothes follow the silhouettes of the rendered passengers: lin suits F, qiu
# Rocketbox's f01 and zhou its m01, the others the CAST of passenger_scene.py. Depth
# shows every hem, so a short sleeve on a rendered long one splits open. The words
# ask for wear because the video copies the photo's cloth: from tidy clothes it
# painted them fresh from the shop, and neither 20 undistilled steps nor a 720p crop
# changed that. Mild creases get lost on the way, so ask for more than the clip
# should show. Not so with dirt: "grimy" and "dirty" made a traveller look as if he
# came from a building site.
TRAVELLERS = {
    "lin": (
        "a Chinese woman in her late twenties with long straight black hair, "
        "wearing a faded sage-green slub cotton T-shirt with short sleeves, worn "
        "untucked and badly crumpled as if just pulled out of a packed suitcase, "
        "with sharp fold lines across the chest, deep creases radiating from the "
        "armpits and bunched wrinkles at the waist, old light-wash blue "
        "straight-leg jeans with worn whiskers at the hips and creased knees, and "
        "scuffed plain white sneakers"
    ),
    "qiu": (
        "a Chinese woman in her early fifties with short wavy black hair tied back, "
        "wearing a slightly faded navy linen-cotton blouse with elbow-length "
        "sleeves, rumpled after a long flight with deep creases at the waist, elbows "
        "and armpits and a visible weave, old dark-blue jeans with worn whiskers at "
        "the hips, creased knees and stacked hems, and scuffed dark brown leather "
        "loafers"
    ),
    "zhou": (
        "a Chinese man in his mid thirties with short black hair, wearing a washed "
        "light-grey pique polo shirt, rumpled after a long flight with a curling "
        "collar and creases across the belly and under the arms, knee-length khaki "
        "cotton twill shorts with sitting creases at the hips and bulging pockets, "
        "and worn black-and-white canvas sneakers"
    ),
    "wen": (
        "a Chinese man in his mid forties with short black hair and a tired face, "
        "wearing an old faded dark denim jacket, paler at the seams and elbows, with "
        "limp creased sleeves and frayed cuffs, open over a plain light-grey T-shirt "
        "with a stretched collar, plain washed-out blue jeans with creased baggy "
        "knees, and worn grey running shoes"
    ),
    "mei": (
        "a Chinese woman in her late forties with black hair in a loose low bun with "
        "stray strands, wearing a long mid-thigh dark taupe wool-blend cardigan, "
        "pilled and covered in lint, sagging at the pockets and creased across the "
        "back from hours of sitting, crumpled matte black cotton trousers with grey "
        "dust at the hems, and worn flat black shoes"
    ),
    "han": (
        "a Chinese man about sixty with short grey hair, wearing an old charcoal "
        "tweed blazer that has lost its shape, with rumpled sleeves, deep creases at "
        "the elbows and lint on the shoulders, over a dull burgundy shirt with a "
        "crumpled collar, creased dark grey trousers bagging at the knees, and "
        "scuffed dusty black leather shoes"
    ),
    "tang": (
        "a Chinese woman in her early thirties with a chin-length black bob, wearing "
        "a crumpled dusty-pink linen blazer full of sharp fold lines, with faint "
        "stains near the pocket and wilted lapels, over a pale blue shirt with a "
        "creased collar, faded blue jeans with whiskers at the hips, and scuffed "
        "beige flat shoes"
    ),
    "gao": (
        "a Chinese man in his late twenties with thick untidy black hair, wearing a "
        "washed-out dark red cotton sweatshirt, pilled and faded at the seams, with "
        "stretched cuffs, sweat-darkened at the neck and bunched in folds at the "
        "waist, creased black jeans gone grey at the thighs, and dirty white sneakers"
    ),
}
PHOTO = (
    "Full-length documentary photograph of {look}. The person is an ordinary "
    "traveller, {view}, walking in mid-step with relaxed arms and empty hands, "
    "head to shoes fully inside the frame. Plain light-grey background, camera at hip "
    "height, 50 mm lens. {light} Natural skin with visible pores, real fabric with "
    "creases and seams, unretouched."
)
# The video copies the photo's light too, and then the clothes ignore the hall. For
# passenger_light.py, which lights them with the hall's own, it must add nothing.
FLAT = (
    "Flat, even, shadowless light from all around, muted natural colours, slightly "
    "underexposed."
)
VIEWS = {
    "front": "facing the camera with a calm neutral expression",
    "side": "seen in three-quarter side view, looking ahead",
    "back": "seen from directly behind, walking away from the camera, face not visible",
}
# What the video says about them, after their looks.
ACTIONS = {
    "case": (
        "walks at an easy pace with the head up, looking straight ahead in the "
        "direction of travel, pulling a light blue suitcase with the right hand"
    ),
    "walk": (
        "walks at an easy pace with relaxed arms and empty hands, seen from the front"
    ),
    "cross": "walks past at an easy pace with relaxed arms and empty hands",
    "away": (
        "walks away from the camera at an easy pace with relaxed arms and empty "
        "hands, seen from behind, the face not visible"
    ),
    "stop": (
        "slows down, stops in front of a white check-in machine and stands there "
        "calmly with hanging arms and empty hands"
    ),
}


def photo_prompt(who, view="front"):
    return PHOTO.format(look=TRAVELLERS[who], view=VIEWS[view], light=FLAT)


def photograph(model, gguf, out, who, views, seeds, size):
    import torch
    from diffusers import (
        GGUFQuantizationConfig,
        ZImagePipeline,
        ZImageTransformer2DModel,
    )

    transformer = ZImageTransformer2DModel.from_single_file(
        str(gguf),
        config=str(model / "transformer"),
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
    )
    pipe = ZImagePipeline.from_pretrained(
        model, transformer=transformer, torch_dtype=torch.bfloat16
    ).to("mps" if torch.backends.mps.is_available() else "cuda")
    out.mkdir(parents=True, exist_ok=True)
    for name in who:
        for view in views:
            for seed in seeds:
                start = time.time()
                # Eight steps of the distilled model: the ninth sigma is zero.
                image = pipe(
                    prompt=photo_prompt(name, view),
                    width=size[0],
                    height=size[1],
                    num_inference_steps=9,
                    guidance_scale=0.0,
                    generator=torch.Generator("cpu").manual_seed(seed),
                ).images[0]
                path = out / f"{name}-{view}-{seed}.png"
                image.save(path)
                note = {"prompt": photo_prompt(name, view), "seed": seed}
                note["seconds"] = round(time.time() - start)
                path.with_suffix(".json").write_text(
                    json.dumps(note, indent=2), encoding="utf-8"
                )
                print("PHOTO", path.name, note["seconds"], "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--who", nargs="+", choices=TRAVELLERS, default=TRAVELLERS)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=["front"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--size", nargs=2, type=int, default=(720, 1248))
    photograph(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

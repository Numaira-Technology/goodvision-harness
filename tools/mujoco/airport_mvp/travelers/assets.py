"""The immutable Rocketbox subset used here. Model files stay outside Git."""

import json
import random
from pathlib import Path

SOURCE = (
    "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/"
    "0943055db6ec570bcef9f2c8b41c9e5467c808f9/"
)
LICENSE_SHA = "17474e386e0b9e1a700cc3d06b2b0882a2c376d9c6b49c7f8274409b8f8d2352"
# Texture prefix, additional maps, digest of the FBX followed by its color maps.
MODELS = {
    "Male_Adult_01": (
        "m002",
        "body head opacity",
        "b4eca414df775cf08118d0b74ef7745e3efb865a83f7fceed9f1ad115833cff0",
    ),
    "Male_Adult_03": (
        "m004",
        "body head opacity",
        "c094ced14ff28e66cba9f677ef040dd71f2fc40895dfa1045a92c2e487e7a899",
    ),
    "Male_Adult_04": (
        "m006",
        "body head opacity",
        "c8568f2128c5912f3246d26ad50ddd2a065701a5e723cc0a05ea4204c0f7ff77",
    ),
    "Male_Adult_10": (
        "m024",
        "body head opacity",
        "8d921fde5fc0228dcffeb3effa07782ab42291427cf4b0de4c98d833af281504",
    ),
    "Male_Adult_12": (
        "m007",
        "body head",
        "aa1dde72ddc1dd1e64d562ea66ee4099eb7647f2fb919ce3483ce91195b56e8d",
    ),
    "Male_Adult_17": (
        "m022",
        "body head",
        "5b1d191587342852fea738942bc1a125f675e57969186f2564ed7b4f441100e5",
    ),
    "Female_Adult_05": (
        "f005",
        "body head opacity",
        "130361e47a00381e8123ae671208d27af3f6a13207e67a705c98c7f576819f42",
    ),
    "Female_Adult_09": (
        "f009",
        "body head opacity",
        "a72e9139c2e4d0d48ba2f8a6f407c03bdc549228838d6beaa9db005e063eef18",
    ),
    "Female_Adult_12": (
        "f012",
        "body head opacity",
        "217add1b6a50c3cdd40e583f0b89a93b540cbccbc42dabcf6c39698fe0b10502",
    ),
    "Female_Adult_14": (
        "f017",
        "body head opacity",
        "3b6453764b254a0b1d33ced13da5bf647bc21da34f576ccab6a209a6cb10b558",
    ),
    "Business_Female_01": (
        "f014",
        "body head opacity",
        "8636b12b3477fcfd1e71494e98aceb52153811257cfa45521c59d3e00e89ab88",
    ),
    "Business_Female_02": (
        "f015",
        "body glasses_opacity head opacity",
        "0f1c436236b723c8be80ed89328509db735405654823174f004502bb4e1ea99a",
    ),
    "Business_Male_02": (
        "m008",
        "body head opacity",
        "b78e81075024d1bf2821d5788da29b62a80bb9228e2be200f16fba022a64f02d",
    ),
    "Female_Child_01": (
        "cf001",
        "body head",
        "0efe8899404cbc7ad110c18d3f8b4340e37ccc092ecb2f80422306363c847888",
    ),
    "Male_Child_02": (
        "cm012",
        "body head",
        "d63918e0dee2780df7c4b6d8c9e2428e4f937e83caf954c6c5e7c9313e3c0c2b",
    ),
    "Pilot_Male_01": (
        "m150",
        "body head",
        "49c387e47556fef313e1c9a7a35b17190cfb5f8f3dc4127adeb45bf5c67fcd65",
    ),
    "Female_Adult_13": (
        "f019",
        "body head opacity",
        "bd8ab9c09b7216d97da5244403406affcc51cb29020dace3e599a6dc89c935a1",
    ),
    "Female_Adult_01": (
        "f001",
        "body head opacity",
        "f95124846bf8de335af58be75efd1406a3aad20d35a0f66061de616fbeef8ef3",
    ),
    "Female_Adult_04": (
        "f004",
        "body head opacity",
        "28d5e5e7da0bf4fa3e36be371ac8b93594b7e1ee7afe2a10cf4f4885c811cbd4",
    ),
    "Male_Adult_14": (
        "m012",
        "body head",
        "670b904b344cc0c87e4a90fab8139c351c0a0489dba70dea7d7831481d0e443a",
    ),
    "Male_Child_01": (
        "cm001",
        "body head",
        "ded714f9d0948bd084212c96822f67eb14ea9c9ed94fb0e57e0c77c6842a1e25",
    ),
    "Business_Male_04": (
        "m015",
        "body head",
        "ccfd969eab6ff976881fab6141f1ca875e6edc5496e5d4231533b0a05c4f9496",
    ),
    "Male_Adult_18": (
        "m023",
        "body head",
        "4a4b5482df54e6d215db009eb8889379adcb22e0953cadbd74b7db60ccd3366e",
    ),
    "Male_Adult_09": (
        "m017",
        "body head opacity",
        "4d34c9c86dd2538bf142086018c483127df7d2a690632b0f493efe8593aabe36",
    ),
}


def seeded_cast(actors, seed, roster=None):
    """Use the same assignment for one-off recordings and batch generation."""
    if roster is None:
        file = Path(__file__).parent / "roster.json"
        roster = json.loads(file.read_text(encoding="utf-8"))
    if not roster:
        raise ValueError("Expected at least one traveler")
    roster = list(roster)
    random.Random(seed).shuffle(roster)
    roles = {}
    for actor in actors:
        if (actor.get("event") or {}).get("type") in {None, "fall"}:
            roles[actor["name"]] = dict(roster[len(roles) % len(roster)])
    return roles


def files(model):
    prefix, maps, _ = MODELS[model]
    group = (
        "Children"
        if "_Child_" in model
        else "Adults"
        if "_Adult_" in model
        else "Professions"
    )
    root = f"Assets/Avatars/{group}/{model}/"
    yield root + f"Export/{model}.fbx"
    for name in maps.split():
        yield root + f"Textures/{prefix}_{name}_color.tga"


def archive(model):
    return f"{model}-{MODELS[model][2][:12]}.npz"

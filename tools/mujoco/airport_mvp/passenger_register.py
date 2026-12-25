"""Draw a register of invented travellers from what is known and what was counted.

    python passenger_register.py LABELS.jsonl OUT.csv [--hems HEMS.json]
        [--colours COLOURS.json] [--bags BAGS.jsonl] [--people 3000] [--seed 0]

One row is one person. Groups are drawn first, because a child does not fly alone and
couples are of an age. The groups are weighted until sex, age and group size meet the
published shares. Then everybody gets a body from the national fitness survey, and
clothes and bags from the labels of `passenger_census.py`.

Sources
  Sex, ages 24-50 and 31-40, groups of 1, 2 and 6+: domestic travellers of 2018,
    https://m.thepaper.cn/newsDetail_forward_2862018. It does not say whether it counts
    people or bookings. Groups of 3 to 5 share the rest as at Heathrow in 2025,
    https://www.caa.co.uk/media/ayhd3frn/t07_2025.pdf.
  Height, weight, waist, hips from 20 years, height from 3 to 6: national survey, 2020,
    https://www.gov.cn/guoqing/2023-03/12/content_5745851.htm. It has means only.
  Height from 7 to 18 with its spread: WS/T 612-2018. Adults keep the spread of 18.
  Pace by group size: 595 people in Dresden airport, Schultz 2011.

Guesses, to be replaced when something better turns up: `GUESSED_AGES`, who travels
together in `KINDS`, and how waist and hips follow weight.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MALE = 0.526
AGES = {(24, 30): 0.174, (31, 40): 0.226, (41, 50): 0.174}
GUESSED_AGES = {(0, 12): 0.05, (13, 23): 0.15, (51, 59): 0.13, (60, 79): 0.096}
SIZES = {1: 0.56, 2: 0.249, 3: 0.081, 4: 0.066, 5: 0.021, 6: 0.023}
ADULT = {  # Age: height, weight, waist, hips.
    "m": {
        22: (172.6, 70.4, 82.4, 95.8),
        27: (172.1, 72.8, 85.3, 97.2),
        32: (171.4, 74.3, 87.6, 97.8),
        37: (170.4, 74.0, 88.5, 97.7),
        42: (169.4, 73.2, 89.0, 97.3),
        47: (168.7, 72.5, 89.3, 97.1),
        52: (167.9, 71.6, 89.5, 96.9),
        57: (167.5, 71.0, 89.8, 97.0),
        62: (165.9, 69.0, 89.3, 96.4),
        67: (165.4, 68.1, 89.3, 96.3),
        72: (164.6, 66.7, 88.7, 95.9),
        77: (164.2, 65.6, 88.2, 95.8),
    },
    "f": {
        22: (160.6, 55.7, 72.8, 91.4),
        27: (159.8, 56.7, 74.4, 92.2),
        32: (159.1, 58.0, 76.5, 93.2),
        37: (158.6, 59.1, 78.3, 93.8),
        42: (158.0, 59.7, 79.3, 94.3),
        47: (157.5, 60.1, 80.4, 94.5),
        52: (157.2, 60.8, 82.2, 94.9),
        57: (157.0, 60.7, 83.7, 95.1),
        62: (155.1, 60.3, 85.5, 95.3),
        67: (154.4, 59.8, 86.4, 95.4),
        72: (153.4, 58.9, 86.8, 95.3),
        77: (153.3, 57.9, 86.2, 94.8),
    },
}
CHILD = {  # Age: height and its standard deviation.
    "m": dict(
        zip(
            range(3, 19),
            [
                (101.9, 4.2),
                (108.0, 4.5),
                (115.3, 4.9),
                (119.6, 5.4),
                (125.5, 6.0),
                (130.7, 6.2),
                (135.8, 6.5),
                (140.8, 7.0),
                (146.0, 7.8),
                (152.2, 8.9),
                (160.2, 8.6),
                (165.6, 7.7),
                (169.0, 6.9),
                (170.6, 6.4),
                (171.4, 6.3),
                (171.4, 6.3),
            ],
            strict=True,
        )
    ),
    "f": dict(
        zip(
            range(3, 19),
            [
                (100.9, 4.1),
                (107.0, 4.5),
                (114.1, 4.9),
                (118.5, 5.3),
                (124.1, 5.9),
                (129.3, 6.3),
                (134.9, 6.8),
                (141.2, 7.4),
                (147.4, 7.6),
                (152.4, 7.2),
                (156.1, 6.2),
                (157.8, 5.8),
                (158.5, 5.7),
                (158.9, 5.7),
                (159.2, 5.7),
                (160.0, 5.7),
            ],
            strict=True,
        )
    ),
}
TALL_SPREAD = {"m": 6.3, "f": 5.7}
BMI_AT_SIX = {"m": 16.1, "f": 15.6}
BMI_SPREAD = {"child": 0.08, "adult": 0.13, "old": 0.13}  # Of the mean, log-normal.
GIRTH = {"waist": (2.5, 3.0), "hip": (1.8, 2.5)}  # cm per unit of BMI, and the rest.
PACE = {1: 1.36, 2: 1.06, 3: 0.96}  # m/s
TRUST = 8  # People: a cell with fewer leans on the share of everybody.
WORN = {  # What each choice looks at, in the order of drawing.
    "sleeve": ("sex",),
    "bottom": ("sex", "age_band"),
    "bottom_tone": ("sex", "bottom"),
    "top_tone": ("sex", "bottom_tone"),
    "hat": ("age_band",),
    "bags": ("sex", "alone"),
    "hair_style": ("sex", "age_band"),
    "shoe_kind": ("sex",),
    "shoe_tone": ("sex", "shoe_kind"),
}


def band(age):
    return "child" if age < 13 else "old" if age >= 60 else "adult"


def between(table, age):
    ages = sorted(table)
    rows = np.array([table[a] for a in ages], float)
    return [float(np.interp(age, ages, column)) for column in rows.T]


def near(rng, age, spread, low=18, high=79):
    return int(np.clip(round(rng.normal(age, spread)), low, high))


def grown(rng):
    spans = {**AGES, **{k: v for k, v in GUESSED_AGES.items() if k[0] > 12}}
    keys = list(spans)
    low, high = keys[
        rng.choice(len(keys), p=np.array(list(spans.values())) / sum(spans.values()))
    ]
    return int(rng.integers(max(low, 18), high + 1))


def couple(rng):
    his = grown(rng)
    return [("m", his), ("f", near(rng, his - 1.5, 2.5, high=max(18, his + 6)))]


def friends(rng, count, spread=4):
    age, sex = grown(rng), rng.choice(["m", "f"])
    return [
        (sex if rng.random() < 0.7 else rng.choice(["m", "f"]), near(rng, age, spread))
        for _ in range(count)
    ]


def children(rng, parent, count):
    first = int(np.clip(round(rng.normal(parent - 29, 4)), 3, 17))
    return [(rng.choice(["m", "f"]), max(3, first - 3 * i)) for i in range(count)]


def parent_of(rng, age):
    return (rng.choice(["m", "f"]), near(rng, age + 27, 3, low=age + 18))


def family(rng, count):
    """A couple of the age for it, their children, then a grandparent."""
    his = near(rng, 38, 5, 26, 50)
    pair = [("m", his), ("f", near(rng, his - 1.5, 2.5, 24))]
    kids = min(count - 2, 1 + int(rng.random() < 0.35))
    old = [parent_of(rng, his) for _ in range(count - 2 - kids)]
    return pair + children(rng, his - 1, kids) + old


def one_parent(rng, count):
    age = near(rng, 38, 5, 26, 50)
    return [
        (rng.choice(["m", "f"], p=[0.35, 0.65]), age),
        *children(rng, age, count - 1),
    ]


def with_old(rng, count):
    age = near(rng, 40, 7, 25, 58)
    own = [(rng.choice(["m", "f"]), age)]
    return own + [parent_of(rng, age) for _ in range(count - 1)]


KINDS = {
    1: {"alone": (1, lambda rng, n: [(rng.choice(["m", "f"]), grown(rng))])},
    2: {
        "couple": (0.48, lambda rng, n: couple(rng)),
        "friends": (0.2, friends),
        "colleagues": (0.12, lambda rng, n: friends(rng, n, 8)),
        "parent": (0.12, one_parent),
        "with old": (0.08, with_old),
    },
    3: {
        "family": (0.45, family),
        "friends": (0.25, friends),
        "colleagues": (0.15, lambda rng, n: friends(rng, n, 8)),
        "parent": (0.07, one_parent),
        "with old": (0.08, with_old),
    },
    4: {
        "family": (0.55, family),
        "friends": (0.28, friends),
        "colleagues": (0.17, lambda rng, n: friends(rng, n, 8)),
    },
}


def pool(rng, count):
    """Many possible groups, as many of each size as people of that size call for."""
    sizes = np.array(list(SIZES))
    odds = np.array(list(SIZES.values())) / sizes
    out = []
    for size in rng.choice(sizes, count, p=odds / odds.sum()):
        size = int(size if size < 6 else rng.integers(6, 10))
        kinds = KINDS[min(size, 4)]
        shares = np.array([share for share, _ in kinds.values()])
        name = list(kinds)[rng.choice(len(kinds), p=shares / shares.sum())]
        out.append({"kind": name, "people": kinds[name][1](rng, size)})
    return out


def wanted():
    """Published shares as (test on a member and its group, share)."""
    out = [(lambda sex, age, size: sex == "m", MALE)]
    for (low, high), share in {**AGES, **GUESSED_AGES}.items():
        out.append((lambda s, age, n, a=low, b=high: a <= age <= b, share))
    for size, share in SIZES.items():
        out.append((lambda s, a, n, size=size: min(n, 6) == size, share))
    return out


def weigh(groups, rounds=300):
    """Weights of whole groups that bring all people to the published shares."""
    sizes = np.array([len(g["people"]) for g in groups], float)
    weight = np.ones(len(groups))
    has = [
        np.array(
            [sum(test(s, a, len(g["people"])) for s, a in g["people"]) for g in groups]
        )
        for test, _ in wanted()
    ]
    for _ in range(rounds):
        for count, (_, share) in zip(has, wanted(), strict=True):
            now = (weight @ count) / (weight @ sizes)
            ratio = np.clip(share * (1 - now) / (now * (1 - share)), 0.2, 5)
            weight *= ratio ** (count / sizes)
        weight /= weight.mean()
    return weight


def pick(rng, groups, weight, people):
    """Groups at even steps along their weights, until exactly `people` are in."""

    def like(i):
        them = groups[i]["people"]
        return len(them), sum(s == "m" for s, _ in them), sum(a for _, a in them)

    order = np.array(sorted(range(len(groups)), key=like))  # Neighbours are alike.
    sizes = np.array([len(groups[i]["people"]) for i in order])
    count = round(people * weight[order].sum() / (weight[order] @ sizes))
    edges = np.cumsum(weight[order])
    marks = (rng.random() + np.arange(count)) * edges[-1] / count
    chosen = [groups[order[i]] for i in np.searchsorted(edges, marks)]
    total = sum(len(g["people"]) for g in chosen)
    alone = [g for g in chosen if len(g["people"]) == 1]
    rng.shuffle(alone)
    while total > people:
        chosen.remove(alone.pop())
        total -= 1
    return chosen + alone[: people - total]


def body(rng, sex, age):
    if age >= 19:
        tall, heavy, waist, hip = between(ADULT[sex], age)
        spread = TALL_SPREAD[sex]
    else:
        tall, spread = between(CHILD[sex], max(3, age))
        grown_up = ADULT[sex][22]
        full = grown_up[1] / (grown_up[0] / 100) ** 2
        bmi = np.interp(age, (6, 22), (BMI_AT_SIX[sex], full))
        heavy = bmi * (tall / 100) ** 2
        waist, hip = (tall * g / grown_up[0] for g in grown_up[2:])
    mean = heavy / (tall / 100) ** 2
    height = tall + spread * float(np.clip(rng.normal(), -2.6, 2.6))
    far = BMI_SPREAD[band(age)] * np.clip(rng.normal(), -2.2, 2.4)
    bmi = mean * float(np.exp(far))
    row = {"height_cm": height, "weight_kg": bmi * (height / 100) ** 2}
    for key, base in (("waist", waist), ("hip", hip)):
        per, rest = GIRTH[key]
        row[f"{key}_cm"] = base + per * (bmi - mean) + rng.normal(0, rest)
    return {k: round(float(v), 1) for k, v in row.items()}


def tidy(row):
    """A label as the register needs it: every unseen thing is None."""
    out = {k: (None if row.get(k) == "unknown" else row.get(k)) for k in row}
    # Most ages are unseen. Leaving those people out gave 20 % shorts instead of 15 %.
    out["age_band"] = "old" if out.get("age") == "old" else "adult"
    party = out.get("party")
    out["alone"] = None if party is None else party == 1
    out["hair_style"], out["shoe_kind"] = out.get("hair"), out.get("shoes")
    if out.get("bags") is not None:
        out["bags"] = tuple(sorted(set(out["bags"])))
    return out


def learn(labels):
    """Counts of every choice, given what it looks at and overall."""
    seen = {k: (defaultdict(Counter), Counter()) for k in WORN}
    for row in map(tidy, labels):
        for key, looks_at in WORN.items():
            if row.get(key) is None:
                continue
            seen[key][1][row[key]] += 1
            given = tuple(row.get(k) for k in looks_at)
            if None not in given:
                seen[key][0][given][row[key]] += 1
    return seen


def draw(rng, seen, key, given):
    cells, overall = seen[key]
    if not overall:
        return None
    options = sorted(overall, key=str)
    base = np.array([overall[o] for o in options], float)
    here = np.array([cells[given][o] for o in options], float)
    odds = here + TRUST * base / base.sum()
    return options[rng.choice(len(options), p=odds / odds.sum())]


def dress(rng, seen, person):
    for key, looks_at in WORN.items():
        person[key] = draw(rng, seen, key, tuple(person[k] for k in looks_at))
    if person["sex"] == "m" and person["bottom"] in ("skirt", "dress"):
        person["bottom"] = "trousers"
    if person["age"] < 13:
        bags = (b for b in person["bags"] if b in ("backpack", "crossbody"))
        person["bags"] = tuple(bags)
    return person


# What MakeHuman has for a style that was counted. It has no bun, no bald head for
# women and no sandals: those get the nearest there is.
HAIR = {
    "f": {
        "long": ("long01", "braid01"),
        "ponytail": ("ponytail01",),
        "bun": ("ponytail01",),
        "bob": ("bob01", "bob02"),
        "short": ("short02",),
    },
    "m": {"short": ("short01", "short02", "short03", "short04"), "bald": ("",)},
}
SHOES = {
    ("sneakers", "light"): "shoes05",
    ("sneakers", "dark"): "shoes02",
    ("sneakers", "colour"): "shoes06",
    ("sandals", "light"): "shoes05",
    ("sandals", "dark"): "shoes04",
    ("sandals", "colour"): "shoes01",
    ("leather", "light"): "shoes05",
    ("leather", "dark"): "shoes04",
    ("leather", "colour"): "shoes01",
}


# Luminance that agrees with what the labeller called a garment. Anything else came off
# a bag, an arm or a neighbour.
TONES = {"dark": (0, 0.1), "colour": (0.012, 0.6), "light": (0.12, 1)}
BLACK = 0.018  # Cameras crush black cloth to nothing; it reflects about this much.


def paints(labels, colours):
    """Measured linear RGB of shirts and lower garments, by (part, sex, tone)."""
    out = defaultdict(list)
    for r in labels:
        for part, key in (("top", "top_tone"), ("low", "bottom_tone")):
            rgb = (colours.get(r["id"]) or {}).get(part)
            if rgb is None or r[key] not in TONES:
                continue
            low, high = TONES[r[key]]
            if low <= float(np.dot(rgb, (0.2126, 0.7152, 0.0722))) <= high:
                out[part, r.get("sex"), r[key]].append(np.maximum(rgb, BLACK))
    return out


def paint(rng, found, part, sex, tone):
    """The colour of somebody of that sex and tone, a little washed or faded."""
    some = found[part, sex, tone] or found[part, "mf".replace(sex, ""), tone]
    rgb = some[rng.integers(len(some))] * np.exp(rng.normal(0, 0.08))
    return " ".join(f"{x:.3f}" for x in np.clip(rgb, BLACK, 0.8))


def looks(rng, person):
    """Names of MakeHuman's skin, hair and shoes."""
    sex, age = person["sex"], person["age"]

    style = person["hair_style"]
    if style == "bald" and age < 35:
        style = "short"
    hair = HAIR[sex].get(style) or HAIR[sex]["short"]
    made = person["shoe_kind"], person["shoe_tone"]
    skin = "young" if age < 36 else "middleage" if age < 62 else "old"
    return {
        "skin": f"{skin}_asian_{'male' if sex == 'm' else 'female'}",
        "hair": str(rng.choice(hair)),
        "shoes": SHOES.get(made, SHOES["leather", "dark"]),
        "brows": f"eyebrow{rng.integers(1, 13):03d}",
    }


def hair_tone(labels, row, seed):
    """black, brown or grey, as often as counted; all the grey goes to the old."""
    rng = np.random.default_rng([seed, 13, row["id"]])  # As in `bag_looks`.
    told = [r.get("hair_tone") for r in labels]
    told = [tone for tone in told if tone in ("black", "brown", "grey")]
    old = GUESSED_AGES[60, 79] / (1 - GUESSED_AGES[0, 12])
    if (
        row["age"] >= 60
        and told
        and rng.random() < told.count("grey") / len(told) / old
    ):
        return "grey"
    seen = [r.get("hair_tone") for r in labels if r.get("sex") == row["sex"]]
    seen = [tone for tone in seen if tone in ("black", "brown")]
    return str(rng.choice(seen)) if seen and row["age"] > 17 else "black"


def bag_looks(seen, row, seed):
    """Colour, size and place of every bag of `row`, as `black:medium:back+...`.

    Drawn apart from everything else, so that knowing more about bags does not give
    the register other people.
    """
    rng = np.random.default_rng([seed, 11, row["id"]])
    out = []
    for kind in row["bags"]:
        told = [b for b in seen if b["kind"] == kind and b["seen"]]
        looks = []
        for key in ("colour", "size", "where"):
            known = [b[key] for b in told if b[key] != "unknown"]
            looks.append(str(rng.choice(known)) if known else "")
        out.append(":".join(looks))
    return "+".join(out)


def register(labels, hems=None, people=3000, seed=0, colours=None, bags=()):
    rng = np.random.default_rng(seed)
    groups = pool(rng, max(4000, 6 * people))
    chosen = pick(rng, groups, weigh(groups), people)
    seen, rows = learn(labels), []
    sex_of = {r["id"]: r.get("sex") for r in labels}
    cuts = defaultdict(list)
    for who, hem in (hems or {}).items():
        if hem is not None and sex_of.get(who) in ("m", "f"):
            cuts[sex_of[who]].append(hem)
    found = paints(labels, colours or {})
    for number, group in enumerate(chosen):
        size = len(group["people"])
        slowest = min(1.0 if a < 60 else 0.85 for _, a in group["people"])
        pace = float(np.clip(rng.normal(PACE[min(size, 3)] * slowest, 0.2), 0.5, 1.9))
        carts = 0
        for sex, age in group["people"]:
            person = {"id": len(rows), "group": number, "kind": group["kind"]}
            person |= {"party": size, "sex": str(sex), "age": int(age)}
            person |= body(rng, sex, age) | {"pace": round(pace, 2)}
            person |= {"age_band": band(age), "alone": size == 1}
            dress(rng, seen, person)
            if "trolley" in person["bags"]:
                carts += 1
                if carts > 1:  # One cart takes what a family carries.
                    person["bags"] = tuple(b for b in person["bags"] if b != "trolley")
            if person["bottom"] == "trousers" and cuts[person["sex"]]:
                hem = rng.choice(cuts[person["sex"]]) + rng.normal(0, 0.015)
                person["hem"] = round(float(np.clip(hem, 0.26, 0.66)), 2)
            if person["bottom"] == "dress":
                person["bottom_tone"] = person["top_tone"]
            person |= looks(rng, person)
            if colours:
                sex, tones = person["sex"], (person["top_tone"], person["bottom_tone"])
                for part, tone in zip(("top", "low"), tones, strict=True):
                    person[f"{part}_rgb"] = paint(rng, found, part, sex, tone)
                if person["bottom"] == "dress":
                    person["low_rgb"] = person["top_rgb"]
            person["bag_looks"] = bag_looks(bags, person, seed)
            person["hair_tone"] = hair_tone(labels, person, seed)
            rows.append(person)
    return rows


def shares(rows):
    """The register against the published shares, as (name, wanted, got)."""
    names = ["male", *(f"{a}-{b}" for a, b in {**AGES, **GUESSED_AGES})]
    names += [f"party of {n}" for n in SIZES]
    return [
        (
            name,
            share,
            sum(test(r["sex"], r["age"], r["party"]) for r in rows) / len(rows),
        )
        for name, (test, share) in zip(names, wanted(), strict=True)
    ]


def as_labels(rows):
    """The register's grown-ups as if they had been labelled in a video."""
    return [
        r
        | {"clip": "register-0", "hat": bool(r["hat"]), "bags": list(r["bags"])}
        | {"hair": r["hair_style"], "shoes": r["shoe_kind"]}
        for r in rows
        if band(r["age"]) != "child"
    ]


def against(labels, rows):
    """Counted and register's share for everything a video shows: (name, counted,
    half its interval, register's). Age and company come from published shares."""
    from passenger_census import QUESTIONS, share

    out = []
    for name, yes in QUESTIONS.items():
        if name not in ("明显是老人", "一个人走"):
            told, got = share(labels, yes), share(as_labels(rows), yes)
            if told and got:
                out.append((name, told["share"], told["half"], got["share"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hems", type=Path)
    parser.add_argument("--colours", type=Path)
    parser.add_argument("--bags", type=Path)
    parser.add_argument("--people", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from passenger_census import travellers

    labels = [json.loads(x) for x in args.labels.read_text().splitlines()]
    hems = json.loads(args.hems.read_text()) if args.hems else None
    colours = json.loads(args.colours.read_text()) if args.colours else None
    labels = travellers(labels)
    told = args.bags.read_text().splitlines() if args.bags else []
    bags = [json.loads(x) for x in told]
    rows = register(labels, hems, args.people, args.seed, colours, bags)
    keys = [k for k in rows[0] if k not in ("age_band", "alone", "hem")] + ["hem"]
    with args.out.open("w", newline="") as file:
        table = csv.DictWriter(file, keys, extrasaction="ignore")
        table.writeheader()
        for r in rows:
            table.writerow(r | {"bags": "+".join(r["bags"])})
    for name, share, got in shares(rows):
        print(f"{name:12} wanted {share:6.1%} got {got:6.1%}")
    for name, share, half, got in against(labels, rows):
        off = "  <-- off" if abs(got - share) > max(half or 0, 0.02) else ""
        print(f"{name}: counted {share:.0%} ±{half or 0:.0%}, got {got:.0%}{off}")


if __name__ == "__main__":
    main()

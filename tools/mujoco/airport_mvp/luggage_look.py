"""Cycles materials of used luggage.

New plastic without grain, dust or scratches is what makes a rendered case look
like a toy, so every material here carries all three. Meshes say where with two
point attributes: `wear` on corners and edges, `dust` near the floor.
"""

import math

import bpy
import numpy as np

SCUFF_M = 0.55  # The scuff picture covers a square of this size.
DUST = (0.25, 0.225, 0.19)


def scuffs(seed=7, size=2048):
    """A square, repeating picture of scratches and rubbed patches, 0 to 1."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    px = size / SCUFF_M

    def stroke(start, angle, length, width, strength):
        n = max(8, int(length * px * 1.6))
        t = np.linspace(0, 1, n)
        bend = angle + rng.normal(0, 0.12) * (t - 0.5)
        x = start[0] + np.cumsum(np.cos(bend)) * length * px / n
        y = start[1] + np.cumsum(np.sin(bend)) * length * px / n
        press = np.clip(np.sin(math.pi * t) ** 0.4 + rng.normal(0, 0.18, n), 0, 1)
        half = width * px / 2
        for off in np.linspace(-half, half, max(1, round(2 * half) + 1)):
            u, v = x - np.sin(angle) * off, y + np.cos(angle) * off
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            fu, fv = u - i, v - j
            for di, dj, w in (
                (0, 0, (1 - fu) * (1 - fv)),
                (1, 0, fu * (1 - fv)),
                (0, 1, (1 - fu) * fv),
                (1, 1, fu * fv),
            ):
                at = (j + dj) % size, (i + di) % size
                np.maximum.at(out, at, (press * w * strength).astype(np.float32))

    for _ in range(170):
        stroke(
            rng.uniform(0, size, 2),
            rng.uniform(0, math.tau),
            float(np.clip(rng.lognormal(-3.6, 0.7), 0.006, 0.16)),
            rng.uniform(0.0003, 0.0009),
            rng.uniform(0.15, 0.8) ** 1.5,
        )
    # Rubbed patches: many short strokes the same way, from a belt or a kerb.
    for _ in range(26):
        centre, angle = rng.uniform(0, size, 2), rng.uniform(0, math.tau)
        for _ in range(rng.integers(12, 40)):
            stroke(
                centre + rng.normal(0, 0.011 * px, 2),
                angle + rng.normal(0, 0.08),
                rng.uniform(0.005, 0.03),
                rng.uniform(0.0003, 0.0012),
                rng.uniform(0.2, 0.75),
            )
    return out


def scuff_image():
    image = bpy.data.images.get("Luggage scuffs")
    if image is None:
        data = scuffs()
        size = len(data)
        image = bpy.data.images.new(
            "Luggage scuffs", size, size, alpha=False, is_data=True
        )
        rgba = np.ones((size, size, 4), np.float32)
        rgba[..., :3] = data[..., None]
        image.pixels.foreach_set(rgba.ravel())
        image.pack()
    return image


class Look:
    """A Principled material that is easy to wire up."""

    def __init__(self, name, seed=0):
        self.mat = bpy.data.materials.new(name)
        if self.mat.node_tree is None:
            self.mat.use_nodes = True
        self.nodes, self.links = self.mat.node_tree.nodes, self.mat.node_tree.links
        self.shader = next(n for n in self.nodes if n.type == "BSDF_PRINCIPLED")
        self.place = self.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        if seed:
            shift = np.random.default_rng(seed).uniform(-3, 3, 3)
            self.place = self.vector("ADD", self.place, tuple(shift))

    def add(self, kind, inputs=None, **settings):
        node = self.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.put(node.inputs[key], value)
        return node

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        else:
            socket.default_value = value

    def set(self, **inputs):
        for key, value in inputs.items():
            self.put(self.shader.inputs[key.replace("_", " ")], value)
        return self

    def math(self, kind, a, b=0.0, *, clamp=False):
        node = self.nodes.new("ShaderNodeMath")
        node.operation, node.use_clamp = kind, clamp
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return node.outputs[0]

    def vector(self, kind, a, b=(0, 0, 0)):
        node = self.nodes.new("ShaderNodeVectorMath")
        node.operation = kind
        self.put(node.inputs[0], a)
        if kind != "SINE":
            self.put(node.inputs[1], b)
        return node.outputs["Value" if kind == "DOT_PRODUCT" else "Vector"]

    def noise(self, size, *, detail=2.0, rough=0.5, stretch=None):
        """Noise with features of about `size` metres, around 0.5."""
        place = self.place
        if stretch:
            place = self.vector("MULTIPLY", place, stretch)
        node = self.add(
            "ShaderNodeTexNoise",
            {"Vector": place, "Scale": 1 / size, "Detail": detail, "Roughness": rough},
        )
        return node.outputs["Fac"]

    def span(self, value, low, high, a=0.0, b=1.0):
        """Map low..high to a..b, clamped."""
        node = self.add(
            "ShaderNodeMapRange",
            {
                "Value": value,
                "From Min": low,
                "From Max": high,
                "To Min": a,
                "To Max": b,
            },
        )
        return node.outputs[0]

    def mix(self, factor, a, b):
        def rgba(c):
            return c if isinstance(c, bpy.types.NodeSocket) else (*c[:3], 1.0)

        node = self.nodes.new("ShaderNodeMix")
        node.data_type = "RGBA"
        # Sockets of all data types share names, so pick them by type.
        inputs = {
            (s.name, s.type): s for s in node.inputs if s.type in ("RGBA", "VALUE")
        }
        self.put(inputs["Factor", "VALUE"], factor)
        self.put(inputs["A", "RGBA"], rgba(a))
        self.put(inputs["B", "RGBA"], rgba(b))
        return next(s for s in node.outputs if s.type == "RGBA")

    def tint(self, name, rgb):
        """A colour that `repaint` can find again."""
        node = self.nodes.new("ShaderNodeRGB")
        node.name, node.outputs[0].default_value = name, (*rgb, 1.0)
        return node.outputs[0]

    def attribute(self, name):
        node = self.add("ShaderNodeAttribute", attribute_name=name)
        return node.outputs["Fac"]

    def scuff(self):
        place = self.vector("MULTIPLY", self.place, (1 / SCUFF_M,) * 3)
        node = self.add("ShaderNodeTexImage", {"Vector": place})
        node.image = scuff_image()
        node.projection, node.projection_blend = "BOX", 0.15
        return node.outputs["Color"]

    def bump(self, height, metres, *, over=None):
        inputs = {"Height": height, "Distance": metres, "Strength": 1.0}
        if over is not None:
            inputs["Normal"] = over
        return self.add("ShaderNodeBump", inputs).outputs["Normal"]

    def used(self, colour, pale, rough, *, scuffed=0.5, dusty=0.5):
        """Colour and roughness of a worn, dusty version of a plain surface."""
        wear, dust = self.attribute("wear"), self.attribute("dust")
        marks = self.math(
            "MULTIPLY",
            self.scuff(),
            self.math("ADD", 0.12, self.math("MULTIPLY", wear, 1.3)),
        )
        marks = self.math("MULTIPLY", marks, scuffed, clamp=True)
        # Rubbed edges are pale in blots, not as an even outline.
        blot = self.span(self.noise(0.018, detail=5, rough=0.65), 0.52, 0.72)
        rub = self.math(
            "MULTIPLY", blot, self.math("MULTIPLY", wear, 0.45 * scuffed), clamp=True
        )
        marks = self.math("MAXIMUM", marks, rub)
        colour = self.mix(marks, colour, pale)
        cloud = self.span(self.noise(0.05, detail=6, rough=0.7), 0.3, 0.75)
        film = self.math(
            "MULTIPLY", self.math("ADD", self.math("MULTIPLY", dust, 0.8), 0.05), cloud
        )
        film = self.math("MULTIPLY", film, dusty, clamp=True)
        colour = self.mix(film, colour, DUST)
        smudge = self.span(self.noise(0.09, detail=4, rough=0.6), 0.35, 0.7, -1, 1)
        rough = self.math("ADD", rough, self.math("MULTIPLY", smudge, 0.05))
        rough = self.math("ADD", rough, self.math("MULTIPLY", marks, 0.25))
        rough = self.math("ADD", rough, self.math("MULTIPLY", film, 0.5), clamp=True)
        return colour, rough, marks

    def done(self, rgb):
        self.mat.diffuse_color = (*rgb, 1.0)
        return self.mat


def pale_of(colour, amount=0.55):
    """Scratched plastic: whitened by the stress, but grey with dirt if light."""
    to = 0.62 if max(colour) < 0.3 else 0.16
    return tuple(c * (1 - amount) + to * amount for c in colour)


def shell_tints(colour):
    return dict(colour=colour, pale=pale_of(colour))


def cloth_tints(colour, fade=0.3):
    return dict(
        colour=colour,
        light=tuple(c * 2.0 + 0.010 for c in colour),
        pale=tuple(c * (1 - fade) + 0.14 * fade for c in colour),
    )


def repaint(material, colour):
    """Give a loaded shell or cloth another colour, scratches and yarns with it."""
    nodes = material.node_tree.nodes
    tints = (cloth_tints if nodes.get("light") else shell_tints)(colour)
    for name, rgb in tints.items():
        nodes[name].outputs[0].default_value = (*rgb, 1.0)


def polycarbonate(name, colour, *, rough=0.42, grain=0.0013, relief=0.00006, seed=1):
    """A vacuum-formed shell: embossed grain and a slight orange peel."""
    look = Look(name, seed)
    tints = {k: look.tint(k, v) for k, v in shell_tints(colour).items()}
    base, roughness, marks = look.used(tints["colour"], tints["pale"], rough)
    cells = look.add(
        "ShaderNodeTexVoronoi", {"Vector": look.place, "Scale": 1 / grain}
    ).outputs["Distance"]
    peel = look.bump(look.noise(0.007, detail=1), 0.00022)
    normal = look.bump(cells, relief, over=peel)
    normal = look.bump(marks, 0.0002, over=normal)
    look.set(
        Base_Color=base, Roughness=roughness, Normal=normal, Specular_IOR_Level=0.5
    )
    return look.done(colour)


def plastic(name, colour, *, rough=0.5, scuffed=0.6, dusty=0.8, seed=2):
    """Injection-moulded parts: wheel forks, handles, corner cups."""
    look = Look(name, seed)
    base, roughness, _ = look.used(
        colour, pale_of(colour, 0.35), rough, scuffed=scuffed, dusty=dusty
    )
    normal = look.bump(look.noise(0.0009, detail=1), 0.00005)
    look.set(Base_Color=base, Roughness=roughness, Normal=normal)
    return look.done(colour)


def tread(name, colour=(0.035, 0.035, 0.036)):
    """Polyurethane tyres pick up a grey film where they touch the floor."""
    look = Look(name, 3)
    grime = look.span(look.noise(0.012, detail=6, rough=0.75), 0.35, 0.7, 0.25, 0.75)
    grime = look.math("MULTIPLY", grime, look.attribute("dust"))
    look.set(Base_Color=look.mix(grime, colour, (0.2, 0.185, 0.165)), Roughness=0.8)
    return look.done(colour)


def metal(name, colour, *, rough=0.3, brushed=(1, 1, 0.02), scuffed=0.35, seed=4):
    """Anodised aluminium, brushed along the axis with the smallest stretch."""
    look = Look(name, seed)
    pale = tuple(min(1, c * 1.25) for c in colour)
    base, roughness, _ = look.used(colour, pale, rough, scuffed=scuffed, dusty=0.35)
    normal = look.bump(look.noise(0.0008, detail=3, stretch=brushed), 0.00003)
    look.set(Base_Color=base, Roughness=roughness, Metallic=1.0, Normal=normal)
    return look.done(colour)


def fabric(name, colour, *, thread=0.0005, rough=0.8, relief=0.0001, seed=5):
    """Woven nylon: a slight shine, paler where edges rub, some lint and dust."""
    look = Look(name, seed)
    wear, dust = look.attribute("wear"), look.attribute("dust")
    waves = look.vector(
        "SINE", look.vector("MULTIPLY", look.place, (math.tau / thread / 2,) * 3)
    )
    weave = look.vector("DOT_PRODUCT", waves, (1, 1, 1))
    # Yarns run both ways and differ in shade, which still shows as flecks where
    # the weave itself is too fine for the camera.
    warp = look.noise(0.0016, detail=1, stretch=(1, 1, 0.12))
    weft = look.noise(0.0016, detail=1, stretch=(0.12, 0.12, 1))
    yarn = look.math("MULTIPLY", look.math("ADD", warp, weft), 0.5)
    patch = look.noise(0.07, detail=3)
    old = look.math(
        "MULTIPLY", wear, look.span(look.noise(0.03, detail=5), 0.35, 0.7, 0.1, 0.8)
    )
    tints = {k: look.tint(k, v) for k, v in cloth_tints(colour).items()}
    tone = look.mix(0.15, yarn, patch)
    base = look.mix(look.span(tone, 0.42, 0.62), tints["colour"], tints["light"])
    base = look.mix(look.math("MULTIPLY", old, 0.7, clamp=True), base, tints["pale"])
    lint = look.span(look.noise(0.0022, detail=1), 0.79, 0.82, 0, 0.3)
    cloud = look.span(look.noise(0.06, detail=6, rough=0.7), 0.45, 0.8)
    film = look.math("ADD", 0.015, look.math("MULTIPLY", dust, 0.45))
    film = look.math("MULTIPLY", film, cloud)
    base = look.mix(look.math("MAXIMUM", film, lint, clamp=True), base, DUST)
    slack = look.bump(look.noise(0.05, detail=2, rough=0.4), 0.0025)
    normal = look.bump(weave, relief / 3, over=slack)
    look.set(Base_Color=base, Roughness=rough, Normal=normal, Specular_IOR_Level=0.45)
    return look.done(colour)


def paper(name, colour=(0.78, 0.78, 0.76)):
    look = Look(name, 6)
    look.set(Base_Color=(*colour, 1), Roughness=0.45)
    return look.done(colour)


def barcode(name):
    """A baggage strip: bars and grey blocks, on purpose without any words."""
    look = Look(name, 0)
    uv = look.add("ShaderNodeTexCoord").outputs["UV"]
    parts = look.add("ShaderNodeSeparateXYZ", {"Vector": uv})
    along, across = parts.outputs["X"], parts.outputs["Y"]
    steps = look.math("FLOOR", look.math("MULTIPLY", along, 260))
    chance = look.add("ShaderNodeTexWhiteNoise", {"W": steps}, noise_dimensions="1D")
    bar = look.math("GREATER_THAN", chance.outputs["Value"], 0.5)
    block = look.math("FLOOR", look.math("MULTIPLY", along, 7))
    here = look.math("COMPARE", look.math("MODULO", block, 3), 1.0)
    look.nodes[-1].inputs[2].default_value = 0.1
    inside = look.math(
        "MULTIPLY",
        look.math("GREATER_THAN", across, 0.18),
        look.math("LESS_THAN", across, 0.82),
    )
    ink = look.math("MULTIPLY", look.math("MULTIPLY", bar, here), inside)
    look.set(Base_Color=look.mix(ink, (0.8, 0.8, 0.79), (0.03, 0.03, 0.03)))
    look.set(Roughness=0.4)
    return look.done((0.8, 0.8, 0.8))

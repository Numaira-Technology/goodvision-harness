"""Published sizes of the luggage the passengers bring, in metres.

A case stands on z = 0 with the rails and their wheels at +X, so it is towed
towards +X with the front pockets facing up, as people do.
"""

from typing import NamedTuple

GRIP = (0.034, 0.022)  # Section of the handle bar, ahead and up.
INCH = 0.0254


class Spec(NamedTuple):
    """One piece of luggage, in metres. Sizes are depth, width, height."""

    kind: str
    size: tuple  # Outside, with wheels and carry handles, trolley handle in.
    body: tuple  # The shell or bag alone.
    outline: float  # Corner radius seen from the front.
    edge: float  # Radius from the front to the sides.
    colour: tuple
    wheel: float = 0.0  # Diameter. 0 is a bag without wheels.
    spinner: bool = True  # Four swivelling twin wheels, or two fixed ones.
    rails: float = 0.0  # Distance between the two rails.
    rail: tuple = ()  # Section of the outer rail, ahead and across.
    reach: float = 0.0  # Floor to the top of the pulled-out handle.
    source: str = ""

    @property
    def bottom(self):
        """Height of the body above the floor."""
        return self.size[2] - self.body[2] - TOP_HANDLE if self.wheel else 0.0

    @property
    def castor(self):
        """Depth and width of the wheels' axes from the middle."""
        if self.spinner:
            return self.body[0] / 2 - 0.042, self.body[1] / 2 - 0.046
        return self.size[0] / 2 - self.wheel / 2, self.body[1] / 2 - 0.030

    @property
    def pivot(self):
        """What a pose places: the middle on the floor, or the axle of two wheels."""
        if self.spinner or not self.wheel:
            return 0.0, 0.0, 0.0
        return self.castor[0], 0.0, self.wheel / 2

    @property
    def bar(self):
        """Middle of the handle bar, depth and height, handle pulled out."""
        return self.body[0] / 2 - RAIL_IN, self.reach - GRIP[1] / 2


# Travelpro's handle locks at 36, 38, 40 and 42.5 inches above the floor.
STOPS = tuple(inches * INCH for inches in (36, 38, 40, 42.5))
CASTOR_SIDES = ((1, 1), (1, -1), (-1, 1), (-1, -1))
CASTOR_TRAIL = 0.013  # From a castor's swivel axis back to its axle.
TOP_HANDLE = 0.009  # What a relaxed carry handle adds to the height.
RAIL_IN = 0.030  # From the back of the body to the rails.
POCKET = 0.045  # Depth of the front pockets of a soft case.

XIAOMI = "https://www.mi.com/uk/support/faq/details/KA-226590"
TUMI = (
    "https://uk.tumi.com/19-degree-aluminium-19-degree-aluminium-extended-trip-"
    "packing-texture-silver/124852-6908.html"
)
TRAVELPRO = "https://www.travelpro.com/platinum-elite-22-expandable-carry-on-rollaboard"
CABINZERO = "https://www.cabinzero.com/products/classic-pro-backpack-32l"
SPECS = {
    "hard20": Spec(
        "zipped",
        (0.230, 0.370, 0.560),
        (0.230, 0.350, 0.515),
        0.050,
        0.030,
        (0.060, 0.063, 0.068),
        wheel=0.050,
        rails=0.160,
        rail=(0.011, 0.020),
        reach=40 * INCH,
        source=XIAOMI,
    ),
    "hard24": Spec(
        "zipped",
        (0.275, 0.433, 0.665),
        (0.275, 0.415, 0.615),
        0.062,
        0.036,
        (0.135, 0.012, 0.020),
        wheel=0.058,
        rails=0.190,
        rail=(0.014, 0.023),
        reach=40 * INCH,
        source=XIAOMI,
    ),
    "trunk28": Spec(
        "framed",
        (0.280, 0.520, 0.775),
        (0.280, 0.500, 0.712),
        0.052,
        0.032,
        (0.46, 0.47, 0.48),
        wheel=0.060,
        rails=0.225,
        rail=(0.014, 0.023),
        reach=42.5 * INCH,
        source=TUMI,
    ),
    "soft20": Spec(
        "soft",
        (0.229, 0.368, 0.584),
        (0.229, 0.356, 0.533),
        0.034,
        0.015,
        (0.016, 0.017, 0.020),
        wheel=0.070,
        spinner=False,
        rails=0.170,
        rail=(0.012, 0.024),
        reach=40 * INCH,
        source=TRAVELPRO,
    ),
    "backpack": Spec(
        "pack",
        (0.200, 0.310, 0.460),
        (0.200, 0.310, 0.460),
        0.080,
        0.040,
        (0.022, 0.033, 0.058),
        source=CABINZERO,
    ),
}

# The first colour of each is the one it is built in.
COLOURS = {
    "hard20": {
        "grey": SPECS["hard20"].colour,
        "black": (0.013, 0.013, 0.014),
        "ivory": (0.60, 0.55, 0.45),
    },
    "hard24": {"burgundy": SPECS["hard24"].colour, "navy": (0.016, 0.027, 0.062)},
    "trunk28": {"silver": SPECS["trunk28"].colour},
    "soft20": {"black": SPECS["soft20"].colour, "grey": (0.060, 0.062, 0.067)},
    "backpack": {"navy": SPECS["backpack"].colour},
}


def parse(text):
    """`hard24-navy+backpack` as [("hard24", "navy"), ("backpack", "navy")]."""
    out = []
    for part in text.split("+"):
        name, _, colour = part.partition("-")
        if name not in SPECS:
            raise ValueError(f"No luggage called {name!r}; there is {[*SPECS]}")
        if colour and colour not in COLOURS[name]:
            raise ValueError(f"{name} comes in {[*COLOURS[name]]}, not {colour!r}")
        out.append((name, colour or next(iter(COLOURS[name]))))
    if not SPECS[out[0][0]].wheel:
        raise ValueError(f"{out[0][0]} has no wheels to roll on")
    if len(out) > 2 or any(name != "backpack" for name, _ in out[1:]):
        raise ValueError("Only one backpack fits on the rails")
    return out

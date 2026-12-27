"""movie.py FRAMES OUT.mp4 SHEET.jpg: 16 fps H.264, and every fourth frame."""

import sys
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

frames, movie, sheet = sys.argv[1:]
images = [cv2.imread(str(p)) for p in sorted(Path(frames).glob("*.png"))]
with av.open(movie, "w") as out:
    stream = out.add_stream("libx264", rate=Fraction(16), options={"crf": "16"})
    stream.height, stream.width = images[0].shape[:2]
    stream.pix_fmt = "yuv420p"
    for image in images:
        out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
    out.mux(stream.encode())
small = [cv2.resize(i, (480, 270)) for i in images[::4]]
small += [np.zeros_like(small[0])] * (-len(small) % 4)
cv2.imwrite(
    sheet, np.vstack([np.hstack(small[i : i + 4]) for i in range(0, len(small), 4)])
)
print(len(images), "frames")

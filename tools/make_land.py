# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["geopandas==0.14.4", "numpy<2", "pillow"]
# ///
"""Rebuild src/skymap/static/land.png, the land mask on the 3D globe.

Run with ``uv run --script tools/make_land.py``. The source is the 1:110m
Natural Earth country outlines (public domain) that geopandas 0.14 ships with.
The image is equirectangular: 180 W to 180 E, 90 N to 90 S, white where land.
"""

import warnings
from pathlib import Path

import geopandas
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src/skymap/static/land.png"
WIDTH, HEIGHT, OVERSAMPLE = 2048, 1024, 4

warnings.simplefilter("ignore", FutureWarning)
world = geopandas.read_file(geopandas.datasets.get_path("naturalearth_lowres"))
image = Image.new("L", (WIDTH * OVERSAMPLE, HEIGHT * OVERSAMPLE))
draw = ImageDraw.Draw(image)


def pixels(ring):
    return [
        ((x + 180) / 360 * image.width, (90 - y) / 180 * image.height)
        for x, y in ring.coords
    ]


# Interior rings are ignored: the only one is Lesotho, which is land too.
for country in world.geometry:
    for polygon in getattr(country, "geoms", [country]):
        draw.polygon(pixels(polygon.exterior), fill=255, outline=255)

image = image.resize((WIDTH, HEIGHT), Image.Resampling.BOX)
image.save(OUT, optimize=True)
print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} KB")

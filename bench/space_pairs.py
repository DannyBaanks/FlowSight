"""Construct two pinhole projections with different geometry and identical RGBA."""
from pathlib import Path
import argparse
import base64
import json
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_space as space

# Width/height in mm. Independent front-facing panels at known axial distances.
# Camera center is at (160, 120) in pixel-edge coordinates, focal length 240 px.
CAMERA = (240., 240., 160., 120.)
WORLDS = {
    "a": [(-450, 0, 1500, 450, 600), (900, 0, 3000, 600, 800)],
    "b": [(-900, 0, 3000, 900, 1200), (450, 0, 1500, 300, 400)],
}


def project(panels):
    width, height = 320, 240
    fx, fy, cx, cy = CAMERA
    v, u = np.indices((height, width))
    rays = (u+.5-cx)/fx, (v+.5-cy)/fy
    rgb = np.empty((height, width, 3), np.uint8)
    rgb[:] = [217, 223, 232]
    depth = np.full((height, width), 4600, np.uint16)
    for (x, y, z, w, h), color in zip(panels, ([211, 51, 54], [29, 80, 199])):
        hit = ((abs(rays[0]*z-x) < w/2) & (abs(rays[1]*z-y) < h/2) & (z < depth))
        depth[hit] = z
        rgb[hit] = color
    return space.Scene(Image.fromarray(rgb).convert("RGBA"), depth, CAMERA)


def demo(folder):
    folder.mkdir(mode=0o700)
    a, b = (project(panels) for panels in WORLDS.values())
    assert a.image.tobytes() == b.image.tobytes()
    assert not np.array_equal(a.depth, b.depth)
    space.px._write(folder/"image.png", space.px.png_bytes(a.image))
    packets = []
    for name, scene in zip(WORLDS, (a, b)):
        with (folder/f"{name}-mm.png").open("xb") as target:
            Image.fromarray(scene.depth).save(target, "PNG")
        data = space.pack(scene)
        packets.append(base64.b64encode(data).decode("ascii"))
        recovered = space.unpack(data)
        assert np.array_equal(recovered.depth, scene.depth)
        assert recovered.image.tobytes() == scene.image.tobytes()
        space.px._write(folder/f"{name}.fsd", data)
        print(name, space.describe(recovered))
    template = Path(__file__).with_name("space.html").read_text(encoding="utf8")
    page = template.replace("__PACKETS__", json.dumps(packets))
    space.px._write(folder/"espacio.html", page.encode())
    print("Same RGBA, different Z", space.px.digest(a.image).hex())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    demo(parser.parse_args().folder)

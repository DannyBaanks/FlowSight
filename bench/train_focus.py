"""Reproducible FlowGen + ISyVG curriculum. Only the trainer imports both projects."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import gi
import numpy as np
from PIL import Image
from flowgen.core import program_gen as fg
import isyvg

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_focus as fs

TRAIN = range(96)
TEST = range(1000, 1048)
BUDGET = 2048


def raster(program):
    svg = isyvg.run_to_svg(program)
    pb = Rsvg.Handle.new_from_data(svg).get_pixbuf()
    return Image.frombytes("RGBA", (pb.get_width(), pb.get_height()), pb.get_pixels(),
                           "raw", "RGBA", pb.get_rowstride())


def scene(seed, held=False):
    rng = random.Random(seed)
    size = (240, 180) if not held else (256, 192)
    field = fg.make_blank_flow_image(32, 24)
    a, b, c = (rng.uniform(0, 6) for _ in range(3))
    freq = rng.uniform(.08, .65)
    fg.write_vector_field(field, lambda x, y: .65*math.sin(a + freq*x + y*.07),
                          lambda x, y: .65*math.cos(b + freq*y - x*.09))
    fg.write_scalar_field(field, lambda x, y: 128 + 88*math.sin(c + freq*(x + y)))
    background = field.resize(size, Image.Resampling.BICUBIC).convert("RGBA")
    program = [f"CANVAS {size[0]} {size[1]}", "COLOR #00000000"]
    for _ in range(rng.randint(3, 8)):
        x, y = (rng.randrange(30, s-30) for s in size)
        rx, ry = rng.randint(7, 29), rng.randint(6, 25)
        n = rng.choice((3, 10)) if held else rng.choice((4, 28))
        program.append(f"FILL #{rng.randrange(1 << 24):06x}")
        for i in range(n):
            t = (i+.5)*math.tau/n
            scale = .42 if n == 10 and i % 2 else 1
            u, v = round(x + rx*scale*math.cos(t)), round(y + ry*scale*math.sin(t))
            program.append(f"{'LINE' if i else 'MOVE'} {u} {v}")
        program.append("CLOSE")
    foreground = raster("\n".join(program))
    mask = np.asarray(foreground)[:, :, 3] > 127
    assert 0 < mask.sum() < mask.size
    return Image.alpha_composite(background, foreground), mask


def error(im, approx):
    return np.abs(np.asarray(im, dtype=np.int16)[:, :, :3] -
                  np.asarray(approx)[:, :, :3]).mean(axis=2)


def training_row(seed):
    im, mask = scene(seed)
    p = fs.Plan(im, BUDGET)
    # Each fine grid is exactly 3x its base. Pixel-centre assignment therefore
    # partitions both grids identically, making the objective additive by tile.
    def loss(grid):
        approx = fs.px._expand(Image.fromarray(p.colors[grid]), p.w, p.h)
        return error(im, approx) * (.5/mask.size + .5*mask/mask.sum())
    xs = (2*np.arange(p.w)+1)*p.cols//(2*p.w)
    ys = (2*np.arange(p.h)+1)*p.rows//(2*p.h)
    gains = np.bincount((ys[:, None]*p.cols + xs).ravel(),
                        weights=(loss(p.base) - loss(p.fine)).ravel())
    return p.features, gains, p.k


def train():
    dataset = [training_row(i) for i in TRAIN]
    rng = np.random.default_rng(1219)
    n = len(fs.FEATURES)
    population = np.vstack((np.eye(n), rng.normal(size=(32-n, n))))
    for generation in range(24):
        population /= np.linalg.norm(population, axis=1, keepdims=True)
        score = np.zeros(len(population))
        for features, gains, k in dataset:
            ids = np.argsort(-(population @ features.T), axis=1, kind="stable")[:, :k]
            score += gains[ids].sum(axis=1)
        elite = population[np.argsort(-score, kind="stable")[:6]]
        if generation in (0, 11, 23):
            print(f"generation={generation} train_gain={score.max()/len(dataset):.6f}", flush=True)
        children = elite[rng.integers(6, size=26)] + rng.normal(
            scale=.25*.85**generation, size=(26, n))
        population = np.vstack((elite, children))
    return dict(features=fs.FEATURES, weights=elite[0].round(8).tolist(),
                objective="0.5 global RGB MAE + 0.5 foreground RGB MAE",
                scenes=[TRAIN.start, TRAIN.stop-1], seed=1219, budget=BUDGET)


def evaluate(vector):
    policies = dict(uniform=None, contrast=np.eye(len(vector))[0],
                    gain_mae=np.eye(len(vector))[2], learned=vector)
    results = {name: [] for name in policies}
    for seed in TEST:
        im, mask = scene(seed, True)
        plan = fs.Plan(im, BUDGET)
        for name, policy in policies.items():
            packet = plan.encode(None if policy is None else plan.picks(policy))
            err = error(im, fs.render(packet))
            g, m = err.mean(), err[mask].mean()
            results[name].append([len(packet), g, m, (g+m)/2])
    learned = np.array(results["learned"])[:, -1]
    print("policy chars global object objective learned_wins")
    for name, samples in results.items():
        values = np.asarray(samples)
        print(name, *(f"{x:.4f}" for x in values.mean(axis=0)),
              int((learned < values[:, -1]).sum()) if name != "learned" else "-")
    return dict(first_seed=TEST.start, budget=BUDGET, columns=["chars", "global", "object", "objective"],
                scores={k: np.round(v, 6).tolist() for k, v in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new file for trained weights, otherwise verify")
    parser.add_argument("--scores", type=Path, help="new file for holdout scores")
    args = parser.parse_args()
    model = train()
    raw = (json.dumps(model, indent=2) + "\n").encode("ascii")
    if args.out:
        fs.px._write(args.out, raw)
    elif raw != fs.MODEL.read_bytes():
        raise SystemExit("model differs from focus_v1.json")
    results = evaluate(np.array(model["weights"]))
    if args.scores:
        fs.px._write(args.scores, (json.dumps(results) + "\n").encode("ascii"))

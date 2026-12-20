"""Build the synthetic paired-world corpus, portable JSONL and local RAG index."""
import argparse
from contextlib import closing
import hashlib
import json
import itertools
import math
from pathlib import Path
import random
import sqlite3

from train_focus import fg, raster, Image, np
import flowsight_rag as rag

CAMERA = (160., 160., 96., 72.)
SIZE = (192, 144)
COLORS = dict(rojo="d63142", azul="204ec8", verde="178451", amarillo="ffcc18",
              morado="8d42bc", naranja="ed7322")
SHAPES = ("rectángulo", "círculo", "triángulo", "rombo")
# Stratify every ordered pair of different colors, outlines and relative rows.
LAYOUTS = list(itertools.product(itertools.permutations(COLORS,2),
                                itertools.product(SHAPES,repeat=2),(-36,0,36)))
random.Random(1219).shuffle(LAYOUTS)
DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE scenes(
 id INTEGER PRIMARY KEY, pair_id INTEGER NOT NULL, split TEXT NOT NULL,
 doc TEXT NOT NULL, rgba_sha TEXT NOT NULL, fsd_sha TEXT NOT NULL UNIQUE,
 geometry TEXT NOT NULL, embedding BLOB NOT NULL, visual BLOB NOT NULL, fsd BLOB NOT NULL);
CREATE INDEX by_pair ON scenes(pair_id);
CREATE INDEX by_pixels ON scenes(rgba_sha);
CREATE VIRTUAL TABLE words USING fts5(doc, tokenize='unicode61 remove_diacritics 2');
"""


def shape(kind, color, x, y, rx, ry):
    if kind == "rectángulo":
        points = [(-rx,-ry), (rx,-ry), (rx,ry), (-rx,ry)]
    elif kind == "triángulo":
        points = [(-rx, ry), (0,-ry), (rx,ry)]
    else:
        n = 4 if kind == "rombo" else 32
        points = [(round(rx*math.cos(j*math.tau/n)), round(ry*math.sin(j*math.tau/n))) for j in range(n)]
    program = ["CANVAS 192 144", "COLOR #00000000", f"FILL #{COLORS[color]}"]
    for i,(a,b) in enumerate(points):
        program.append(f"{'LINE' if i else 'MOVE'} {x+a} {y+b}")
    program.append("CLOSE")
    return "\n".join(program)


def pair(index):
    seed = 810000+index
    rng = random.Random(seed)
    field = fg.make_blank_flow_image(24, 18)
    phase = rng.uniform(0, math.tau)
    freq = rng.uniform(.08, .48)
    fg.write_vector_field(field, lambda x,y:.53+.23*math.sin(phase+x*freq),
                          lambda x,y:.53+.22*math.cos(phase+y*freq))
    fg.write_scalar_field(field, lambda x,y:201+26*math.cos(phase+(x+y)*freq))
    im = field.resize(SIZE, Image.Resampling.BICUBIC).convert("RGBA")
    split = {0:"test",1:"dev"}.get(index%10,"train")
    if split=="train":
        layout = (index//10)*8+index%10-2
        colors, shapes, dy = LAYOUTS[layout%len(LAYOUTS)]
    else:
        colors, shapes, dy = rng.choice(LAYOUTS)
    center = rng.randrange(59, 86)
    objects, masks = [], []
    for i, color in enumerate(colors):
        kind = shapes[i]
        x, y = rng.randint(37, 60)+94*i, center+(2*i-1)*dy//2
        rx = rng.randint(13, 26)
        ry = rx if kind == "círculo" else rng.randint(14, 32)
        program = shape(kind, color, x, y, rx, ry)
        layer = raster(program)
        masks.append(np.asarray(layer.getchannel("A")) >= 128)
        im = Image.alpha_composite(im, layer)
        objects.append(dict(shape=kind, color=color, box=[x-rx,y-ry,2*rx,2*ry], program=program))
    assert not (masks[0] & masks[1]).any()
    rgba = rag.px.digest(im).hex()
    vector = rag.visual(im).tobytes()
    distances = [rng.randrange(900,1801,50),rng.randrange(2400,4001,50)]
    if rng.randrange(2):
        distances.reverse()
    for variant in range(2):
        depth = np.full(SIZE[::-1], 5000, np.uint16)
        panels = []
        for i, obj in enumerate(objects):
            z = distances[i^variant]
            depth[masks[i]] = z
            x,y,w,h = obj["box"]
            fx,fy,cx,cy = CAMERA
            panels.append(dict(**obj, xyz_mm=[(x+w/2-cx)*z/fx,(y+h/2-cy)*z/fy,z],
                               wh_mm=[w*z/fx,h*z/fy]))
        left, right = panels
        nearest = min(panels, key=lambda obj:obj["xyz_mm"][2])
        far = max(panels, key=lambda obj:obj["xyz_mm"][2])
        relation = "arriba" if dy>0 else "abajo" if dy<0 else "alineados"
        doc = (f"{left['shape']} {left['color']} a la izquierda y {right['shape']} {right['color']} "
               f"a la derecha. Posición del izquierdo: {relation}. "
               f"Más cerca de la cámara: {nearest['shape']} {nearest['color']}. "
               f"Al fondo: {far['shape']} {far['color']}.")
        geom = dict(seed=seed, size=SIZE, camera=CAMERA, wall_mm=5000, panels=panels,
                    relation=relation, nearest=nearest["color"])
        packet = rag.space.pack(rag.space.Scene(im,depth,CAMERA))
        copy = rag.space.unpack(packet)
        if rag.px.digest(copy.image).hex()!=rgba or not np.array_equal(copy.depth, depth):
            raise ValueError("FSD1 reconstruction mismatch")
        yield (index*2+variant+1, index, split, doc, rgba, hashlib.sha256(packet).hexdigest(),
               json.dumps(geom,ensure_ascii=False,separators=(",",":")), vector, packet)


def build(path, pairs=1800):
    if not 10 <= pairs <= 10000 or pairs % 10:
        raise ValueError("pairs must be a multiple of ten in 10..10000")
    path.parent.mkdir(parents=True,exist_ok=True)
    manifest = path.with_suffix(".jsonl")
    if manifest == path or manifest.exists():
        raise FileExistsError(manifest)
    embed = rag.encoder(rag.model_dir())
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as db, manifest.open("x",encoding="utf-8") as dst:
        db.executescript(DDL)
        with db:
            db.executemany("INSERT INTO meta VALUES (?,?)", [("schema",rag.SCHEMA),
                           ("encoder",rag.SIGNATURE),("pairs",str(pairs))])
            for start in range(0,pairs,10):
                rows = [row for index in range(start,start+10) for row in pair(index)]
                embeddings = embed.encode([row[3] for row in rows])
                for row, vec in zip(rows, embeddings):
                    db.execute("INSERT INTO scenes VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (*row[:7],vec.tobytes(),*row[7:]))
                    if row[2]=="train":
                        db.execute("INSERT INTO words(rowid,doc) VALUES (?,?)",(row[0],row[3]))
                    dst.write(json.dumps(dict(id=row[0],pair=row[1],split=row[2],caption=row[3],
                              rgba_sha256=row[4],fsd_sha256=row[5],**json.loads(row[6])),
                              ensure_ascii=False,separators=(",",":"))+"\n")
                if start%200==0:
                    print("built",start+10,"pairs",flush=True)
            if db.execute("SELECT count(DISTINCT rgba_sha) FROM scenes").fetchone()[0]!=pairs:
                raise ValueError("duplicate RGB across pairs")
            db.execute("INSERT INTO meta VALUES ('ready','yes')")
        print("worlds",db.execute("SELECT split,count(*) FROM scenes GROUP BY split").fetchall())
        print("integrity",db.execute("PRAGMA integrity_check").fetchone()[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=rag.database())
    parser.add_argument("--pairs",type=int,default=1800)
    args=parser.parse_args()
    build(args.db,args.pairs)

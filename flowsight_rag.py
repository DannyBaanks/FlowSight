"""Local retrieval over synthetic paired RGB-D worlds. No writes at query time."""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

import numpy as np
from PIL import Image

import flowsight_pixels as px
import flowsight_space as space

HOME = Path(__file__).resolve().parent/"reports"/"pixels-local"/"rag"
MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "onnx/model_qint8_avx512_vnni.onnx": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
SCHEMA = "FlowSight-RGBD-v1"
SIGNATURE = MODEL+"@"+REVISION+":qint8:mean:128:v1"
TEXT_DIM = 384
VIS_DIM = 12*9*3
ERRORS = px.ERRORS+(sqlite3.Error, RuntimeError, ImportError)


def model_dir():
    return Path(os.environ.get("FLOWSIGHT_RAG_MODEL", HOME/"model")).expanduser()


def database():
    return Path(os.environ.get("FLOWSIGHT_RAG_DB", HOME/"spatial-v1.sqlite")).expanduser()


def fetch():
    """Only this explicit installation action accesses the network."""
    import urllib.request
    model_dir().mkdir(parents=True, exist_ok=True)
    for key, wanted in FILES.items():
        path = model_dir()/Path(key).name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
                raise ValueError(f"unexpected existing file {path}")
        else:
            with urllib.request.urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{key}",
                                        timeout=120) as src:
                data = src.read(120_000_000)
            if hashlib.sha256(data).hexdigest() != wanted:
                raise ValueError(f"checksum failed for {key}")
            px._write(path, data)
        print(f"verified {wanted} {path.name}")


def normalized(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Encoder:
    """Pinned CPU model, prefix-specific pooling, no remote code or fallback."""
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        paths = [root/Path(key).name for key in FILES]
        for path, expected in zip(paths, FILES.values()):
            with path.open("rb") as stream:
                sha = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    sha.update(chunk)
            if sha.hexdigest() != expected:
                raise ValueError(f"embedding model checksum mismatch: {path.name}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(paths[0]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.names = [item.name for item in self.session.get_inputs()]
        self.tok = Tokenizer.from_file(str(paths[1]))
        self.tok.enable_truncation(max_length=128)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>"), pad_token="<pad>")

    def encode(self, texts, *, query=False):
        prefix = "query: " if query else "passage: "
        enc = self.tok.encode_batch([prefix+s for s in texts])
        ids = np.asarray([e.ids for e in enc], np.int64)
        mask = np.asarray([e.attention_mask for e in enc], np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        states = self.session.run(None, {k:feeds[k] for k in self.names})[0]
        if states.shape != (*ids.shape, TEXT_DIM) or not np.isfinite(states).all():
            raise ValueError("invalid embedding output")
        return normalized((states*mask[..., None].astype(np.float32)).sum(axis=1)).astype("<f4")


@lru_cache(maxsize=1)
def encoder(root):
    return Encoder(root)


def visual(im):
    """Contrast-normalized spatial color descriptor, independent of metric labels."""
    if isinstance(im, px.Raster16):
        im = im.preview()
    small = im.convert("RGBA").resize((12, 9), Image.Resampling.BOX)
    rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", small.size, "#808080"), small),
                     dtype=np.float32)[:, :, :3]
    return normalized((rgb-np.median(rgb, axis=(0, 1))).reshape(-1)).astype("<f4")


def open_index(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        meta = dict(conn.execute("SELECT key,value FROM meta"))
        if (meta.get("ready")!="yes" or meta.get("schema")!=SCHEMA or
                meta.get("encoder")!=SIGNATURE):
            raise ValueError("incomplete or incompatible scene index")
        return conn
    except Exception:
        conn.close()
        raise


def words(text):
    text = unicodedata.normalize("NFKD",text.casefold()).encode("ascii","ignore").decode()
    return re.findall("[a-z0-9]+",text)


def lexical(db, query):
    terms = [w for w in dict.fromkeys(words(query)) if len(w)>2][:32]
    if not terms:
        return {}
    expression = " OR ".join(f'"{w}"' for w in terms)
    return {key:-rank for key,rank in db.execute(
        "SELECT rowid,bm25(words) FROM words WHERE words MATCH ? ORDER BY 2,rowid",(expression,))}


# Small explicit vocabulary for constraints which a pooled sentence vector can
# confuse, especially left/right or foreground/background reversals.
CONCEPTS = {
    "rojo":"rojo roja red carmesi escarlata colorado colorada",
    "azul":"azul blue azulado azulada", "amarillo":"amarillo amarilla yellow",
    "verde":"verde green verdoso verdosa", "morado":"morado morada violeta purpura purple",
    "naranja":"naranja anaranjado anaranjada orange",
    "circulo":"circulo circular disco redondo redonda circle disk",
    "triangulo":"triangulo triangular triangle",
    "rectangulo":"rectangulo rectangular rectangle",
    "rombo":"rombo romboide diamante diamond",
}
LOOKUP = {token:label for label,aliases in CONCEPTS.items() for token in aliases.split()}
COLORS = {"rojo","azul","amarillo","verde","morado","naranja"}
SIDES = {"left":"left izquierda izquierdo", "right":"right derecha derecho",
         "near":"near closer cercano cercana cerca delante frente primer",
         "far":"far behind lejos lejano lejana fondo detras"}
ROLES = {token:role for role,aliases in SIDES.items() for token in aliases.split()}
UNSUPPORTED = set(("negro negra blanco blanca gris rosa pink black white pentagono "
                   "hexagono cuadrado square estrella cubo esfera cilindro personas persona "
                   "perro perros gato gatos animal casa arbol coche auto carretera poste postes").split())


def constraints(query):
    tokens = words(query)
    objects = []
    for pos,token in enumerate(tokens):
        label = LOOKUP.get(token)
        if not label:
            continue
        if (objects and len(objects[-1][0])==1 and pos-objects[-1][1]<=2 and
                ((objects[-1][0][0] in COLORS) != (label in COLORS)) and
                not set(tokens[objects[-1][1]+1:pos]) & {"y","and","con","o"}):
            objects[-1][0].append(label)
        else:
            objects.append(([label],pos))
    rules = [(set(keys), "any") for keys,_ in objects]
    for pos,token in enumerate(tokens):
        if token in ROLES and objects:
            # In "red to the left of blue", the spatial predicate binds red.
            before = [o for o in objects if o[1]<pos]
            after = [o for o in objects if o[1]>pos]
            prefix = before and "y" in tokens[before[-1][1]+1:pos]
            target = after[0] if after and (prefix or not before) else before[-1]
            rules.append((set(target[0]),ROLES[token]))
    return rules


def satisfies(geom, rules):
    if not rules:
        return True
    panels = geom["panels"]
    tags = [{p["color"],words(p["shape"])[0]} for p in panels]
    front = int(panels[1]["color"]==geom["nearest"])
    groups = {"any":tags,"left":[tags[0]],"right":[tags[1]],
              "near":[tags[front]],"far":[tags[1-front]]}
    return all(any(keys<=item for item in groups[role]) for keys,role in rules)


def search(db, query="", image=None, *, limit=3, mode="hybrid", query_vector=None):
    """Return one result per RGB pair, preserving both depth alternatives."""
    query = query.strip()
    if not 1<=limit<=10 or len(query)>512 or not (query or image is not None):
        raise ValueError("provide an image or 1..512 characters, limit 1..10")
    if mode not in ("hybrid","dense","lexical") or (image is not None and mode!="hybrid"):
        raise ValueError("image retrieval requires hybrid mode")
    if mode=="hybrid" and set(words(query)) & UNSUPPORTED:
        return []
    rows = db.execute("SELECT id,pair_id,doc,geometry,embedding,visual,rgba_sha FROM scenes "
                      "WHERE split='train' ORDER BY id").fetchall()
    if not rows:
        raise ValueError("empty training split")
    def matrix(col,dim):
        a = np.frombuffer(b"".join(r[col] for r in rows),"<f4").reshape(len(rows),dim)
        if not np.isfinite(a).all():
            raise ValueError("invalid vector data")
        return a
    semantic = np.zeros(len(rows))
    visual_score = np.zeros(len(rows))
    lexical_score = np.zeros(len(rows))
    if query and mode!="lexical":
        if query_vector is None:
            query_vector = encoder(model_dir()).encode([query],query=True)[0]
        semantic = matrix(4,TEXT_DIM) @ query_vector
    if query and mode!="dense":
        ranks = lexical(db,query)
        lexical_score = np.array([ranks.get(r[0],0.) for r in rows],dtype=float)
        lexical_score /= max(1e-12,lexical_score.max())
    if image is not None:
        visual_score = matrix(5,VIS_DIM) @ visual(image)
    rules = constraints(query) if mode=="hybrid" else []
    score = semantic+lexical_score*(1 if mode=="lexical" else .04)
    if image is not None:
        score = score + visual_score*.55
    winners = []
    seen = set()
    for j in np.argsort(-score,kind="stable"):
        key,pair,doc,raw,_,_,sha = rows[j]
        if pair in seen or (mode=="lexical" and lexical_score[j]<=0):
            continue
        if image is not None and visual_score[j]<.42:
            continue
        if mode=="hybrid" and query and not rules and semantic[j]<.84:
            continue
        geometry = json.loads(raw)
        if not satisfies(geometry,rules):
            continue
        alt = db.execute("SELECT id,geometry FROM scenes WHERE pair_id=? AND id!=? AND split='train'",
                         (pair,key)).fetchone()
        if not alt:
            raise ValueError("incomplete pair")
        winners.append(dict(id=key, pair=pair, caption=doc, geometry=geometry,
                            twin=alt[0], alternative=json.loads(alt[1]), rgba_sha256=sha,
                            cosine=round(float(semantic[j]),5) if query and mode!="lexical" else None,
                            visual=round(float(visual_score[j]),5) if image is not None else None,
                            lexical=round(float(lexical_score[j]),5) if query and mode!="dense" else None))
        seen.add(pair)
        if len(winners)>=limit:
            break
    return winners


def context(hits, budget=1800):
    if not 512<=budget<=8192:
        raise ValueError("budget must be 512..8192")
    if not hits:
        return "NO_MATCH Sin evidencia suficiente en este corpus sintético."
    lines = ["FlowSight RGB-D | Ejemplos sintéticos. Cita los ID. No transfieras medidas a una foto.",
             "Cada par tiene RGBA idéntico y profundidad opuesta. Sin Z, el orden real es desconocido."]
    for hit in hits:
        g = hit["geometry"]
        metrics = " ".join(f"{k}={hit[k]:.3f}" for k in ("cosine","visual") if hit[k] is not None)
        block = [f"[S{hit['id']}] {metrics} {hit['caption']}"]
        for panel in g["panels"]:
            z = panel["xyz_mm"][2]
            w,h = panel["wh_mm"]
            block.append(f"{panel['color']} Z={z} mm, ancho×alto={w:g}×{h:g} mm")
        block.append(f"[S{hit['twin']}] Mismos píxeles, delante {hit['alternative']['nearest']}.")
        if len("\n".join(lines+block))>budget:
            if len(lines)==2:
                lines.append(f"[S{hit['id']}] Delante {g['nearest']}. "+block[-1])
            break
        lines.extend(block)
    return "\n".join(lines)


def recall(query="",image_path="",limit=3,budget=1800):
    image = space.read(image_path).image if image_path else None
    with closing(open_index(database())) as db:
        return context(search(db,query,image,limit=limit),budget)


def extract(db, key, path):
    row = db.execute("SELECT fsd, fsd_sha FROM scenes WHERE id=?",(key,)).fetchone()
    if not row or hashlib.sha256(row[0]).hexdigest()!=row[1]:
        raise ValueError("missing or damaged example")
    space.unpack(row[0])
    px._write(path,row[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    subs.add_parser("fetch")
    ask = subs.add_parser("search")
    ask.add_argument("query",nargs="?",default="")
    ask.add_argument("--image",default="")
    ask.add_argument("--limit",type=int,default=3)
    ask.add_argument("--budget",type=int,default=1800)
    ask.add_argument("--json",action="store_true")
    out = subs.add_parser("extract")
    out.add_argument("id",type=int)
    out.add_argument("output")
    args = parser.parse_args(argv)
    try:
        if args.action=="fetch":
            fetch()
        else:
            with closing(open_index(database())) as db:
                if args.action=="extract":
                    extract(db,args.id,args.output)
                    print(f"S{args.id} FSD1 verified")
                else:
                    image = space.read(args.image).image if args.image else None
                    hits = search(db,args.query,image,limit=args.limit)
                    print(json.dumps(hits,ensure_ascii=False) if args.json else context(hits,args.budget))
        return 0
    except ERRORS as exc:
        print(f"DENY {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())

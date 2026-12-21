"""Validate and combine paired panels. The HTML stores coordinates only."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from pairwise_eval import digest, enc, measure, rank, report
from recurrent_eval import SOURCE

from flowsight_relations import iou


def diagnose(score, best_iou):
    if score["after"]:
        return "hit"
    if not score["name"]:
        return "class"
    if not score["expanded"]:
        return "proposal"
    if best_iou < 0.5:
        return "filtered"
    return "choice"


def inspect(entry):
    p, base, control, result = (
        entry[k] for k in ("photo", "base", "control", "result")
    )
    score = measure(p, base, control, result)
    if score != entry["metrics"]:
        raise ValueError("recorded metrics differ from replay")

    def overlap(box):
        return max(iou(box, b) for b in p["boxes"])

    def boxes(res):
        hit = next(iter(res["hits"]), None)
        return [hit["box"]] if hit and not hit["scene"] else []

    # The reference annotation is used only here, after the decision.
    best = max((r[2] for r in enc.candidates(base)), key=overlap, default=None)
    value = overlap(best) if best else 0
    trace = result["ranked"]
    return score, {
        **{
            k: score[k]
            for k in (
                "id",
                "label",
                "before",
                "after",
                "control",
                "small",
                "changed",
                "before_iou",
                "after_iou",
            )
        },
        "failure": diagnose(score, value),
        "layers": [
            boxes(base),
            boxes(control),
            boxes(result),
            p["boxes"],
            [best] if best else [],
        ],
        "pred": result["hits"][0]["label"] if boxes(result) else "",
        "reason": trace["reason"],
        "margin": trace.get("margin"),
        "size": p["size"],
        "best": value,
    }


def combine(folders):
    history = set()
    rows, items = [], []
    memory = None
    for folder in folders:
        raw = (folder / "raw.jsonl").read_bytes()
        meta = json.loads((folder / "plan.json").read_bytes())
        stats = json.loads((folder / "report.json").read_bytes())
        if (
            digest(raw) != stats["raw"]
            or meta["model"] != rank.SHA256
            or meta["control"] != enc.SHA256
            or memory not in (None, meta["memory"])
        ):
            raise ValueError("different predictions, model or memory")
        memory = meta["memory"]
        for p, entry in zip(
            meta["plan"], map(json.loads, raw.splitlines()), strict=True
        ):
            keys = (p["id"], entry["decoded"], entry["sha256"])
            if (
                p != entry["photo"]
                or history.intersection(keys)
                or type(p["id"]) is not int
            ):
                raise ValueError("duplicate or unexpected photo")
            history.update(keys)
            row, item = inspect(entry)
            rows.append(row)
            items.append(item)
    items.sort(key=lambda x: (x["before"] == x["after"], x["before"]))
    return report(rows) | {
        "outcomes": dict(Counter(i["failure"] for i in items))
    }, items


PAGE = """<!doctype html>
<html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta name="referrer" content="no-referrer"><title>FlowSight · Comparar cajas</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101719;color:#eef8f7;font:16px/1.5 system-ui}
main{max-width:1120px;margin:auto;padding:clamp(12px,3vw,42px)}
header,nav,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #425252;padding-bottom:16px}
h1,h2,p{margin:0}h1{font-size:23px}h2{font-size:27px}strong{color:#77ecd9}
nav,footer{padding:18px 0}button,select{background:#1d292c;color:inherit;border:1px solid #546569;border-radius:8px;padding:9px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#77ecd9}section{display:grid;grid-template-columns:2fr 1fr;gap:22px;align-items:start}
article{display:grid;gap:15px}small{font-size:14px;color:#b3cccd}figure{margin:0;background:#080d0f;border-radius:10px;overflow:hidden}
svg{display:block;width:100%;max-height:58vh}label{cursor:pointer}input{accent-color:currentColor}
#pos{margin-left:auto}#detail{border-top:1px solid #425252;padding-top:12px}
@media(max-width:760px){section{grid-template-columns:auto}nav{gap:7px}#pos{margin-left:0}select{max-width:100%}}
</style>
<main><header><h1><strong>FlowSight</strong> · Comparar cajas</h1><span id="total"></span></header>
<nav><select id="filter" aria-label="Casos"></select><select id="category" aria-label="Objetivo"></select>
<button id="prev" aria-label="Anterior">←</button><button id="next" aria-label="Siguiente">→</button><span id="pos"></span></nav>
<section><div><figure><svg id="image" role="img" aria-label="Comparación de regiones"></svg></figure>
<footer id="layers"></footer></div>
<article aria-live="polite"><small id="id"></small><h2 id="title"></h2><p id="prediction"></p>
<p id="detail"></p><p id="why"></p>
<label><input type="checkbox" id="online"> Ver fotos originales en línea</label>
<small id="network"></small></article></section>
<small>Un acierto exige la clase correcta y un solapamiento (IoU) de al menos 0,50 con una anotación de COCO.
La mejor caja admisible se identifica después de decidir, usando las anotaciones.</small></main>
<script>
const rows=DATA,el=id=>document.getElementById(id),put=(id,s)=>el(id).textContent=s;
const categories={hit:'Acierto conjunto',class:'Otra clase elegida',proposal:'Faltó una propuesta correcta',filtered:'Sin caja admisible correcta',choice:'Había una caja mejor'};
const groups={'Cambios frente a Recurrent-3':r=>r.changed,'Recuperados':r=>!r.before&&r.after,'Perdidos':r=>r.before&&!r.after,
 'Recuperados frente a Hypotheses':r=>!r.control&&r.after,'Perdidos frente a Hypotheses':r=>r.control&&!r.after,
 'Objetos pequeños':r=>r.small,'Todas las fotos':()=>true};
for(const k in categories)groups[categories[k]]=r=>r.failure===k;
for(const [k,fn] of Object.entries(groups)){
 const n=rows.filter(fn).length;if(n)el('filter').add(new Option(k+' · '+n,k));
}
if(rows.some(r=>!r.before&&r.after))el('filter').value='Recuperados';
el('category').add(new Option('Todas las clases',''));
for(const k of [...new Set(rows.map(r=>r.label))].sort())el('category').add(new Option(k,k));
const layers=[['Recurrent-3','#7abaff',true],['Hypotheses','#fbc665',false],['Ranked','#56ebc6',true],['COCO','#ff92c1',true],['Mejor admisible','#d6b1ff',false]];
for(const [title,color,on] of layers){
 const l=document.createElement('label'),b=document.createElement('input');
 l.style.color=color;b.type='checkbox';b.checked=on;b.onchange=draw;l.append(b,title);el('layers').append(l);
}
let list=[],i=0;
put('total',rows.length+' fotos · Recurrent-3 '+rows.filter(r=>r.before).length+' · Hypotheses '+rows.filter(r=>r.control).length+' · Ranked '+rows.filter(r=>r.after).length);
function draw(){
 const r=list[i],svg=el('image');svg.replaceChildren();
 el('prev').disabled=el('next').disabled=list.length<2;
 put('pos',list.length?(i+1)+' / '+list.length:'0 / 0');
 for(const key of ['id','title','prediction','detail','why','network'])put(key,'');
 if(!r){put('title','Sin fotos con esos filtros');return}
 const [width,height]=r.size;svg.setAttribute('viewBox',[0,0,width,height].join(' '));
 function add(tag,attrs){const node=document.createElementNS(svg.namespaceURI,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);svg.append(node);return node}
 put('network','El visor guarda solo medidas. Al activar las fotos, el navegador pide cada JPEG a COCO en Amazon S3.');
 if(!el('online').checked){
  for(let j=1;j<10;j++){
   const style={stroke:'#233238','stroke-width':0.65,'vector-effect':'non-scaling-stroke'};
   add('line',{x1:width*j/10,x2:width*j/10,y1:0,y2:height,...style});
   add('line',{y1:height*j/10,y2:height*j/10,x1:0,x2:width,...style});
  }
 }
 if(el('online').checked){
  const photo=add('image',{width,height,href:'SOURCE'+String(r.id).padStart(12,'0')+'.jpg'});
  photo.onerror=()=>{if(photo.isConnected)put('network','No se pudo descargar la foto. Las cajas siguen disponibles.')};
 }
 r.layers.forEach((boxes,n)=>{if(el('layers').querySelectorAll('input')[n].checked)for(const [x,y,width,height] of boxes)
 add('rect',{x,y,width,height,fill:'none',stroke:layers[n][1],'vector-effect':'non-scaling-stroke','stroke-width':n===0?5:3,'stroke-dasharray':['8 5','3 4','none','14 5','6 6'][n]})});
 put('id','COCO '+r.id+' · '+width+' × '+height+' · Objetivo '+r.label);put('title',categories[r.failure]);
 put('prediction','Predicción · '+(r.pred||'Sin objeto')+' · '+(r.changed?'Cambió de caja':'Conservó la caja'));
 const f=x=>x.toFixed(2).replace('.',',');
 put('detail','IoU de Recurrent-3 a Ranked · '+f(r.before_iou)+' → '+f(r.after_iou)+' · Mejor admisible '+f(r.best));
 put('why',({keep:'La ventaja no superó el margen de 1.',replace:'La alternativa superó el margen de 1.',tie:'Las dos primeras quedaron casi empatadas.',outside:'La caja inicial quedó fuera de las candidatas.',no_contest:'Faltaron alternativas admisibles.',unsupported_label:'Sin entrenamiento para esta clase.'})[r.reason]+(r.margin==null?'':' Ventaja de la mejor opción según el selector · '+f(r.margin)));
}
function reset(){i=0;const c=el('category').value;list=rows.filter(groups[el('filter').value]).filter(r=>!c||r.label===c);draw()}
function go(n){if(list.length){i=(i+n+list.length)%list.length;draw()}}
el('filter').onchange=el('category').onchange=reset;el('online').onchange=draw;
el('prev').onclick=()=>go(-1);el('next').onclick=()=>go(1);
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))go(e.key==='ArrowLeft'?-1:1)};
reset();
</script></html>"""


def render(items):
    return PAGE.replace("SOURCE", SOURCE).replace(
        "DATA", json.dumps(items, allow_nan=False).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    info, items = combine(args.folders)
    with args.out.open("x") as fp:
        fp.write(render(items))
    print(json.dumps(info, sort_keys=True, ensure_ascii=False))

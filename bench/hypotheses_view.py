"""Build a local, self-contained audit viewer from paired evaluations."""

import argparse
import base64
import json
from pathlib import Path

from hypotheses_eval import audit, digest, enc, report
from visual_quorum import inspect

from flowsight_relations import iou

PAGE = """<!doctype html>
<html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FlowSight · Decisiones visuales</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101619;color:#eff4fa;font:16px/1.5 system-ui}
main{max-width:1110px;margin:auto;padding:clamp(14px,3vw,40px)}
header,nav,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #414849;padding-bottom:18px}
strong{color:#77ecd9}h1,h2,p{margin:0}h1{font-size:23px;letter-spacing:-.5px}h2{font-size:28px;line-height:1.15}
nav,footer{padding:20px 0}button,select{background:#1d292c;color:inherit;border:1px solid #546569;border-radius:8px;padding:9px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#77ecd9}
section{display:grid;grid-template-columns:2fr 1fr;gap:24px;align-items:start}
article{display:grid;gap:16px}small,#why{color:#bdced3}small{font-size:14px}
figure{margin:0;background:#070b0d;border-radius:10px;overflow:hidden;display:grid;place-items:center;min-height:380px}
svg{width:100%;max-height:60vh}label{cursor:pointer}input{accent-color:currentColor}
#pos{margin-left:auto}#ref{padding-top:12px;border-top:1px solid #414849}
@media(max-width:730px){section{grid-template-columns:auto}figure{min-height:0}nav{gap:7px}#pos{margin-left:0}select{max-width:100%}}
</style>
<main><header><h1><strong>FlowSight</strong> · Decisiones visuales</h1><p id="totals"></p></header>
<nav><select aria-label="Filtro" id="filter"></select><button id="prev" aria-label="Anterior">←</button>
<button id="next" aria-label="Siguiente">→</button><span id="pos"></span></nav>
<section><div><figure><svg role="img" aria-label="Fotografía con regiones comparadas" id="photo"></svg></figure>
<footer id="layers"></footer></div>
<article aria-live="polite"><small id="identifier"></small><h2 id="label"></h2>
<p id="action"></p><p id="why"></p><p id="ref"></p><p id="native"></p><small id="status"></small></article></section>
<small>IoU mide el solapamiento de dos cajas de 0 a 1. Un acierto requiere la clase objetivo y un IoU de al menos 0,50 con una de sus anotaciones.</small></main>
<script>
const rows=DATA, el=id=>document.getElementById(id), put=(id,text)=>el(id).textContent=text;
const groups={'Cambios de caja':r=>r.changed,'Aciertos recuperados':r=>!r.before&&r.after,
'Aciertos perdidos':r=>r.before&&!r.after,'Cambios bloqueados':r=>r.challenge&&!r.changed,
'Objetos pequeños':r=>r.small,'Segunda lectura':r=>r.review,'Discrepancia de IoU':r=>r.disputed,'Todas las fotos':()=>true};
for(const [k,test] of Object.entries(groups)){
 const count=rows.filter(test).length;
 if(count)el('filter').add(new Option(k+' · '+count,k));
}
const layers=[['Anterior','#6ebfff',true],['Alternativa','#ffbd59',false],['Final','#51f5be',true],['Referencia COCO','#ff85bd',false]];
if(rows.some(r=>r.review))layers.push(['Visión nativa','#ffeb73',false]);
for(const [title,color,on] of layers){
 const l=document.createElement('label'),b=document.createElement('input');
 l.style.color=color;b.type='checkbox';b.checked=on;b.onchange=draw;l.append(b,title);el('layers').append(l);
}
let i=0,list=[];
put('totals',rows.length+' fotos · Aciertos conjuntos '+rows.filter(r=>r.before).length+' → '+rows.filter(r=>r.after).length);
function draw(){
 const r=list[i], svg=el('photo'), ns=svg.namespaceURI;
 const [width,height]=r.size, enabled=[...document.querySelectorAll('input')].map(e=>e.checked);
 svg.replaceChildren();svg.setAttribute('viewBox',[0,0,width,height].join(' '));
 function add(tag,attrs){const node=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);svg.append(node)}
 add('image',{width,height,href:'data:image/webp;base64,'+r.img});
 r.layers.forEach((boxes,n)=>{if(enabled[n])for(const [x,y,width,height] of boxes)
 add('rect',{x,y,width,height,fill:'none',stroke:layers[n][1],'vector-effect':'non-scaling-stroke','stroke-width':n===0?5:3,'stroke-dasharray':['8 5','3 4','none','14 5','5 4'][n]})});
 put('pos',(i+1)+' / '+list.length);put('identifier','COCO '+r.id+' · Panel '+r.panel);
 put('label',r.pred||'Sin objeto');put('action',({replace:'Cambió de caja',insufficient_gain:'Conservó la caja por falta de evidencia',keep:'Coincidieron ambos selectores',tie:'Conservó la caja por empate',no_contest:'Sin alternativas suficientes',outside:'Fuera del conjunto evaluable'})[r.reason]);
 put('why',r.cal?'Con desacuerdos similares en '+r.cal.photos+' fotos históricas, cambiar recuperó '+r.cal.gains+' aciertos y perdió '+r.cal.losses+'.':'No se aplicó una corrección por calibración.');
 put('ref',enabled[3]?'Objetivo · '+r.label+' · IoU '+r.before_iou.toFixed(2)+' → '+r.after_iou.toFixed(2)+' · '+(r.after?'Acierto':'Fallo'):'Activa Referencia COCO para comparar la decisión con las anotaciones.');
 put('native',enabled[4]?(r.review?r.review[2]+(r.pred?' · IoU de la caja final con esta lectura '+r.other.toFixed(3):'')+(r.disputed&&enabled[3]?' · Cambia el veredicto al umbral de 0,50.':''):'Sin segunda lectura para esta foto.'):'');
 put('status',!r.pred?'Sin hipótesis de objeto':enabled[3]&&enabled[4]&&r.review&&r.disputed?'Las dos lecturas discrepan. Revisar los límites.':enabled[3]&&enabled[4]&&r.review&&r.after&&r.review[0]===r.pred&&r.other>=.5?'Ambas lecturas respaldan la caja.':enabled[3]&&r.after?'Coincide con una fuente. Falta corroboración independiente.':'Hipótesis pendiente de corroboración.');
}
function reset(){list=rows.filter(groups[el('filter').value]);i=0;draw()}
function link(){
 const k=rows.findIndex(r=>String(r.id)===location.hash.slice(1));
 if(k<0)return;
 el('filter').value='Todas las fotos';list=rows;i=k;
 const inputs=document.querySelectorAll('input');
 inputs[0].checked=false;inputs[3].checked=true;
 if(inputs[4])inputs[4].checked=Boolean(list[i].review);
 draw()
}
window.onhashchange=link;
function go(n){i=(i+n+list.length)%list.length;draw()}
el('filter').onchange=reset;el('prev').onclick=()=>go(-1);el('next').onclick=()=>go(1);
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))go(e.key==='ArrowLeft'?-1:1)};
reset();link();
</script></html>"""


def items(folder):
    raw = (folder / "raw.jsonl").read_bytes()
    if digest(raw) != json.loads((folder / "report.json").read_bytes())["raw"]:
        raise ValueError("changed predictions")
    for row in map(json.loads, raw.splitlines()):
        base, result, p = row["base"], row["result"], row["photo"]
        trace = result["hypotheses"]
        score = audit(p, base, result)
        check = inspect(row)
        if score != row["metrics"]:
            raise ValueError("metric drift")

        def boxes(data, check=check):
            return [data["hits"][0]["box"]] if check["state"] != "NO_OBJECT" else []

        rival = (
            [enc.candidates(base)[trace["challenger"]][2]] if score["challenge"] else []
        )
        yield score | {
            "size": p["size"],
            "panel": folder.name,
            "cal": trace.get("calibration"),
            "pred": result["hits"][0]["label"] if boxes(result) else "",
            "layers": [boxes(base), rival, boxes(result), p["boxes"]],
            "img": base64.b64encode((folder / f"{p['id']}.webp").read_bytes()).decode(),
        }


def build(folders, out, native):
    rows = [r for folder in folders for r in items(folder)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate photo")
    if native:
        manual = json.loads(native.read_bytes())
        if manual.keys() - {str(r["id"]) for r in rows}:
            raise ValueError("unmatched second reading")
        for r in rows:
            review = manual.get(str(r["id"]))
            if review:
                name, boxes, _ = review
                if (
                    not isinstance(name, str)
                    or not isinstance(review[2], str)
                    or not boxes
                    or any(
                        len(box) != 4
                        or any(type(v) != int or v < 0 for v in box)
                        or min(box[2:]) <= 0
                        or box[0] + box[2] > r["size"][0]
                        or box[1] + box[3] > r["size"][1]
                        for box in boxes
                    )
                ):
                    raise ValueError("invalid second reading")
                r["layers"].append(boxes)
                r["review"] = review
                r["other"] = max(
                    (iou(a, b) for a in r["layers"][2] for b in boxes), default=0.0
                )
                r["disputed"] = (
                    name == r["pred"] == r["label"]
                    and (r["other"] >= 0.5) != r["after"]
                )
    rows.sort(key=lambda r: (r["before"] == r["after"], r["before"]))
    with out.open("x") as stream:
        stream.write(
            PAGE.replace(
                "DATA", json.dumps(rows, allow_nan=False).replace("<", "\\u003c")
            )
        )
    print(
        json.dumps(
            {
                "all": report(rows),
                "small": report([r for r in rows if r["small"]])
                if any(r["small"] for r in rows)
                else None,
                "categories": {
                    name: report([r for r in rows if r["label"] == name])
                    for name in sorted({r["label"] for r in rows})
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    build(args.folders, args.out, args.native)

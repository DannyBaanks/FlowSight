"""Compare blind search, zoom allocation and final decisions in a local HTML file."""

import argparse
import base64
import json
from pathlib import Path

from adaptive_eval import MODES, digest, evaluate

PAGE = """<!doctype html>
<html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlowSight · Búsqueda adaptativa</title>
<style>
*{box-sizing:border-box}body{background:#0d1218;color:#e8eff9;font:16px/1.5 system-ui;margin:0}
main{max-width:1280px;margin:auto;padding:clamp(14px,3vw,38px)}
header,nav,footer,.bar,.layers{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.bar,header{justify-content:space-between}header{padding-bottom:16px;border-bottom:1px solid #334051}
h1,h2,p{margin:0}h1{font-size:23px;letter-spacing:-.5px}h2{font-size:18px}
small{color:#adbed1;font-size:14px}strong{color:#66eed2}button,select{border:1px solid #45576b;background:#1b2635;color:inherit;border-radius:7px;padding:8px 13px;font:inherit;max-width:100%;cursor:pointer}
button:hover,select:hover{border-color:#66eed2}nav{margin:20px 0}.bar{padding:10px 0}
section{display:grid;grid-template-columns:1fr 1fr;gap:20px}
article{min-width:0}figure{background:#05080d;border-radius:10px;margin:0;overflow:hidden;display:grid;place-items:center;aspect-ratio:4/3}
svg{height:100%;width:100%;display:block}label{cursor:pointer}input{accent-color:currentColor}
.layers{margin:18px 0 8px;gap:17px}#pos{margin-left:auto}
footer{margin:20px 0 10px;border-top:1px solid #334051;padding-top:18px}
#frames{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px}
#frames button{padding:4px;display:grid;gap:3px;justify-items:center;font-size:13px}
#frames button.active{border-color:#ffc566;color:#ffc566}canvas{width:88px;max-width:22vw;aspect-ratio:1}
@media(max-width:750px){section{grid-template-columns:1fr;gap:10px}nav{gap:6px}#pos{margin-left:0}.layers{gap:8px;font-size:14px}.bar{padding:6px 0}h1{font-size:20px}}
</style>
<main><header><h1><strong>FlowSight</strong> · Búsqueda adaptativa</h1><p id="summary"></p></header>
<nav><select id="filter" aria-label="Casos"></select><button id="prev" aria-label="Anterior">←</button><button id="next" aria-label="Siguiente">→</button><span id="pos"></span></nav>
<div class="bar"><h2 id="id"></h2><small id="caption"></small></div>
<div id="layers" class="layers"></div>
<section id="panels"></section>
<footer><h2>Acercamientos adaptativos</h2><small id="tip"></small></footer>
<div id="frames"></div><small>IoU mide el solapamiento entre cajas. Cobertura requiere que alguna de las diez regiones alcance 0,50. La respuesta final exige también la clase correcta y puede usar una propuesta posterior de la memoria.</small>
</main>
<script>
const rows=DATA;
const el=id=>document.getElementById(id),put=(id,value)=>el(id).textContent=value;
const filters={'Nuevas regiones válidas en objetos pequeños':r=>r.small&&!r.a.blind&&r.b.blind,
'Objetos pequeños perdidos':r=>r.small&&r.a.blind&&!r.b.blind,
'Mejoró la respuesta final':r=>!r.a.joint&&r.b.joint,'Empeoró la respuesta final':r=>r.a.joint&&!r.b.joint,
'Encontró la región y falló al responder':r=>r.b.blind&&!r.b.joint,
'Objetos pequeños':r=>r.small,'Todas las fotos':r=>true};
for(const [name,predicate] of Object.entries(filters)){
 const n=rows.filter(predicate).length;if(n)el('filter').add(new Option(name+' · '+n,name));
}
const palette=[['Regiones 1–7','#a9c2ec',false],['Regiones 8–10','#5cefd4',true],['Respuesta final','#ffbf52',false],['Referencia COCO','#ff78b8',true]];
for(const [title,color,on] of palette){
 const label=document.createElement('label'), input=document.createElement('input');
 label.style.color=color;input.type='checkbox';input.checked=on;input.onchange=draw;
 label.append(input,title);el('layers').append(label);
}
for(const [key,title] of [['a','Multiescala'],['b','Adaptativa']]){
 const card=document.createElement('article');
 card.innerHTML='<div class="bar"><h2>'+title+'</h2><small id="score'+key+'"></small></div><figure><svg role="img" aria-label="'+title+'" id="svg'+key+'"></svg></figure><div class="bar"><span id="hit'+key+'"></span><small id="iou'+key+'"></small></div>';
 el('panels').append(card);
}
let subset=[],i=0,chosen=-1;
const small=rows.filter(r=>r.small);
put('summary','Cobertura de objetos pequeños · '+small.filter(r=>r.a.blind).length+' → '+small.filter(r=>r.b.blind).length+' de '+small.length);
function draw(){
 const r=subset[i],enabled=[...document.querySelectorAll('input')].map(b=>b.checked);
 const [width,height]=r.size,href='data:image/webp;base64,'+r.img;
 put('pos',(i+1)+' / '+subset.length);put('id','COCO '+r.id+(enabled[3]?' · '+r.label:''));
 put('caption',width+' × '+height+' px'+(enabled[3]?' · '+r.percent.toFixed(2)+' % del área':''));
 for(const key of ['a','b']){
   const data=r[key],svg=el('svg'+key);
   svg.replaceChildren();svg.setAttribute('viewBox',[0,0,width,height].join(' '));
   function add(tag,attrs){const node=document.createElementNS(svg.namespaceURI,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);svg.append(node)}
   add('image',{width,height,href});
   const layers=[data.regions.slice(0,7),data.regions.slice(7),data.box?[data.box]:[],r.boxes];
   layers.forEach((boxes,n)=>{if(enabled[n])for(const [x,y,width,height] of boxes)
    add('rect',{x,y,width,height,fill:'none',stroke:palette[n][1],'vector-effect':'non-scaling-stroke','stroke-width':[1,2.5,3,2.5][n],'stroke-dasharray':['4 5','none','9 4','5 3'][n]})});
   if(key==='b'&&chosen>=0){const [x,y,w,h]=r.frames[chosen].box;add('rect',{x,y,width:w,height:h,fill:'#ffbe5318',stroke:'#ffbe53','stroke-width':2})}
   put('score'+key,enabled[3]?'Mejor IoU inicial '+data.blind_iou.toFixed(3):'10 regiones');
   put('hit'+key,'Predicción · '+(data.pred||'Sin resultado'));
   put('iou'+key,enabled[3]?(data.joint?'Acierto':'Fallo')+' · IoU final '+data.iou.toFixed(3):'');
 }
 el('frames').replaceChildren();
 put('tip',r.frames.length?'Selecciona un recorte para ubicarlo en la foto.':'Se conservó la búsqueda inicial.');
 const image=new Image();image.onload=()=>{
    if(subset[i]!==r)return;
    el('frames').replaceChildren();
    r.frames.forEach((f,n)=>{
        const canvas=document.createElement('canvas');canvas.width=canvas.height=180;
        canvas.getContext('2d').drawImage(image,...f.box,0,0,180,180);
        const b=document.createElement('button');b.className=chosen===n?'active':'';
        b.append(canvas,'Recorte '+(n+1));b.onclick=()=>{chosen=chosen===n?-1:n;draw()};el('frames').append(b);
    })
 };image.src=href;
}
function reset(){subset=rows.filter(filters[el('filter').value]);i=0;chosen=-1;draw()}
function move(step){i=(i+step+subset.length)%subset.length;chosen=-1;draw()}
function link(){const k=rows.findIndex(r=>String(r.id)===location.hash.slice(1));if(k<0)return;el('filter').value='Todas las fotos';subset=rows;i=k;chosen=-1;draw()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);el('filter').onchange=reset;
window.onhashchange=link;document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))move(e.key==='ArrowLeft'?-1:1)};
reset();link();
</script></html>"""


def item(row, image):
    p = row["photo"]
    score = evaluate(p, row["results"])
    if score != row["metrics"]:
        raise ValueError("changed metrics")
    entry = {
        "id": p["id"],
        "small": score["small"],
        "label": p["label"],
        "size": p["size"],
        "boxes": p["boxes"],
        "percent": 100 * p["box"][2] * p["box"][3] / (p["size"][0] * p["size"][1]),
        "img": base64.b64encode(image).decode(),
    }
    for key, mode in zip("ab", MODES, strict=True):
        r = row["results"][mode]["result"]
        hit = next(iter(r["hits"]), {})
        entry[key] = score[mode] | {
            "regions": r["regions"],
            "box": None if hit.get("scene") else hit.get("box"),
            "pred": hit.get("label"),
        }
        if mode == "adaptive":
            entry["frames"] = r[mode]["frames"]
    return entry


def build(folder, out):
    report = json.loads((folder / "report.json").read_bytes())
    rows = []
    for key, expected in report["raw"].items():
        key = int(key)
        data = (folder / f"{key}.json").read_bytes()
        if digest(data) != expected:
            raise ValueError("changed predictions")
        rows.append(item(json.loads(data), (folder / f"{key}.webp").read_bytes()))
    rows.sort(key=lambda r: r["a"]["blind_iou"] - r["b"]["blind_iou"])
    with out.open("x") as stream:
        stream.write(
            PAGE.replace(
                "DATA", json.dumps(rows, allow_nan=False).replace("<", "\\u003c")
            )
        )
    print(len(rows), "photos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.folder, args.out)

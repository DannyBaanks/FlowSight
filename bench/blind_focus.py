"""Generate blind prompts locally. Only --send invokes ISyCode and the selected Spur model."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from train_focus import fs, raster

CASES = [
    (("red", "triangle", "BR"), ("blue", "square", "TL")),
    (("red", "square", "TR"), ("blue", "triangle", "BL")),
    (("red", "square", "BL"), ("blue", "square", "BR")),
]
PROMPT = """Interpreta tres mapas FSA1 independientes. No tienes acceso a las imágenes.
Cada cabecera indica ancho, alto, columnas y filas. Luego viene símbolo=RRGGBBAA.
Lee las filas de arriba hacia abajo y de izquierda a derecha. Cada + sustituye una celda
por un parche 3x3. Las líneas de nueve símbolos al final dan los parches en orden
de aparición de cada +, por filas. El fondo es claro. Hay dos figuras por escena.
Para cada figura estima cuadrante (TL arriba izquierda, TR arriba derecha, BL abajo
izquierda, BR abajo derecha) y forma (triangle o square). Devuelve solo JSON.
Formato de la lista de tres elementos [{"red":["cuadrante","forma"],"blue":["cuadrante","forma"]}, ...].
"""


def draw(case):
    program = ["CANVAS 240 180 #eef0ed", "COLOR #00000000"]
    for color, shape, quadrant in case:
        x = 60 if quadrant[1] == 'L' else 180
        y = 45 if quadrant[0] == 'T' else 135
        fill = "#dd2134" if color == "red" else "#1f52d7"
        points = [(-31, 31), (31, 31)]
        points += [(0, -31)] if shape == "triangle" else [(31, -31), (-31, -31)]
        program.append("FILL " + fill)
        for i, (u, v) in enumerate(points):
            program.append(f"{'LINE' if i else 'MOVE'} {x+u} {y+v}")
        program.append("CLOSE")
    return raster("\n".join(program))


async def generate(folder):
    packets = {"learned": [], "uniform": []}
    server = StdioServerParameters(command=sys.executable, args=[str(fs.MODEL.with_name("flowsight_mcp.py"))])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        for i, case in enumerate(CASES):
            im = draw(case)
            path = folder / f"{i}.png"
            fs.px._write(path, fs.px.png_bytes(im))
            response = await client.call_tool("flowsight_inspect_lossless", dict(
                image_path=str(path.resolve()), mode="pixels", query="focus", max_chars=1024))
            packet = response.content[0].text
            if packet != fs.focus(im, 1024):
                raise ValueError("MCP response differs from the local focus map")
            packets["learned"].append(packet)
            packets["uniform"].append(fs.Plan(im, 1024).encode())
    for name, maps in packets.items():
        print(name, "chars", [len(t) for t in maps], flush=True)
        fs.px._write(folder / (name+".txt"), (PROMPT+"\n\n".join(maps)).encode())


def score(answer):
    parsed = json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
    if len(parsed) != len(CASES):
        raise ValueError("expected three predictions")
    location = shape = both = 0
    for case, result in zip(CASES, parsed):
        for color, form, quadrant in case:
            q, s = result[color]
            location += q == quadrant
            shape += s == form
            both += q == quadrant and s == form
    return dict(location=location, shape=shape, both=both, total=2*len(CASES))


def ask(folder, name):
    cmd = ["isycode", "--provider", "spur", "--model", "spur-glm-5-3", "--no-tools",
           "--max-steps", "1", "--json", "-p", "-"]
    result = subprocess.run(cmd, input=(folder/(name+".txt")).read_bytes(), capture_output=True,
                            timeout=240)
    fs.px._write(folder/(name+".json"), result.stdout)
    fs.px._write(folder/(name+".log"), result.stderr)
    if result.returncode:
        raise SystemExit(f"ISyCode exit {result.returncode}, see {name}.log")
    response = json.loads(result.stdout)
    if response["tool_calls"] != 0 or len(response["provider_receipts"]) != 1:
        raise ValueError("expected exactly one provider request without tools")
    print(name, score(response["answer"]), response["usage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new local results directory")
    parser.add_argument("--send", action="store_true", help="two live provider requests")
    args = parser.parse_args()
    args.folder.mkdir(mode=0o700)
    asyncio.run(generate(args.folder))
    if args.send:
        for policy in ("learned", "uniform"):
            ask(args.folder, policy)

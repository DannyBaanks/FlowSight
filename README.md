<div align="center">
  <img src="docs/assets/hero.png" width="100%" alt="FlowSight. El visor compara un mapa de texto con la imagen original y muestra los bits del píxel seleccionado.">
  <h1>FlowSight</h1>
  <strong>Un agente de texto puede explorar una imagen, elegir dónde ampliar y comprobar cada píxel.</strong>
  <p><sub>Capturas, fotografías, vídeo y programas FLOW · Procesamiento local · CLI y servidor MCP</sub></p>
  <a href="https://github.com/DannyBaanks/FlowSight/actions/workflows/tests.yml"><img alt="Estado de las pruebas" src="https://img.shields.io/github/actions/workflow/status/DannyBaanks/FlowSight/tests.yml?branch=main&amp;style=flat-square&amp;label=tests"></a>
  <a href="requirements.txt"><img alt="Python 3.10 o superior" src="https://img.shields.io/badge/Python-3.10%2B-8270d8?style=flat-square"></a>
  <a href="docs/MCP_REGISTRATION.md"><img alt="MCP por stdio" src="https://img.shields.io/badge/MCP-stdio-157c72?style=flat-square"></a>
  <a href="zig_ocr/"><img alt="OCR opcional en Zig 0.16" src="https://img.shields.io/badge/Zig_OCR-0.16-b56d15?style=flat-square"></a>
  <a href="LICENSE"><img alt="CC0 1.0" src="https://img.shields.io/badge/CC0-1.0-50586b?style=flat-square"></a>
  <p><a href="#inicio-rápido">Inicio rápido</a> &middot; <a href="#galería">Galería</a> &middot; <a href="#formatos">Formatos</a> &middot; <a href="#agentes-y-memoria">MCP y memoria</a> &middot; <a href="#arquitectura">Arquitectura</a> &middot; <a href="#verificación">Pruebas</a></p>
</div>

**¿Qué hay arriba y a la izquierda del rectángulo rojo de la portada?** FlowSight encuentra una región amarilla, devuelve sus coordenadas y calcula la distancia entre las dos cajas. Un agente puede pedir después el color exacto de un punto o ampliar solo esa región. Interpretar el círculo como un sol ya requiere contexto.

<table>
<tr>
<td width="33.3%" valign="top">
<sub>01 &nbsp; EXPLORAR</sub>
<h3>Del mapa al detalle</h3>
Empieza con un mapa de texto de tamaño limitado. Pide contornos, relaciones, OCR o el historial de cambios de una zona.
</td>
<td width="33.3%" valign="top">
<sub>02 &nbsp; RECONSTRUIR</sub>
<h3>Del texto al píxel</h3>
Recupera los canales RGBA de 8 o 16 bits desde un paquete binario o ASCII. Verifica la reconstrucción con SHA-256.
</td>
<td width="33.3%" valign="top">
<sub>03 &nbsp; RECORDAR</sub>
<h3>De un ejemplo a otro</h3>
Enseña una región confirmada, registra falsos positivos y consulta ejemplos similares. Puedes revisar o retirar cada lección.
</td>
</tr>
</table>

## Inicio rápido

Usa Python 3.12 en Linux para seguir todos los ejemplos. La primera demostración usa una [escena incluida](evidence/m2_blocks/scene_1080p.png). Una vez instaladas las dependencias, funciona sin claves, GPU ni descargas de modelos.

```bash
git clone https://github.com/DannyBaanks/FlowSight.git
cd FlowSight
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Desde la raíz del clon, crea una carpeta nueva para las salidas. Conserva esta terminal abierta para los ejemplos siguientes.

```bash
img=evidence/m2_blocks/scene_1080p.png
mkdir -p reports/pixels-local
out=$(mktemp -d reports/pixels-local/demo.XXXXXX)
python3 bench/pixel_roundtrip.py "$img" --html "$out/pixels.html"
echo "$out/pixels.html"
```

Abre el HTML en un navegador reciente. Mueve el separador entre el mapa y el original. Selecciona el rectángulo rojo y usa las flechas para cambiar de píxel. Para consultar el punto de la portada desde la terminal, ejecuta

```bash
python3 flowsight_pixels.py point "$img" 1130 436
```

```text
EXACT (1130,436) RGBA8 #c3262eff MSB..LSB 11000011 00100110 00101110 11111111
```

Cada grupo de ocho bits corresponde a rojo, verde, azul y alfa, en ese orden. Para comprobar la imagen completa, compara el valor `sha256_wh_rgba` de los dos primeros comandos. El tercero describe las relaciones entre las regiones.

```bash
python3 flowsight_pixels.py pack "$img" "$out/scene.fsp"
python3 flowsight_pixels.py rebuild "$out/scene.fsp" "$out/scene.png"
python3 flowsight_relations.py "$img" --budget 512
```

En esta escena, la línea `R2 vs R1 centers: left,above box-gap=324.0px` sitúa el centro amarillo a la izquierda y por encima del rojo. Los 324 píxeles miden la separación entre cajas.

| Quiero… | Entrada o variante | Resultado |
|---|---|---|
| Trabajar con mi foto | Cambia `img` por la ruta de un PNG, JPEG o WebP estático | [Mapa y consultas exactas](GUIA.md) |
| Limitar el contexto | `flowsight_pixels.py map "$img" --budget 512` | Cuadrícula con fidelidad declarada. El límite se mide en caracteres |
| Transportar los píxeles como texto | Añade `--text` a `pack` y elige un archivo nuevo | Una línea Base85 que acepta `rebuild` |
| Inspeccionar una interfaz | `flowsight_screen.py -i captura.png --one-shot --canonical` | Paneles, controles candidatos, mapa, OCR disponible y huella |
| Conectar un agente | `python3 flowsight_mcp.py` | Servidor por entrada y salida estándar |

## Galería

<table>
<tr>
<td align="center" width="50%" valign="top">
<a href="docs/assets/screen-pixels.png"><img width="100%" src="docs/assets/screen-pixels.png" alt="Comparación deslizante entre el mapa reconstruido y el original, con lectura RGBA"></a>
<strong>Laboratorio de píxeles</strong><br>
<sub>Inspecciona un canal o un plano de bits y mide el error de la reconstrucción.</sub>
</td>
<td align="center" width="50%" valign="top">
<a href="docs/assets/screen-focus.png"><img width="100%" src="docs/assets/screen-focus.png" alt="La misma captura en versión original, cuadrícula uniforme y enfoque aprendido"></a>
<strong>Enfoque adaptativo</strong><br>
<sub>Compara dos mapas bajo el mismo presupuesto y localiza las celdas ampliadas.</sub>
</td>
</tr>
<tr>
<td align="center" width="50%" valign="top">
<a href="docs/assets/screen-relations.png"><img width="100%" src="docs/assets/screen-relations.png" alt="Contornos numerados del círculo, el rectángulo y la barra horizontal"></a>
<strong>Contornos y relaciones</strong><br>
<sub>Examina la posición relativa, la separación, el color y la simetría de cada región.</sub>
</td>
<td align="center" width="50%" valign="top">
<a href="docs/assets/screen-space.png"><img width="100%" src="docs/assets/screen-space.png" alt="Dos paneles vistos de lado en la nube de puntos y de frente en la imagen RGBA"></a>
<strong>Una imagen, dos escenas</strong><br>
<sub>Gira la nube de puntos y comprueba cómo dos profundidades distintas producen los mismos píxeles.</sub>
</td>
</tr>
</table>

<sub>Capturas directas de los visores HTML locales, enmarcadas para esta galería. La portada añade una lectura real de la CLI. Haz clic en cada vista para ampliarla.</sub>

<details>
<summary><strong>Generar los otros tres visores</strong></summary>

```bash
python3 bench/focus_view.py evidence/m4/corpus/case_pr_dark.png --html "$out/focus.html"
python3 bench/relations_view.py "$img" --html "$out/relations.html"
python3 bench/space_pairs.py "$out/lab"
```

Abre `focus.html`, `relations.html` y `lab/espacio.html` dentro de la carpeta de salida. En el último, alterna entre **Escena A** y **Escena B** y cambia el ángulo de giro.

</details>

## Formatos

Elige la representación según la pregunta. **Exacto** significa que se conservan los valores RGBA decodificados y las dimensiones. La compresión del archivo original, sus metadatos y el perfil de color quedan fuera de esa garantía.

| Formato | Qué conserva o describe | Uso |
|---|---|---|
| [FSP1 y FSP85](flowsight_pixels.py) | Píxeles exactos, dimensiones y hash en binario o Base85 | Archivar y reconstruir |
| [FSM1](GUIA.md#cómo-leer-el-resultado) | Cuadrícula textual, paleta y estado `EXACT` o `APPROX` | Leer una vista general o una región y volver a dibujarla |
| [FSA1 y FSL1](flowsight_focus.py) | Mapa de detalle variable y puntos de contraste local | Decidir dónde ampliar y exportar el mosaico a ISyVG |
| [FSR1](flowsight_relations.py) | Cajas candidatas, estabilidad de contornos y relaciones entre pares | Comparar posiciones, tamaños y distancias |
| [FSD1](flowsight_space.py) | Planos binarios reversibles y, opcionalmente, profundidad y cámara | Reconstruir RGBA, consultar XYZ o exportar PLY |
| [SQLite visual](flowsight.py) y [FLOW](flowsight_flow.py) | Paleta de hasta 64 colores en modo visual o canales de campo e instrucciones de FLOW | Consultar regiones, comparar y verificar pixel art o programas visuales |

**Los bits y la profundidad son cosas distintas.** En el volumen de bits, la tercera coordenada identifica una capa binaria. Para obtener medidas físicas, FlowSight necesita profundidad axial alineada en milímetros y parámetros de cámara. La [demostración RGB-D](bench/GUIA.md#reconstruir-la-imagen-desde-capas-binarias-y-explorar-la-profundidad) permite probar ambas representaciones.

## Agentes y memoria

El [servidor MCP](flowsight_mcp.py) expone **21 herramientas**. Un cliente como [ISyCode](https://github.com/DannyBaanks/ISyCode) puede pedir primero una descripción breve, inspeccionar una región y guardar una corrección confirmada.

<details open>
<summary><strong>Conectar el servidor y hacer la primera consulta</strong></summary>

En clientes que usan `mcpServers`, adapta las dos rutas absolutas al clon. El cliente inicia el proceso por `stdio`. Para ISyCode y el hub, consulta la [configuración y el catálogo completo](docs/MCP_REGISTRATION.md).

```json
{
  "mcpServers": {
    "flowsight": {
      "command": "/ruta/FlowSight/.venv/bin/python",
      "args": ["/ruta/FlowSight/flowsight_mcp.py"]
    }
  }
}
```

Pide al agente que llame a `flowsight_inspect_lossless` con estos argumentos. Sustituye la ruta por la del archivo que puede leer el servidor.

```json
{
  "image_path": "/ruta/FlowSight/evidence/m2_blocks/scene_1080p.png",
  "mode": "pixels",
  "query": "point",
  "x": 1130,
  "y": 436
}
```

El color esperado es `#c3262eff`. Prueba después `summary`, `focus`, `landmarks`, `relations`, `plane`, `spatial` o `xyz`. Para una captura de escritorio empieza por `flowsight_screen_run` con `one_shot=true`.

</details>

<details>
<summary><strong>Encontrar un objeto antes de conocer su nombre y aprender de una corrección</strong></summary>

Descarga una vez el extractor MobileNetV2 con `python3 flowsight_memory.py fetch`. El programa comprueba su SHA-256. La memoria de ejemplos empieza vacía.

> Hay un ave entre los árboles. ¿FlowSight la habría encontrado sin la pista?

1. Antes de decirle la etiqueta o pasarle un recorte, llama a `visual_recall` con la foto completa y `propose_only=true`. Conserva las zonas propuestas.
2. Consulta ejemplos con `visual_recall` o contrasta una etiqueta con `visual_verify`. Una similitud alta es una hipótesis.
3. Con la ubicación ya confirmada, usa `visual_teach` con etiqueta, procedencia y caja `[x, y, ancho, alto]`. Para un falso positivo usa `visual_reject` con la etiqueta equivocada.
4. Revisa la procedencia con `visual_history`. Para retirar un ejemplo por ID usa `visual_forget`.

Las escrituras requieren `confirmed=true`. El cliente debe obtener esa confirmación. A partir de ocho fotos distintas con cajas positivas, `locator=auto` puede ordenar regiones con el ajuste aprendido. Los ejemplos y contraejemplos viven en SQLite local. Los pesos del extractor permanecen fijos.

Con `selector="context"`, `visual_recall` contrasta la primera ubicación con otras regiones de la foto y con ejemplos de la misma clase. La [validación por fotografía](bench/GUIA.md#selección-de-regiones-y-consolidación) compara una memoria candidata con la anterior antes de habilitar este ajuste automático en una copia nueva.

[Guía de correcciones](bench/GUIA.md#memoria-visual-por-correcciones) · [Atención aprendida](bench/GUIA.md#atención-aprendida) · [Prueba con 100 fotos](bench/GUIA.md#repetir-la-prueba-de-100-fotos)

</details>

<details>
<summary><strong>Recuperar escenas por significado, apariencia o relaciones geométricas</strong></summary>

El índice RGB-D sintético combina SQLite, FTS5 y tres vectores por escena.

| Vector | Qué compara |
|---|---|
| Semántico | Descripciones en varios idiomas mediante E5 |
| Visual | Distribución espacial del color y histogramas por mitad |
| Relacional | Dirección, distancia, solapamiento, proporciones y profundidad relativa disponible entre dos cajas |

El vector relacional permite buscar estructuras parecidas aunque cambien los colores, la posición absoluta o la escala uniforme. El detector que estima las cajas desde una foto puede equivocarse. El índice de demostración contiene escenas sintéticas de dos figuras.

Instala `requirements-rag.txt`, ejecuta `python3 flowsight_rag.py fetch` y [genera el índice local](bench/GUIA.md#preparar-otra-copia-del-índice) con FLOW, FlowGen e ISyVG. Una vez creado, consulta por texto o geometría desde la CLI o con `flowsight_recall`.

```bash
python3 flowsight_rag.py search 'un disco carmesí a la izquierda de un rombo verde' --limit 1
python3 flowsight_rag.py search --boxes 10 10 21 40 90 10 23 30 --structure-only --limit 1
```

</details>

## Arquitectura

<img src="docs/assets/architecture.png" width="100%" alt="Las entradas pasan por análisis local y llegan al agente mediante CLI o MCP. Las descargas y conexiones a modelos externos son opcionales.">

<details>
<summary><strong>Pantallas, OCR, búsqueda y vídeo</strong></summary>

```bash
python3 flowsight_screen.py -i evidence/m5/seven_shots/shot_02_code_editor.png --one-shot --canonical
python3 flowsight_screen.py -i evidence/m3_screen/ui_1080p_after.png -vf "layout,controls,ui_diff=evidence/m3_screen/ui_1080p_before.png"
python3 flowsight_timeline.py evidence/m5/demo_timeline.mp4 --fps 2
```

| Módulo | Función |
|---|---|
| [Filtros](flowsight_screen.py) | Combina `crop`, `theme`, `layout`, `controls`, `text_bands`, `ocr`, `ui_map`, `ui_diff`, `blocks` y `vlm_probe` con `-vf`. `--json` incluye la huella del contenido |
| [OCR](flowsight_ocr.py) | Asocia texto a controles y registra motor, versión y confianza. `VISION_COMPLEMENT` sugiere recortes para resolver dudas |
| [Índice](flowsight_index.py) | `add`, `search` y `purge` guardan y consultan texto y geometría con caducidad. Devuelve recortes para profundizar |
| [Cambios](flowsight_diff.py) y [vídeo](flowsight_timeline.py) | Sigue controles entre fotogramas, omite cuadros estáticos y sitúa cambios de apariencia, texto y posición en el tiempo |
| [Bloques](flowsight_blocks.py) | Divide en mitades o cuartos, amplía recursivamente y comprueba continuidad entre bloques |
| [Fallos](flowsight_corpus.py) | Registra errores confirmados en un corpus privado separado de las lecciones visuales |

Las cajas de pantalla usan `[x0, y0, x1, y1)` con los bordes finales excluidos. Los recortes, las relaciones y las lecciones visuales usan `[x, y, ancho, alto]`. El origen está arriba a la izquierda.

</details>

<details>
<summary><strong>Pixel art y programas FLOW</strong></summary>

```bash
python3 flowsight.py index examples/sprite.png "$out/sprite.sqlite" --mode visual
python3 flowsight.py verify "$out/sprite.sqlite" examples/sprite.png
```

Para un programa [FLOW](https://github.com/DannyBaanks/FLOW), usa `--mode flow`. Los canales rojo y verde describen el campo vectorial y el azul conserva las instrucciones. Puedes consultar `field`, `instructions` y `scanline`. El análisis estático y la ejecución de la máquina virtual son operaciones independientes.

</details>

## Verificación

<details open>
<summary><strong>Dependencias, compilación y pruebas</strong></summary>

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q tests -rs
sha256sum --quiet -c SHA256SUMS.txt
```

La [integración continua](.github/workflows/tests.yml) prueba Python 3.10 y 3.12. El conjunto de desarrollo incluye RapidOCR. Para el motor de formas en CPU usa Zig 0.16 con el [atlas incluido](zig_ocr/atlas.manifest.json).

```bash
(cd zig_ocr && zig build test && zig build -Doptimize=ReleaseFast)
```

Tesseract es otra opción local. Las pruebas de integración con FLOW necesitan el repositorio hermano en `../FLOW` y su paquete en `PYTHONPATH`. Para probar con capturas de escritorio propias, configura explícitamente `FLOWSIGHT_BENCH_SCREENSHOTS` con una carpeta de PNG de 1920 × 1080.

</details>

<details>
<summary><strong>Evidencia, límites y evaluación de fotografías</strong></summary>

| Estado | Ejemplo | Cómo contrastarlo |
|---|---|---|
| `DEMONSTRATED` | Los canales de un píxel o la igualdad del raster reconstruido | [Pruebas de píxeles](tests/test_pixels.py) y [volumen](tests/test_space.py) |
| `INFERRED` | La identidad de un objeto o un posible cambio de estado de la interfaz | [Memoria visual](tests/test_visual_memory.py) y [comparación temporal](tests/test_m5_index_and_timeline.py) |
| `NOT_DEMONSTRATED` | Profundidad física desde un RGB sin calibrar, interactividad real de un control o reconocimiento universal de fotos | [Dos escenas con los mismos píxeles](bench/space_pairs.py) y [evaluación de atención](bench/attention_eval.py) |

El [experimento de una hora](bench/GUIA.md#ciclo-de-una-hora-con-dos-maestros) compara recuperación por ejemplos, atención y ambas juntas. Mide por separado si el objeto aparece entre las regiones propuestas y si el primer resultado acierta nombre y ubicación. Registra ganancias, pérdidas, desacuerdos y tokens. Reserva 20 fotos para comparar al final la memoria inicial con la actualizada.

La ejecución requiere Linux, ISyCode y credenciales del proveedor. Envía fotos públicas de COCO a dos modelos y puede tener costo. Los datos de cada ejecución se generan localmente. El [manifiesto piloto](bench/coco100.json) incluye identificadores, anotaciones y hashes.

**Informes históricos** · [Raster](evidence/m0/GATES.md) · [FLOW](reports/GATES_M1.md) · [Bloques](reports/GATES_M2.md) · [Pantallas](reports/GATES_M3.md) · [OCR y cambios](reports/GATES_M4.md) · [Índice y vídeo](reports/GATES_M5.md)

</details>

<details>
<summary><strong>Resolver problemas frecuentes</strong></summary>

| Síntoma | Qué revisar |
|---|---|
| `DENY` al crear una salida | Elige una ruta nueva. Los visores y paquetes protegen los archivos existentes |
| OCR ausente o incierto | Instala RapidOCR, compila Zig o configura Tesseract. Consulta la procedencia de la lectura |
| El agente no encuentra el archivo | Usa una ruta absoluta accesible desde el proceso MCP y confirma el intérprete de la configuración |
| `UNKNOWN` o memoria vacía | Descarga el extractor y registra ejemplos confirmados. Comprueba `FLOWSIGHT_VISUAL_DIR` |
| `NO_MATCH` en el índice RGB-D | Revisa la ruta `FLOWSIGHT_RAG_DB`, las dos cajas y los términos de búsqueda |
| Profundidad desconocida | Adjunta una profundidad alineada y los parámetros de la cámara para consultar medidas métricas |

</details>

## Privacidad y licencia

FlowSight analiza los originales en modo de lectura y devuelve coordenadas. El control del escritorio queda en manos del cliente. Los visores HTML y paquetes exactos pueden incluir píxeles transparentes. Trata esos archivos, los textos OCR y las bases locales como datos sensibles. Mantén las salidas privadas en `reports/pixels-local/`, excluida de Git.

El filtro [`vlm_probe`](flowsight_vlm.py) viene desactivado. Requiere un recorte explícito y autorización adicional para destinos remotos. Si tu cliente usa un modelo externo, revisa qué texto le envía.

El proyecto se distribuye bajo [CC0 1.0](LICENSE). Consulta los [avisos de terceros](THIRD_PARTY_NOTICES.md) para las fuentes, los modelos y los datos de evaluación.

<div align="center">
  <a href="#flowsight">Volver arriba</a> &middot; <a href="GUIA.md">Guía de píxeles</a> &middot; <a href="bench/GUIA.md">Experimentos</a> &middot; <a href="docs/MCP_REGISTRATION.md">MCP</a> &middot; <a href="https://github.com/DannyBaanks/FlowSight/issues">Reportar un fallo</a>
</div>

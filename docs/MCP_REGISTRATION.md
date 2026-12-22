# Registro MCP de FlowSight en `isymcp-hub` (Manual y Reversible)

> **Importante:** Este documento NO ha sido aplicado al hub global. Registrar o reiniciar `isymcp-hub.service` desconecta momentáneamente las sesiones TUI activas; hazlo solo cuando quieras activarlo.

## Tools expuestas por `flowsight_mcp.py` (21 tools, solo lectura sobre imágenes/videos)

1. `flowsight_map_blocks` — partición `1920×1080` en mitades/cuartos con paleta global y error medido.
2. `flowsight_get_block` — inspección compacta de un bloque (color + bordes Sobel + regiones).
3. `flowsight_subdivide_block` — zoom recursivo preservando coordenadas globales.
4. `flowsight_stitch_blocks` — continuidad real en costuras + fusión `CROSS-SEAM` + alineación de `block_notes`.
5. `flowsight_inspect_lossless` — modos `flow`, `visual` y [`pixels`](../GUIA.md#desde-mcp), con consultas de foco, relaciones y profundidad.
6. `flowsight_screen_filters` — catálogo declarativo estilo `ffmpeg -filters`.
7. `flowsight_screen_run` — pipeline `-vf` para capturas (`theme,layout,controls,text_bands,ocr,ui_map,ui_diff,vlm_probe`). Con `one_shot=true` aplica el preset `--one-shot` en una sola llamada (OCR Zig si está compilado, `max_chars>=16000`, `ocr_limit>=150`) e ignora `vf`. Con `canonical=true` devuelve un reporte determinista sin tiempos ni marca de caché, con línea `FINGERPRINT: content_sha256=…`.
8. `flowsight_screen_query` — consulta acotada por selector (`P0`, `W1`, `K0`, `ambiguities`, `vision_complement`/`vc`, `ocr`, `ui_diff`, `vlm_probe`). `canonical=true` quita la marca de caché y los campos de tiempo.
9. `flowsight_log_failure` — registra un fallo confirmado por el usuario (vía `ask_user`) en el corpus privado local de **esta PC** (`~/.local/share/flowsight/private_failures/`, `0700`/`0600`, fuera de git).
10. `flowsight_list_failures` — inspecciona fallos guardados localmente en esta PC para depuración.
11. `flowsight_index_add` — indexa explícitamente capturas en el índice local efímero SQLite+FTS5 (`ttl_hours`, `0700`/`0600`, sin guardar píxeles).
12. `flowsight_index_search` — búsqueda visual progresiva top-K (BM25 + filtros `theme`/`color`/`since`/`until`) con evidencia OCR, `bbox` exacto y sugerencia de `crop`.
13. `flowsight_index_purge` — expiración o purga explícita (`expired`, `all`, `sha256`, `path_prefix`).
14. `flowsight_timeline_scan` — percepción temporal sobre videos (`.mp4/.mkv/.webm`) o secuencias ordenadas de capturas con salto de frames estáticos y eventos con timestamp.
15. `flowsight_recall` — recupera ejemplos RGB-D del [índice sintético local](../bench/GUIA.md#buscar-escenas-por-estructura). Con `structure_only=true` y una referencia (`like_id`, `boxes` o `image_path`) compara la geometría sin usar el color para ordenar los resultados.
16. `visual_teach` guarda un ejemplo positivo confirmado.
17. `visual_recall` propone zonas y busca en memoria. Con `propose_only=true` no consulta ejemplos individuales. `locator=auto` usa el ajuste agregado a partir de ocho imágenes distintas con cajas positivas. `locator=baseline` conserva el método anterior. Con atención aprendida, `selector=context` revisa la primera caja sin reordenar las etiquetas. `selector=legacy` conserva la selección inicial y `selector=auto` usa la segunda etapa solo en memorias aprobadas. Consulta [selección y consolidación](../bench/GUIA.md#selección-de-regiones-y-consolidación).
18. `visual_reject` guarda un falso positivo confirmado para una etiqueta y región.
19. `visual_verify` contrasta una etiqueta con positivos y contraejemplos.
20. `visual_forget` retira el vector indicado y preserva la procedencia.
21. `visual_history` muestra el origen y la fecha de las correcciones.

Consulta la [guía de memoria visual](../bench/GUIA.md#memoria-visual-por-correcciones) para instalar el extractor de rasgos. Se necesitan pesos locales para reconocer y enseñar. Las herramientas de escritura requieren `confirmed=true`. El cliente es responsable de comprobar el consentimiento o la anotación. La memoria se comparte entre clientes del mismo usuario del sistema que apuntan al mismo directorio.

## Activación opt-in de `vlm_probe` en MCP (apagado por defecto)

Añade estas variables en el bloque `env` del servidor `flowsight` en `~/.config/isycode/mcp.json` (o en `servers.json`):
- `FLOWSIGHT_VLM_ENABLED="1"`
- `FLOWSIGHT_VLM_URL="http://127.0.0.1:11434/v1/chat/completions"` (loopback permitido por defecto; para endpoints remotos añade `FLOWSIGHT_VLM_ALLOW_REMOTE="1"`)
- `FLOWSIGHT_VLM_MODEL="tu-modelo-vlm"`
- `FLOWSIGHT_VLM_API_KEY="..."` *(opcional para endpoints locales; nunca se registra ni devuelve)*

## Paso 1 — Respaldo previo (reversible)

```bash
cp ~/.codex-web-http/hub/servers.json ~/.codex-web-http/hub/servers.json.bak-pre-flowsight
```

## Paso 2 — Entrada a agregar en `~/.codex-web-http/hub/servers.json`

Sustituye `/ruta/absoluta/FlowSight` por el directorio del clon. Usa el intérprete donde instalaste las dependencias.

```json
"flowsight": {
  "command": "/ruta/absoluta/FlowSight/.venv/bin/python",
  "args": ["/ruta/absoluta/FlowSight/flowsight_mcp.py"],
  "cwd": "/ruta/absoluta/FlowSight",
  "isolation": "shared"
}
```

## Paso 3 — Verificación antes de reiniciar el hub

```bash
cd "/ruta/absoluta/FlowSight"
PYTHONPATH="../FLOW:." python3 -m unittest tests/test_blocks_and_mcp.py tests/test_screen_filters.py tests/test_m4_adversarial.py -v
```

## Paso 4 — Backends locales de OCR

- **RapidOCR en CPU** se instala con `requirements-dev.txt` y se usa con `ocr` (`backend=auto` o `backend=rapidocr`).
- **Opcional adicional (`tesseract`):** si también deseas habilitar Tesseract como backend alternativo (`backend=tesseract`):

```bash
sudo apt update && sudo apt install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa
tesseract --list-langs
```

## Rollback

```bash
cp ~/.codex-web-http/hub/servers.json.bak-pre-flowsight ~/.codex-web-http/hub/servers.json
systemctl --user restart isymcp-hub.service
```

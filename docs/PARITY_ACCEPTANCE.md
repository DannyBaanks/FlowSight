# Aceptación — completar en el repo destino

Proyecto: FlowSight (flowsight-screen-v1 / flowsight_index)
Commit de baseline (original, sin cambios de paridad): HEAD aplicado sobre el clon local
Origen: Linux (POSIX) → Destino: Windows nativo (`win32`, CPython 3.12)
Procedencia de plantillas: `CrossPlatform-Parity/templates/PARITY_ACCEPTANCE.md`

## Adaptaciones (contrato + adaptador, sin duplicar producto)

1. `flowsight_screen.py` — `_VF_SPLIT`: la gramática `-vf` separa por `:`;
   en Windows `C:\` se confunde con separador y rompe la ruta. Se excluye el
   colon de la letra de unidad.
2. `flowsight_index.py` — conexiones SQLite cerradas con `closing()`: en
   Windows no se puede borrar un archivo abierto.
3. `flowsight_mcp_server.py` + `flowsight_mcp.py` — adaptador del SDK MCP:
   `mcp.server.mcpserver.MCPServer` (mcp 2.x) o `mcp.server.fastmcp.FastMCP`
   (mcp 1.x, la versión instalada). Sin ninguno de los dos: `UNAVAILABLE`.

## Resultados

| Caso/contrato | Windows nativo | Evidencia |
| --- | --- | --- |
| Gramática `-vf` con rutas de host | DEMONSTRATED | `flowsight_screen.py` `_VF_SPLIT` |
| Ciclo de vida de la BD SQLite | DEMONSTRATED | `flowsight_index.py` (`closing`) |
| Borrado de temporales con BD abierta | DEMONSTRATED | `tests/test_m5_index_and_timeline.py` |
| Servidor MCP con SDK 1.x | DEMONSTRATED | `flowsight_mcp_server.py` |
| Sin SDK MCP | UNAVAILABLE documentado | mismo módulo |
| OCR real sin mocks | **NOT_DEMONSTRATED** | ver abajo |
| Permisos POSIX 0700/0600 | SKIP (no aplica) | `tests/...:if os.name == 'posix'` |

Suite Windows (`python -m pytest -q tests`): **63 passed, 17 skipped, 1 failed**
(antes: 18 failed). El fallo restante, `test_gate_b_real_ocr_no_mocks...`, es del
motor OCR instalado (rapidocr-onnxruntime PP-OCRv4), no del código portado: con
el mismo pipeline deterministico los controles observados son
`['Email:','Target Branch','Merge pull request','Save',None]`; el texto del botón
`Cancel` de la fixture `pr_dark`/`pr_light` no se lee en este host. Se documenta
como `NOT_DEMONSTRATED` en vez de simularlo.

Restricciones de seguridad que no pueden degradarse: la BD privada guarda
metadatos y bboxes, nunca bytes de imagen (test de ausencia de `\x89PNG`).
Dependencias opcionales: sin motor OCR, estado `OCR_ABSENT` y fallo cerrado;
sin SDK MCP, el servidor no arranca pero el producto sigue importando.

Veredicto: **PARTIAL** — paridad funcional demostrada; único caso obligatorio
pendiente, el OCR real, limitado por el motor del host.
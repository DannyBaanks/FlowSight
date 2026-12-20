```bash
mkdir -p reports/pixels-local/enfoque && python3 -B bench/focus_view.py evidence/m5/seven_shots/shot_02_code_editor.png --html reports/pixels-local/enfoque/editor.html
```

**Regla de oro.** Conserva el original para verificar cualquier detalle. FSA1 y FSL1 son aproximaciones a ocho bits por canal. El visor contiene una copia reducida de la imagen y los mapas de texto pueden revelar información privada.

# Enfoque para agentes de texto

Ejecuta los comandos desde la raíz de FlowSight. El primer comando compara los dos mapas bajo el mismo límite y con la misma paleta. Su salida en esta máquina fue

```text
shot_02_code_editor.png uniform=2.8580/2023 learned=2.5203/1418
```

Abre `reports/pixels-local/enfoque/editor.html` localmente. El primer número de cada par es el error absoluto medio de los tres canales RGB, entre 0 y 255. El segundo es el tamaño en caracteres ASCII. La métrica incluye los canales RGB de píxeles transparentes. Los números corresponden a la resolución completa aunque el navegador muestre una miniatura. Activa **Marcar ampliaciones** para ver los parches que usó el selector. Puedes incluir varias entradas antes de `--html`.

## Crear el mapa, leerlo y dibujarlo

Cada salida debe tener un nombre nuevo. Para repetir la sesión cambia la carpeta de salida en los ejemplos. En la instalación local de desarrollo hay un visor de muestra en `reports/pixels-local/foco.html`.

```bash
python3 -B flowsight_focus.py map evidence/m5/seven_shots/shot_02_code_editor.png reports/pixels-local/enfoque/editor.fsa
```

```text
FSA1 APPROX map bytes=1418
```

El encabezado da ancho y alto en píxeles, columnas y filas de la cuadrícula. Después de la paleta RGBA vienen las filas. Lee de izquierda a derecha y de arriba abajo. Cada `+` consume una línea final con nueve símbolos dispuestos en tres filas de tres. Si todo un parche es del mismo color, se representa con un símbolo. El límite predeterminado es de 2048 caracteres, configurable entre 512 y 16384 con `--budget`. Las opciones de `--policy` son `learned`, `uniform`, `contrast` y `gain_mae`.

```bash
python3 -B flowsight_focus.py render reports/pixels-local/enfoque/editor.fsa reports/pixels-local/enfoque/editor.png
```

```text
FSA1 APPROX render bytes=6343
```

La reconstrucción usa exclusivamente el texto. Para pasarla a ISyVG se agrupan rectángulos vecinos del mismo color. El programa reconstruye el mosaico. Las formas originales, las capas y las instrucciones que lo originaron siguen siendo desconocidas.

```bash
python3 -B flowsight_focus.py vector reports/pixels-local/enfoque/editor.fsa reports/pixels-local/enfoque/editor.isyvg
```

```text
FSA1 APPROX vector bytes=12149
```

Para recuperar pistas de color que se pierden al reducir la paleta, examina las zonas de mayor contraste.

```bash
python3 -B flowsight_focus.py landmarks evidence/m5/seven_shots/shot_02_code_editor.png
```

```text
FSL1 1280 720 APPROX RGB8 over grey. Local contrast, not object IDs.
x,y,w,h pixels from top left | peak/255 | mean RGB top/mid/bottom | most chromatic RGB
144,552,64,24 | 121 | 25a955/57bd7d/34af62 | 16a34a
48,104,32,16 | 109 | 6d7078/363941/363941 | 6c7078
96,104,48,64 | 105 | 373a42/20222a/31333b | 81858d
432,104,40,16 | 105 | 5c5f67/383b43/383b43 | 82868e
240,176,24,16 | 102 | 4d4f57/676a72/676a72 | 878b93
96,552,40,24 | 100 | 27aa57/63c286/34af61 | 16a34a
```

FSL1 reduce el lado mayor a un máximo de 160 píxeles, compone sobre gris y compara cada color local con un desenfoque. Agrupa las desviaciones fuertes del percentil 99 y ordena las zonas por el contraste máximo. Cada fila contiene el rectángulo en el original, el contraste, el RGB medio de cada tercio vertical y el RGB con mayor diferencia entre canales. Las coordenadas parten de la esquina superior izquierda.

## Probar con ISyCode

Inicia una sesión nueva de ISyCode con el MCP local `flowsight` activo. Si el servidor estaba abierto al actualizar los archivos, reinícialo desde el panel MCP de esa sesión para que anuncie las consultas nuevas. Adjunta la foto y pide al agente que use `flowsight_inspect_lossless` con `mode="pixels"` y `query="focus"`. Para un límite total de 2048 caracteres, pide 1534 para el mapa y 512 para `query="landmarks"`, con dos saltos de línea entre ambos. Solicita `query="point"` o una región pequeña con `exact=true` para confirmar un detalle en el original.

Para probar únicamente el transporte de texto, el siguiente ensayo crea imágenes sintéticas con ISyVG, consulta FlowSight por MCP sobre stdio y guarda dos preguntas en una carpeta nueva. Necesitas los repositorios hermanos ISyVG, FlowGen y FLOW, además de PyGObject y librsvg. La consulta cotidiana de mapas y el visor funcionan sin el generador.

```bash
PYTHONPATH="../ISyVG:../FlowGen:../FLOW" OPENBLAS_NUM_THREADS=1 python3 -B bench/blind_focus.py reports/pixels-local/enfoque/prueba
```

```text
learned chars [404, 404, 478]
uniform chars [996, 996, 1000]
```

La opción explícita `--send` usa dos llamadas de pago según el plan del proveedor desde un espacio ya autorizado para Spur. Envía los mapas sintéticos mediante ISyCode con `--no-tools`, modelo `spur-glm-5-3`, una solicitud por pregunta. El agente recibe exclusivamente texto. El ensayo no cambia permisos. La puntuación distingue ubicación, forma y ambas correctas. El conteo de tokens incluye las instrucciones. La interfaz interactiva decide sus propias llamadas al MCP.

## Repetir el entrenamiento

```bash
PYTHONPATH="../ISyVG:../FlowGen:../FLOW" OPENBLAS_NUM_THREADS=1 python3 -B bench/train_focus.py --scores .git/focus-v1/final-repro.json
```

```text
generation=0 train_gain=5.033756
generation=11 train_gain=5.033756
generation=23 train_gain=5.065894
policy chars global object objective learned_wins
uniform 2027.7708 17.7080 30.5506 24.1293 47
contrast 1920.9792 18.0154 27.9845 22.9999 38
gain_mae 2030.9792 17.6982 28.2404 22.9693 32
learned 2013.4792 17.7117 28.0841 22.8979 -
```

Sustituye el destino de `--scores` por una ruta nueva en una carpeta existente o excluye esa opción. El entrenador comprueba los pesos contra `focus_v1.json`. Para guardar otros pesos usa `--out` con un archivo nuevo. El modelo de producción solo cambia si se edita el archivo de pesos que carga FlowSight.

El selector aprende una puntuación lineal de diez medidas de píxeles. La búsqueda evolutiva usa 96 escenas con rectángulos y elipses sobre campos de FlowGen. El ajuste minimiza la media del error RGB global y el error RGB dentro de las figuras. Se evalúan por separado 48 escenas de otra resolución con triángulos y estrellas. Las máscaras se usan para puntuar. El selector solo ve la imagen.

## Cómo interpretar los resultados

| Salida | Significado y acción |
|---|---|
| FSA1 APPROX | Mapa con pérdida. Usa FSP1 para conservar los píxeles. |
| FSL1 APPROX | Pistas de contraste. Un encabezado sin filas indica que ninguna zona cumplió los umbrales o cupo. |
| DENY | Revisa formato, dimensiones, presupuesto y que la salida sea nueva. Reduce el presupuesto si ISyVG supera 20000 operaciones. |
| learned_wins | Número de escenas donde el selector supera estrictamente al método de esa fila en el objetivo combinado. |
| model differs | Verifica las versiones del generador, el rasterizador y las bibliotecas antes de cambiar los pesos. |

## Trampas

- El ahorro en caracteres depende del contenido. Los tokens dependen además del modelo.
- Un error medio pequeño puede ocultar un objeto completo. FSL1 puede agrupar varias superficies o señalar una textura.
- La vista RGBA16 usa los ocho bits superiores. La transparencia parcial puede redondearse al rasterizar el dibujo en otro programa. El mapa conserva los valores de su propia paleta.
- La prueba con ISyCode usa el cliente de terminal sin herramientas. Un fallo de transporte queda en el archivo de registro. Una respuesta ausente no tiene puntuación.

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

## Ver cómo se relacionan los píxeles

```bash
python3 -B bench/relations_view.py evidence/m5/seven_shots/shot_02_code_editor.png --html reports/pixels-local/relaciones-editor.html
```

**Regla de oro.** Un contorno puede pertenecer a un reflejo, una sombra o varios objetos juntos. Verifica en el original antes de atribuirle una identidad. El HTML incluye una miniatura local.

```text
FSR1 APPROX 1280x720 regions=6
```

Abre el HTML y elige una región para ver su silueta, tamaño y relación con otra región. La opción **Aislar selección** oculta el resto de contornos. En una instalación nueva crea primero la carpeta del ejemplo del inicio. Para estudiar una foto, cambia la ruta de entrada y el nombre de salida. El visor se abre sin conexión.

Para obtener solo el texto usa la siguiente consulta.

```bash
python3 -B flowsight_relations.py evidence/m5/seven_shots/shot_02_code_editor.png --budget 512
```

```text
FSR1 1280 720 APPROX contour candidates, not object IDs
x,y,w,h px top-left | axis | votes/5 | fill%,mirrorLR% | RGB top/mid/base
R1 77,538,173,51 | horizontal | 5/5 | 99,99 | 16a34a/16a34a/16a34a
R2 274,178,126,16 | horizontal | 4/5 | 87,90 | 5a5d65/484b53/44474f
R2 vs R1 centers: right,above box-gap=344.8px height-ratio=0.31
R3 149,16,115,21 | horizontal | 4/5 | 76,86 | 1c202c/545963/575b66
R3 vs R2 centers: left,above box-gap=141.4px height-ratio=1.31
More omitted.
```

En ISyCode con el servidor actualizado pide `flowsight_inspect_lossless` con `mode="pixels"`, `query="relations"`, `limit=6` y `max_chars=700`. Usa `query="focus"` para ver el contexto de color. Ambos métodos admiten un mínimo de 512 caracteres por consulta. Para mantener 2048 en total, reserva 700 para las relaciones, 1346 para el mapa y dos saltos de línea.

El detector usa una vista de hasta 480 píxeles por lado y mide la variación de color del píxel central y sus ocho vecinos. Combina bordes conectados con interiores de color parecido cuyo perímetro coincide en parte con esos bordes. El filtro bilateral reduce las variaciones locales de compresión. Si sobran lugares en `limit`, agrega las formas casi rectangulares que están dentro de otra, como una ventana en su muro. Con muchas piezas adentro, sube `limit` hasta 16. En el texto, cada región se compara con la región anterior de centro más cercano.

| Campo | Interpretación |
|---|---|
| FSR1 APPROX | Geometría aproximada en coordenadas originales. El ancho y el alto siguen al origen superior izquierdo. |
| axis | Eje principal de la silueta. En una forma compacta no predomina ninguna dirección. |
| votes/5 | Cuántos umbrales de contraste producen cajas con intersección sobre unión de al menos 0,60. No equivale a certeza de identidad. |
| fill%,mirrorLR% | Porcentaje ocupado de la caja y coincidencia de la silueta con su reflejo izquierda-derecha, medida como intersección sobre unión. |
| RGB | Medianas de color de los tercios superior, medio e inferior del interior estimado, antes de filtrar. |
| centers, box-gap, height-ratio | Dirección entre centros, distancia mínima entre cajas y altura de la primera región dividida por la de referencia. Distancia cero también puede significar cajas superpuestas. |
| More omitted | El presupuesto dejó fuera regiones completas. Aumenta el presupuesto o reduce la imagen a una zona de interés. |
| No stable contours | En esta escala no hubo regiones suficientemente repetibles. Los detalles muy finos pueden haber desaparecido. |
| DENY | Revisa la ruta, los límites y el modo. Para muestras exactas usa point o region. |

### Repetir la prueba de relaciones

Usa las mismas dependencias del entrenamiento. Las siguientes salidas corresponden a las semillas de confirmación 5000 a 5099. La opción `--out` guarda resultados por escena en un archivo nuevo. Para repetir los comandos elige un directorio ya creado y destinos libres.

```bash
PYTHONPATH="../ISyVG:../FlowGen:../FLOW" OPENBLAS_NUM_THREADS=1 taskset -c 0-3 python3 -B bench/relations_eval.py --confirm --out .git/rel/confirm-raw.json
```

```text
single50 scenes 100 found=93 correct=93 background=0 shuffled=0
edges scenes 100 found=93 correct=93 background=0 shuffled=0
combined scenes 100 found=100 correct=100 background=0 shuffled=0
filtered scenes 100 found=97 correct=97 background=0 shuffled=0
```

```bash
PYTHONPATH="../ISyVG:../FlowGen:../FLOW" OPENBLAS_NUM_THREADS=1 taskset -c 0-3 python3 -B bench/relations_eval.py --confirm --jpeg --out .git/rel/confirm-jpeg.json
```

```text
single50 scenes 100 found=71 correct=71 background=1 shuffled=0
edges scenes 100 found=67 correct=67 background=0 shuffled=0
combined scenes 100 found=69 correct=69 background=0 shuffled=0
filtered scenes 100 found=97 correct=97 background=0 shuffled=0
```

Se comparan un umbral, cinco umbrales, la incorporación de interiores y la versión final con filtro bilateral y tolerancia ajustada. Cada escena incluye dos rectángulos o elipses alargados sobre campos sintéticos. La prueba JPEG usa calidad 75. **found** exige que las dos primeras cajas coincidan con las verdaderas, con intersección sobre unión de al menos 0,50 en cada una. **correct** exige además los dos ejes y los signos de ambos desplazamientos. **background** y **shuffled** cuentan escenas que produjeron algún candidato sobre fondos sin figuras y sobre píxeles barajados respectivamente.

El control barajado conserva los valores RGB y rompe la vecindad. Un resultado bueno en este ensayo no mide profundidad, reconocimiento de categorías ni desempeño general en fotografías.

## Reconstruir la imagen desde capas binarias y explorar la profundidad

```bash
python3 -B bench/space_pairs.py reports/pixels-local/espacio/lab
```

**Regla de oro.** La capa binaria indica el peso de un bit. La profundidad física necesita otra fuente de datos. Una imagen RGB por sí sola no determina las dimensiones en milímetros.

Desde la raíz de FlowSight usa una ruta de salida nueva. Abre el archivo `espacio.html` del directorio generado en un navegador con DecompressionStream y Web Crypto. La demo es autónoma. Esta es la salida de referencia.

```text
a FSD1 320x240 RGBA8 EXACT bits | APPROX contours xywh_px
SUPPLIED axial Z mm, 0 unknown. fx,fy,cx,cy=240,240,160,120 px.
XYZ right/down/forward mm. Center at median Z. WH assumes front-facing flat box.
R1 51,71,73,97 vertical RGB=#d33336 votes=5/5 XYZ=(-453.1,-3.1,1500.0) WH=(456.2,606.2) valid=100%
R2 207,87,49,65 vertical RGB=#1d50c7 votes=5/5 XYZ=(893.8,-6.2,3000.0) WH=(612.5,812.5) valid=100%
b FSD1 320x240 RGBA8 EXACT bits | APPROX contours xywh_px
SUPPLIED axial Z mm, 0 unknown. fx,fy,cx,cy=240,240,160,120 px.
XYZ right/down/forward mm. Center at median Z. WH assumes front-facing flat box.
R1 51,71,73,97 vertical RGB=#d33336 votes=5/5 XYZ=(-906.2,-6.2,3000.0) WH=(912.5,1212.5) valid=100%
R2 207,87,49,65 vertical RGB=#1d50c7 votes=5/5 XYZ=(446.9,-3.1,1500.0) WH=(306.2,406.2) valid=100%
Same RGBA, different Z 0caa62bf0d6912f7dc60b679d11c10905d2e73698f9eddcb5ad15dfc7bd90112
```

Selecciona **Vista frontal** y cambia entre A y B. La imagen coincide. Gira la nube y verás cómo cambia la distancia de cada panel. Haz clic en un píxel de la vista original y pulsa **Capas de bits**. Cada nivel activo aporta dos elevado al índice del nivel al valor del canal. Puedes cambiar de canal, usar las flechas para mover la selección y abrir otro archivo FSD1. El navegador reconstruye las muestras desde el paquete. Al mostrar imágenes grandes reduce la resolución de la vista previa.

### Crear y recuperar los datos

Para conservar solamente la imagen, cambia la ruta de entrada por tu foto. Si no hay datos de profundidad la vista métrica permanecerá desactivada.

```bash
python3 -B flowsight_space.py pack reports/pixels-local/espacio/lab/image.png reports/pixels-local/espacio/lab/solo-color.fsd
```

```text
FSD1 RGBA8 EXACT bytes=910 Z=unknown
```

Para incluir distancia, entrega un PNG monocromo de 16 bits del mismo tamaño, alineado píxel a píxel y sin distorsión. Cada muestra representa la coordenada Z axial en milímetros. El cero significa desconocido. Los parámetros de cámara son las focales fx, fy y el punto principal cx, cy, en píxeles. El centro del primer píxel se sitúa en (0,5, 0,5). Usa la calibración de tu propio sensor. Los valores del ejemplo corresponden solo a la escena sintética.

```bash
python3 -B flowsight_space.py pack reports/pixels-local/espacio/lab/image.png reports/pixels-local/espacio/lab/escena.fsd --depth-mm reports/pixels-local/espacio/lab/a-mm.png --camera 240 240 160 120
```

```text
FSD1 RGBA8 EXACT bytes=1735 Z=supplied
```

Recupera la imagen original decodificada. El archivo incluye RGBA de 8 o 16 bits por canal, incluso el color oculto por transparencia. El contenedor de cámara y los metadatos quedan fuera.

```bash
python3 -B flowsight_space.py rebuild reports/pixels-local/espacio/lab/escena.fsd reports/pixels-local/espacio/lab/recuperada.png
```

```text
EXACT sha256_wh_rgba=0caa62bf0d6912f7dc60b679d11c10905d2e73698f9eddcb5ad15dfc7bd90112
```

Exporta una nube PLY con XYZ en mm, índices de píxel y RGBA. Omite puntos sin profundidad.

```bash
python3 -B flowsight_space.py ply reports/pixels-local/espacio/lab/escena.fsd reports/pixels-local/espacio/lab/geometria.ply
```

```text
PLY points=76800 XYZ_mm
```

Consulta una muestra. Las coordenadas de cámara son X hacia la derecha, Y hacia abajo y Z hacia delante. Para cada píxel u,v se calcula X = (u + 0,5 − cx) Z / fx, y de manera análoga Y.

```bash
python3 -B flowsight_space.py point reports/pixels-local/espacio/lab/escena.fsd 88 120
```

```text
EXACT (88,120) RGBA8 #d33336ff MSB..LSB 11010011 00110011 00110110 11111111
XYZ_mm=(-446.875,3.125,1500) supplied-Z
```

Para el agente, las consultas de `flowsight_inspect_lossless` en modo `pixels` son `query="xyz"` para el punto y `query="spatial"` para el resumen siguiente. Si el MCP estaba abierto durante la actualización, reinícialo en esa sesión.

```bash
python3 -B flowsight_space.py describe reports/pixels-local/espacio/lab/escena.fsd
```

```text
FSD1 320x240 RGBA8 EXACT bits | APPROX contours xywh_px
SUPPLIED axial Z mm, 0 unknown. fx,fy,cx,cy=240,240,160,120 px.
XYZ right/down/forward mm. Center at median Z. WH assumes front-facing flat box.
R1 51,71,73,97 vertical RGB=#d33336 votes=5/5 XYZ=(-453.1,-3.1,1500.0) WH=(456.2,606.2) valid=100%
R2 207,87,49,65 vertical RGB=#1d50c7 votes=5/5 XYZ=(893.8,-6.2,3000.0) WH=(612.5,812.5) valid=100%
```

### Reconstruir desde el volumen 3D de bits

El PLY de bits usa Z como índice binario. Cada vóxel en (u, v, k) contiene los cuatro bits de esa capa como valores 0 o 255 en rojo, verde, azul y alpha_bit. Si los cuatro son cero se omite. Para recuperar el color de un canal se suman los pesos de sus bits activos. Este PLY no guarda las distancias. En una foto grande puede ocupar hasta 16 bytes por píxel por capa. Para uso cotidiano conserva el FSD1 comprimido.

```bash
python3 -B flowsight_space.py volume reports/pixels-local/espacio/lab/escena.fsd reports/pixels-local/espacio/lab/bits.ply
```

```text
FSB1 voxels=614400 Z=bit_index
```

```bash
python3 -B flowsight_space.py unvolume reports/pixels-local/espacio/lab/bits.ply reports/pixels-local/espacio/lab/desde-bits.png
```

```text
EXACT sha256_wh_rgba=0caa62bf0d6912f7dc60b679d11c10905d2e73698f9eddcb5ad15dfc7bd90112
```

| Resultado | Qué significa |
|---|---|
| EXACT | Se preservan las muestras RGBA, verificables por el mismo hash de dimensiones y valores. |
| Z=UNKNOWN o IF | La escala física se desconoce. El cociente de distancias solo se sostiene bajo las condiciones indicadas. |
| SUPPLIED | Se usó profundidad externa. Depende de la calibración y el registro del mapa. |
| APPROX, WH, valid | El ancho y alto estimados usan la caja del contorno a su profundidad mediana, suponiendo una superficie paralela a la imagen. El porcentaje mide la cobertura de Z válida dentro de la silueta estimada. |
| DENY | Revisa la integridad, el tipo de archivo, la cámara y que el destino esté libre. |

**Trampas.** Cada píxel aporta como máximo una superficie visible. Al girar aparecen huecos donde no había mediciones. Un editor de mallas puede reordenar los vértices o quitar las propiedades personalizadas. `unvolume` exige el orden original por capa, fila y columna y el perfil FSB1 del exportador. La imagen decodificada se comprueba contra su SHA-256. El visor representa RGBA16 con los ocho bits altos, aunque el inspector numérico conserva los dieciséis.

## Buscar escenas por estructura

```bash
python3 -B flowsight_rag.py search --like 4061 --structure-only --limit 1
```

```text
FlowSight RGB-D | Ejemplos sintéticos. Cita los ID. No transfieras sus medidas a una foto.
[S4951] structure=0.974 círculo amarillo a la izquierda y círculo rojo a la derecha. Posición del izquierdo: arriba. Más cerca de la cámara: círculo rojo. Al fondo: círculo amarillo. Cajas superpuestas. El rojo oculta parte del amarillo.
Respecto a [S4061] (izq./der.) formas rectángulo/triángulo → círculo/círculo, colores morado/naranja → amarillo/rojo, misma disposición y altura relativa, mismo orden de profundidad.
amarillo xywh_px=47,40,48,48 Z=2850 mm, ancho×alto=855×855 mm
rojo xywh_px=70,45,42,42 Z=1300 mm, ancho×alto=341.25×341.25 mm
[S4952] Píxeles distintos al invertir Z, delante amarillo.
```

**Regla de oro.** Cada distancia pertenece a su mundo sintético. Para una foto sin profundidad externa deja Z como desconocida, incluso cuando la similitud sea alta.

Ejecuta desde la raíz de FlowSight. El ejemplo usa el ID numérico de S4061. La referencia y su gemela se excluyen del ranking. Con dos cajas dadas en orden x, y, ancho, alto también puedes omitir por completo el color y la profundidad.

```bash
python3 -B flowsight_rag.py search --boxes 10 10 21 40 90 10 23 30 --structure-only --limit 1
```

```text
FlowSight RGB-D | Ejemplos sintéticos. Cita los ID. No transfieras sus medidas a una foto.
[S1091] structure=0.982 rectángulo naranja a la izquierda y círculo azul a la derecha. Posición del izquierdo: alineados. Más cerca de la cámara: rectángulo naranja. Al fondo: círculo azul.
naranja xywh_px=28,39,28,46 Z=1200 mm, ancho×alto=210×345 mm
azul xywh_px=136,45,34,34 Z=3250 mm, ancho×alto=690.625×690.625 mm
[S1092] Mismos píxeles, delante azul.
```

### Consultar por significado

El texto combina el modelo multilingüe E5, búsqueda de palabras FTS5 y reglas bilingües para enlazar figuras con colores y posiciones.

```bash
python3 -B flowsight_rag.py search 'un disco carmesí a la izquierda de un rombo verde' --limit 1
```

```text
FlowSight RGB-D | Ejemplos sintéticos. Cita los ID. No transfieras sus medidas a una foto.
[S3379] cosine=0.881 círculo rojo a la izquierda y rombo verde a la derecha. Posición del izquierdo: abajo. Más cerca de la cámara: rombo verde. Al fondo: círculo rojo.
rojo xywh_px=24,58,42,42 Z=4000 mm, ancho×alto=1050×1050 mm
verde xywh_px=122,27,38,32 Z=1050 mm, ancho×alto=249.375×210 mm
[S3380] Mismos píxeles, delante rojo.
```

En ISyCode, la herramienta MCP `flowsight_recall` acepta `query` y una referencia opcional. Para repetir el primer ejemplo envía `{"like_id":4061,"structure_only":true,"limit":1}`. También acepta `boxes` como dos listas de cuatro números o `image_path` para un archivo local. Cuando usas una imagen, FSR1 estima dos regiones. Si faltan regiones, la búsqueda exclusivamente estructural se abstiene. El índice se abre en modo lectura. Un agente conectado a un proveedor externo puede enviarle el texto de los ejemplos.

### Recuperar los píxeles y la profundidad

Esta copia local ya contiene los archivos de salida del ejemplo. Elige nombres nuevos al repetirlo.

```bash
python3 -B flowsight_rag.py extract 4061 reports/pixels-local/rag/S4061.fsd
```

```text
S4061 FSD1 verified
```

```bash
python3 -B flowsight_space.py rebuild reports/pixels-local/rag/S4061.fsd reports/pixels-local/rag/S4061.png
```

```text
EXACT sha256_wh_rgba=4f9c7d2fde136e03f4ef894345945700aba510b219441d455cf39ca9ddaf7f73
```

### Preparar otra copia del índice

Entorno probado con Python 3.12, SQLite con FTS5 y los paquetes de `requirements-rag.txt`. El generador necesita además PyGObject con Rsvg 2.0 y los repositorios hermanos ISyVG, FlowGen y FLOW. La consulta de un índice ya creado prescinde del generador. Los pesos cuantizados de E5 y el tokenizador se descargan solo al ejecutar `fetch`, que verifica SHA-256. Puedes elegir otra carpeta mediante `FLOWSIGHT_RAG_MODEL`.

```bash
python3 -B flowsight_rag.py fetch
```

```text
verified dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88 model_qint8_avx512_vnni.onnx
verified 0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39 tokenizer.json
```

Se crean `reports/pixels-local/rag/spatial.sqlite` y `spatial.jsonl`. El primero contiene los paquetes FSD1 y tres vectores por escena. El segundo conserva las etiquetas, programas de las figuras, cámara, dimensiones y hashes. Ambos quedan fuera de Git. La ruta por defecto ya está ocupada en esta máquina. Para generar otro conjunto elige una ruta nueva con `--db` y fija `FLOWSIGHT_RAG_DB` a esa ruta al consultar o evaluar.

```bash
PYTHONPATH="../ISyVG:../FlowGen:../FLOW" OPENBLAS_NUM_THREADS=1 taskset -c 0-3 python3 -B bench/rag_dataset.py
```

```text
built 10 pairs
built 210 pairs
built 410 pairs
built 610 pairs
built 810 pairs
built 1010 pairs
built 1210 pairs
built 1410 pairs
built 1610 pairs
built 1810 pairs
built 2010 pairs
built 2210 pairs
built 2410 pairs
worlds [('dev', 500), ('test', 500), ('train', 4000)]
integrity ok
```

### Medir la recuperación

El evaluador comprueba que ningún RGBA se comparte entre particiones y que los resultados provienen de entrenamiento. Usa una escena por pareja de prueba y toma una de cada cuatro para texto y JPEG. Elige un archivo de salida libre.

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0-3 python3 -B bench/rag_eval.py --out reports/pixels-local/rag/verified.json
```

```text
evaluated 1
evaluated 41
evaluated 81
evaluated 121
evaluated 161
evaluated 201
evaluated 241
{"different_and_matched": 84, "different_shapes_and_colors": 86, "en_dense_n": 63, "en_dense_top1": 23, "en_dense_top5": 53, "en_hybrid_n": 63, "en_hybrid_top1": 63, "en_hybrid_top5": 63, "en_lexical_n": 63, "en_lexical_top1": 0, "en_lexical_top5": 0, "es_dense_n": 63, "es_dense_top1": 61, "es_dense_top5": 63, "es_hybrid_n": 63, "es_hybrid_top1": 63, "es_hybrid_top5": 63, "es_lexical_n": 63, "es_lexical_top1": 29, "es_lexical_top5": 63, "estimated_layout_n": 63, "estimated_layout_top1": 54, "estimated_layout_top5": 54, "image_n": 63, "image_top1": 56, "image_top5": 58, "invariant": 250, "structure_n": 250, "structure_top1": 245, "structure_top5": 249}
```

| Indicador | Cómo interpretarlo |
|---|---|
| `cosine` | Similitud de los vectores de texto E5 de 384 dimensiones. El ranking híbrido incorpora palabras y restricciones adicionales. |
| `visual` | Similitud de color y posición en una cuadrícula y dos histogramas, 360 dimensiones. |
| `structure` | Similitud geométrica de dos cajas, 12 componentes de dirección, proporción, distancia y solapamiento más 2 de profundidad relativa si está disponible. No es una probabilidad. |
| `structure_top1` | Primer vecino con la misma clase de disposición, altura relativa y orden de profundidad a partir de geometría conocida. `different_and_matched` exige además que cambien forma y color en ambas posiciones. |
| `estimated_layout_top1` | Coincidencia de disposición y altura al estimar las cajas desde JPEG, sin Z. |
| `image_top1` | Aciertos en los dos colores ordenados desde JPEG. El descriptor se ajustó después de observar errores en esta serie. |
| `es_hybrid_top1`, `en_hybrid_top1` | Forma y color del primer objeto en consultas con plantilla. Hay preguntas repetidas. |
| `NO_MATCH` | Falta evidencia compatible. Revisa las cajas o simplifica la consulta. |
| `DENY` | Revisa rutas, integridad, versión del índice, parámetros y archivos de destino. |

**Trampas.** Las escenas contienen dos paneles planos de cuatro familias de formas y seis colores. Los ID incluyen ambos órdenes de profundidad. A veces la oclusión cambia la imagen. Las cajas originales incluyen partes ocultas que el detector de una foto puede perder. La invariancia a traslación y escala uniforme se aplica al vector de cajas, no al detector de regiones ni a rotaciones. La búsqueda escanea los vectores de entrenamiento en memoria. Las mediciones describen este conjunto sintético y no validan fotografías naturales.

## Memoria visual por correcciones

En ISyCode, adjunta una foto y pide «Usa visual_recall con propose_only=true. Dime qué zonas revisarías antes de buscar en memoria». Para la instalación inicial, desde la raíz de FlowSight ejecuta lo siguiente.

```bash
python3 -B flowsight_memory.py fetch
```

```text
verified c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f mobilenetv2-7.onnx
```

**Regla de oro.** Enseña únicamente una corrección explícita con una zona confirmada o una anotación de origen conocido. Si solo sabes que hay un ave entre los árboles, pide que te señalen la zona antes de registrarla. El cliente debe comprobar la confirmación. La marca `confirmed=true` declara que se obtuvo.

El extractor local usa la activación anterior a la clasificación de [MobileNetV2](https://huggingface.co/onnxmodelzoo/mobilenetv2-7) con pesos fijos. Cada ejemplo aporta un vector de 1280 rasgos normalizados. Se busca por similitud del coseno. Las correcciones están separadas de los ejemplos RGB-D sintéticos y del registro de fallos. Los servidores ya abiertos incorporan las nuevas herramientas cuando se vuelven a iniciar.

| Herramienta | Qué pedir al agente |
|---|---|
| `visual_recall` | Pasar `image_path` sin pistas. Con `propose_only=true` devuelve zonas sin consultar etiquetas ni cajas individuales. Consulta [Atención aprendida](#atención-aprendida) para comparar los dos métodos. Sin ese parámetro compara también con la memoria y puede recuperar la ubicación conocida de una foto repetida. |
| `visual_teach` | Registrar `image_path`, `label`, `box` y `confirmed=true`. Para una escena entera omitir la caja y usar `scene=true`. `source` identifica al origen, por defecto `human`. |
| `visual_reject` | Mismos parámetros, indicando la etiqueta equivocada. Un negativo cercano descarta ese candidato para esa etiqueta y zona. |
| `visual_verify` | Contrastar una etiqueta exacta y una caja opcional. Si buscas un pez, escribe la etiqueta guardada, por ejemplo `pez`. No traduce sinónimos. |
| `visual_history` | Consultar `memory_id` numérico o `label`. Muestra procedencia, fecha UTC, SHA-256 de los píxeles, caja y estado. |
| `visual_forget` | Retirar un ID explícito con `confirmed=true`. Se pone el vector a NULL y se conserva una ficha de auditoría. No garantiza borrado forense. |

Las cajas siguen el orden `[x,y,ancho,alto]` en píxeles de la imagen decodificada, con origen arriba a la izquierda, sin aplicar rotación EXIF. El tamaño mínimo del recorte es 8×8. Si corriges una etiqueta contradictoria para la misma zona y foto, retira primero la lección equivocada. Cada pose o ejemplar distinto puede aportar un ejemplo nuevo.

**Caso comprobado.** En una copia aislada de la memoria, la foto COCO 530099 recibió la hipótesis «ave» en `[191,211,126,78]`. Registramos el falso positivo y luego la caja de referencia del gato. Esta es la salida del MCP durante la corrección.

```jsonl
{"before": {"id": 31, "label": "ave", "box": [191, 211, 126, 78], "scene": false, "similarity": 0.6437, "same_image": false, "against_id": null, "against": 0}}
{"verify_before": {"regions": [[191, 211, 126, 78]], "hits": [{"id": 31, "label": "ave", "box": [191, 211, 126, 78], "scene": false, "similarity": 0.6437, "same_image": false, "against_id": null, "against": 0}], "status": "HYPOTHESIS"}}
{"reject": {"status": "REJECTED", "id": 41, "label": "ave", "box": [191, 211, 126, 78], "source": "coco val2017 530099 review"}}
{"verify_after": {"regions": [[191, 211, 126, 78]], "hits": [], "status": "COUNTEREXAMPLE", "counterexample": {"id": 41, "box": [191, 211, 126, 78], "similarity": 1.0}}}
{"teach": {"status": "TAUGHT", "id": 42, "label": "gato", "box": [161, 179, 268, 121], "source": "coco val2017 530099"}}
{"after": {"id": 42, "label": "gato", "box": [161, 179, 268, 121], "scene": false, "similarity": 1.0, "same_image": true, "against_id": null, "against": 0}}
{"forget": {"status": "WITHDRAWN", "id": 42}}
{"forget": {"status": "WITHDRAWN", "id": 41}}
{"restored": {"id": 31, "label": "ave", "box": [191, 211, 126, 78], "scene": false, "similarity": 0.6437, "same_image": false, "against_id": null, "against": 0}}
```

La segunda lectura recuperó la misma foto. Retirar ambas lecciones restauró el resultado original. Esta demostración ocurrió después de calcular las métricas.

### Repetir la prueba de 100 fotos

Los originales de [COCO val2017](https://huggingface.co/datasets/merve/coco) se descargan solo si faltan. El manifiesto `bench/coco100.json` conserva identificadores, hashes, enlace de origen, ID de licencia y partición. Las imágenes permanecen fuera de Git. Respeta las licencias individuales al compartirlas.

```bash
python3 -B bench/visual_eval.py fetch
```

```text
verified 100 COCO val2017 photos
```

Reserva un directorio de salida y una memoria vacíos. Cambia los nombres de esta ejecución si ya existen. El primer paso lee los cien JPEG numerados sin abrir las anotaciones. El segundo comprueba los hashes, registra ejemplos por MCP y verifica que no cambien las propuestas. Para repetir el mismo experimento conserva el mismo orden de fotos y versión de OpenCV.

```bash
taskset -c 0-3 python3 -B bench/visual_eval.py blind --out reports/pixels-local/birds/run3 --memory "$HOME/.local/share/flowsight/eval-coco-1220"
```

```text
blind 10
blind 20
blind 30
blind 40
blind 50
blind 60
blind 70
blind 80
blind 90
blind 100
blind_sha256 0e68bb4e90a5dc75b319265b987a86ee66e3277c4f269e5820fce87c115129f3
```

```bash
taskset -c 0-3 python3 -B bench/visual_eval.py evaluate --out reports/pixels-local/birds/run3 --memory "$HOME/.local/share/flowsight/eval-coco-1220"
```

```text
{'objects': 80, 'blind_top1': 23, 'blind_top5': 41, 'blind_top10': 48}
examples 1 evaluated 10
examples 1 evaluated 20
examples 1 evaluated 30
examples 1 evaluated 40
examples 1 evaluated 50
examples 1 evaluated 60
{'n': 60, 'top1': 38, 'top3': 54, 'abstain': 0, 'objects': 48, 'name': 34, 'joint': 12, 'proposed': 27, 'crop': 44, 'scenes': 12, 'scene_name': 4}
examples 4 evaluated 10
examples 4 evaluated 20
examples 4 evaluated 30
examples 4 evaluated 40
examples 4 evaluated 50
examples 4 evaluated 60
{'n': 60, 'top1': 41, 'top3': 54, 'abstain': 0, 'objects': 48, 'name': 38, 'joint': 11, 'proposed': 27, 'crop': 46, 'scenes': 12, 'scene_name': 3}
```

Genera el visor donde estén `blind.jsonl`, `scores.json` y `trials.jsonl`. Aquí usamos una copia idéntica en `review`. Abre el archivo HTML con las fotos en su ubicación original. En el visor, verde es la anotación, naranja la caja recuperada y azul las propuestas a ciegas.

```bash
python3 -B bench/visual_report.py reports/pixels-local/birds/review
```

```text
report 100 photos reports/pixels-local/birds/review/index.html
```

### Cargar los 40 ejemplos en la memoria de uso diario

Este paso es opcional y escribe en la memoria activa. Ya se ejecutó en este equipo. Solo incorpora filas `teach`. Si retiraste ejemplos de este conjunto, volver a importarlo puede reactivarlos con ID nuevo.

```bash
taskset -c 0-3 python3 -B bench/visual_eval.py seed
```

```text
{'TAUGHT': 40}
```

La ruta predeterminada es `~/.local/share/flowsight/visual/memory.sqlite` en Linux, respetando `XDG_DATA_HOME`. Para aislar distintos contextos, configura `FLOWSIGHT_VISUAL_DIR` en el servidor MCP. Elige un directorio privado fuera de repositorios. En POSIX se usan permisos 0700 para la carpeta y 0600 para el archivo. La base guarda vectores y metadatos sin fotos ni rutas de origen. Trata también esos datos como privados. La recuperación se realiza localmente y la aplicación cliente puede enviar el resultado textual a su proveedor.

| Salida | Interpretación |
|---|---|
| PROPOSALS | Zonas candidatas sin etiqueta. Compara con el objeto real. |
| HYPOTHESIS | Coincidencia tentativa. `same_image=true` revela una imagen repetida. |
| COUNTEREXAMPLE | Un negativo es suficientemente parecido para contradecir la hipótesis. |
| UNKNOWN | Evidencia insuficiente. No demuestra ausencia. |
| TAUGHT / REJECTED | Positivo o negativo incorporado. Conserva el ID. |
| DUPLICATE | El ejemplo ya estaba activo. |
| WITHDRAWN / NOT_FOUND | Se retiró el vector o el ID ya no está activo. |
| DENY | Comprueba confirmación, coordenadas, acceso, conflicto con una lección anterior o pesos del extractor. |

**Trampas.** La prueba tiene diez fotos por categoría, cuatro para memoria y seis para evaluación. Las ocho clases de objetos tienen cajas COCO. Montaña y playa usan coincidencia en al menos dos descripciones, con más de un tema posible por foto. Para objetos se usa la anotación de mayor área como recorte de referencia. El acierto de localización exige IoU de al menos 0,50 con alguna caja anotada de esa categoría. `joint` exige además el nombre correcto en la primera respuesta. El coseno no mide certeza. El umbral de 0,48 y el margen de 0,035 frente a negativos son heurísticos. Esta prueba no mide rechazo de categorías desconocidas ni demuestra una mejora general de localización.

## Atención aprendida

En ISyCode adjunta una fotografía y pide «Usa visual_recall con propose_only=true y locator=auto. Sin darte pistas, ¿qué cinco zonas revisarías? Luego consulta la memoria y compara con locator=baseline».

**Regla de oro.** Registra primero la predicción sin pistas. Mantén la foto de evaluación fuera del entrenamiento, incluso para corregir un fallo, hasta terminar la medición. La revisión de un maestro que ya vio una predicción se guarda por separado.

### Usar las correcciones en esta máquina

Cada `visual_teach` confirmado con caja de objeto añade una contribución al localizador. Al reunir ocho imágenes distintas se activa el ajuste. Los negativos de clase y los paisajes completos siguen en la memoria de reconocimiento. Un falso positivo de ave puede ser un gato, por eso no lo tratamos como fondo vacío. `visual_forget` retira también la contribución espacial y recalcula el ajuste en la misma transacción. El servidor anterior necesita reiniciarse si ya estaba abierto.

Las lecciones antiguas no contienen los píxeles para calcular el nuevo ajuste. Para migrarlas vuelve a presentar exactamente la misma imagen, etiqueta y caja. En esta instalación ya se hizo con los 40 ejemplos de COCO. La respuesta individual de cada ejemplo actualizado dice `attention_added=true`. El comando de carga resume las coincidencias de ID.

```bash
taskset -c 0-3 python3 -B bench/visual_eval.py seed
```

```text
{'DUPLICATE': 40}
```

| Opción o campo | Lectura |
|---|---|
| `locator=auto` | Usa la atención aprendida si hay suficientes fotos y el método anterior en caso contrario. |
| `locator=baseline` | Usa activaciones y contornos sin consultar el ajuste. |
| `locator=learned` | Exige suficientes ejemplos de objetos. Si faltan, devuelve DENY. |
| `locator=provided` | El agente entregó un recorte. No es una prueba de descubrimiento autónomo. |
| `spatial-ridge-1` y `training_images` | Versión del ajuste usado y número de fotos distintas que lo sustentan. |
| `similarity` y `rank_score` | Coseno y valor de ordenación. Al recuperar objetos nuevos se penalizan las zonas tardías con 0,03 por el logaritmo natural de uno más el índice de la propuesta, contado desde cero. |

A partir de la imagen se miden 40 rasgos en 3779 ventanas de diferentes escalas. Incluyen la activación de MobileNet, la geometría y las diferencias de color, contorno y textura entre el interior y el anillo de alrededor. Se ajusta una regresión regularizada al cuadrado del solapamiento con la caja confirmada. Las ventanas muy parecidas compiten por una de diez plazas. Los parámetros de MobileNet se mantienen fijos. La memoria guarda estadísticas numéricas por lección además del vector de reconocimiento. La herramienta que propone zonas solo usa el ajuste agregado. El umbral de ocho imágenes es una elección de este piloto.

### Reproducir la enseñanza con visión nativa

Ejecuta desde la raíz de FlowSight con el conjunto ya instalado. Estos pasos de red son opcionales. El primero envía ocho JPEG públicos de enseñanza a los dos modelos de Adaption mediante el transporte autorizado de ISyCode. Consume cuota. El segundo repite las respuestas vacías. La primera corrida usó un límite de 1400 tokens, ampliado después a 4096. Se muestran los registros de esa corrida. El código actual emplea el límite ampliado desde el principio. Usa rutas de salida libres al repetir.

Los siguientes comandos se ejecutaron desde la raíz del workspace ISyCo. Las variables apuntaban a `fs="$HOME/Development/ISyCo_Git/FlowSight"`, `ipy="$HOME/Development/ISyCo_Git/ISyCode/.venv/bin/python"` y `dst="$fs/.git/attention-v1"`. El directorio de evidencia debe existir. ISyCode comprueba los permisos de red y del proveedor. Ninguna herramienta MCP de memoria envía fotos por sí sola.

```bash
"$ipy" -B "$fs/bench/attention_teachers.py" --send-public-coco --out "$dst/native.jsonl"
```

```text
qwen4-35b-a3b 244592 received
qwen4-35b-a3b 145591 received
qwen4-35b-a3b 478862 received
qwen4-35b-a3b 547336 received
deepseek-v4.1-flash-1017 244592 unverified
qwen4-35b-a3b 561009 received
qwen4-35b-a3b 501523 received
qwen4-35b-a3b 113403 unverified
deepseek-v4.1-flash-1017 145591 unverified
qwen4-35b-a3b 535156 received
deepseek-v4.1-flash-1017 478862 received
deepseek-v4.1-flash-1017 547336 received
deepseek-v4.1-flash-1017 561009 received
deepseek-v4.1-flash-1017 501523 received
deepseek-v4.1-flash-1017 113403 unverified
deepseek-v4.1-flash-1017 535156 unverified
```

```bash
"$ipy" -B "$fs/bench/attention_teachers.py" --send-public-coco --retry-empty "$dst/native.jsonl" --out "$dst/retry.jsonl"
```

```text
qwen4-35b-a3b 113403 received
deepseek-v4.1-flash-1017 244592 received
deepseek-v4.1-flash-1017 145591 received
deepseek-v4.1-flash-1017 113403 received
deepseek-v4.1-flash-1017 535156 received
```

La auditoría opcional muestra la foto y las primeras cajas de FlowSight para dos casos de enseñanza. Solo acepta el registro original de propuestas a ciegas, verificado por hash. Esta respuesta no participa en el ajuste.

```bash
"$ipy" -B "$fs/bench/attention_teachers.py" --send-public-coco --review "$fs/reports/pixels-local/birds/run3/blind.jsonl" --out "$dst/review.jsonl"
```

```text
qwen4-35b-a3b 547336 received
deepseek-v4.1-flash-1017 547336 received
qwen4-35b-a3b 561009 received
deepseek-v4.1-flash-1017 561009 received
```

### Comparar métodos sin volver a usar la red

Vuelve a la raíz de FlowSight. El evaluador exige una carpeta de salida y una memoria nuevas. La prueba usa tres bases privadas aisladas. La base principal de evaluación tiene 32 objetos y ocho escenas. La de maestros recibe una caja media por acuerdo verificado y el control recibe las cajas originales de las mismas ocho fotos. Los modelos vieron la lista de clases posibles. El programa selecciona la etiqueta esperada a partir de COCO y exige que los dos modelos la hayan detectado, que las dos cajas coincidan entre sí y que ambas y su promedio coincidan con la referencia. El mínimo de IoU es 0,50. No se admite una respuesta de revisión como voto independiente.

```bash
taskset -c 0-3 python3 -B bench/attention_eval.py --out reports/pixels-local/birds/attention1 --memory "$HOME/.local/share/flowsight/attention-1220-1" .git/attention-v1/{native,retry}.jsonl
```

```text
Accepted 8
main learned {'n': 60, 'top1': 41, 'unknown': 0, 'objects': 48, 'name': 35, 'joint': 20, 'blind1': 11, 'blind5': 32, 'blind10': 33, 'scene_name': 6}
main baseline {'n': 60, 'top1': 41, 'unknown': 0, 'objects': 48, 'name': 38, 'joint': 11, 'blind1': 14, 'blind5': 24, 'blind10': 27, 'scene_name': 3}
teachers learned {'n': 48, 'top1': 35, 'unknown': 0, 'objects': 48, 'name': 35, 'joint': 15, 'blind1': 11, 'blind5': 25, 'blind10': 29}
control learned {'n': 48, 'top1': 34, 'unknown': 0, 'objects': 48, 'name': 34, 'joint': 15, 'blind1': 11, 'blind5': 27, 'blind10': 32}
```

```bash
python3 -B bench/attention_report.py reports/pixels-local/birds/attention1
```

```text
report 68 photos reports/pixels-local/birds/attention1/index.html
```

Abre el HTML junto a sus archivos originales. Verde indica anotación y naranja predicción. En las fotos de maestros puedes activar en azul la primera región de FlowSight. Las vistas de evaluación muestran las 60 fotos reservadas. En la vista con ocho lecciones se comparan solo las 48 de objetos.

**Trampas.** `blind1`, `blind5` y `blind10` cuentan fotos de objeto con una caja correcta entre las primeras propuestas. `name` exige el nombre en la primera recuperación. `joint` exige además la caja correcta. En este piloto la atención ganó en cinco y diez propuestas y en el acierto conjunto, pero perdió aciertos en la primera propuesta y en el nombre aislado del objeto. La recuperación cambia tanto la selección de ventanas como su prioridad. Los maestros se evaluaron sobre ocho fotos elegidas de clases conocidas. No se ha demostrado que dos modelos sin referencia puedan sustituir una corrección verificada. Los recibos se conservan como evidencia de ejecución local. El evaluador consume registros locales de confianza y no autentica por sí mismo un archivo aportado por terceros.

## Ciclo de una hora con dos maestros

```bash
systemctl --user is-active flowsight-20261220a flowsight-report-20261220a
```

**Regla de oro.** Mantén apartadas las 20 pruebas finales. Usa una ejecución y una memoria nuevas cada vez. Comprueba la fase del experimento antes de interpretar el resultado.

```text
active
active
```

Esta salida se obtuvo durante el aprendizaje. Abre `reports/pixels-local/hour-20261220a.html` en el navegador. Se actualiza cada 25 segundos. Elige un lote para ver las categorías. Los archivos de la ejecución están en la carpeta del mismo nombre sin extensión.

| Fase en `status.json` | Qué consultar |
|---|---|
| Entrenando o midiendo control | `informe.md` y el tablero muestran avances provisionales. |
| Evaluación final | Espera la comparación entre la memoria inicial y la que aprendió. |
| Finalizado | Lee la comparación en `informe.md`. Comprueba los archivos con el manifiesto `SHA256SUMS.txt` de la carpeta. |
| Interrumpido | Consulta el último evento en `events.jsonl` y el diario del servicio. Conserva la evidencia parcial. |

El proceso guarda `plan.json` con semilla, orden, modelos e identificadores. Los eventos encadenados guardan las anotaciones, SHA-256 de las fotos, predicciones, respuestas de los maestros y decisiones del MCP. Para reproducir una entrada, descarga el identificador desde la revisión registrada y comprueba su hash antes de usarla. Las respuestas externas pueden cambiar. Los JPEG nuevos se procesan en memoria y se liberan al cerrar el lote. El control se conserva en memoria durante la hora. Las fotos del piloto anterior permanecen intactas.

### Cómo leer las mediciones

Cada lote reúne diez fotos públicas. Qwen y DeepSeek reciben cada foto por separado con las clases posibles. FlowSight propone regiones sin conocer la etiqueta. Los maestros revisan después los resultados numéricos de FlowSight. Esa revisión queda registrada y no altera sus votos. El MCP solo recibe ejemplos positivos con acuerdo de los maestros y confirmación de COCO. Para objetos, las cajas deben alcanzar IoU de 0,50 entre sí y con la referencia, incluida la caja media frente a la referencia. Para playa y montaña se exigen dos descripciones de respaldo y el cuadro completo.

- **Acierto** divide nombres correctos entre fotos de la categoría objetivo. **Precisión** divide nombres correctos entre veces que FlowSight predijo esa categoría. Se puntúa un objetivo por foto aunque aparezcan varios objetos.
- **RAG** recupera ejemplos con diez ventanas fijas y el cuadro completo. **Atención 1 y 10** indican si la primera zona o alguna de las diez localizó el objeto. **Combinado** usa atención y recuperación. El acierto conjunto exige nombre y zona correctos en el primer resultado. Las escenas solo puntúan por nombre.
- **Control** compara las mismas ocho fotos de objetos y dos de paisajes después de cada lote. `batches.jsonl` separa cambios respecto al lote anterior y al inicio. Los tokens por mejora dividen el consumo declarado por los nuevos aciertos conjuntos menos los perdidos. Un guion indica consumo incompleto o mejora neta nula o negativa.
- **Prueba final** compara ambas memorias sobre otras 20 fotos abiertas al terminar la hora. El último lote puede quedar parcial y figurar solo en los eventos. El control es pequeño y se observa repetidamente. Usa la prueba final para estimar si el cambio se transfiere a fotos nuevas.

### Repetir en este equipo

Prepara MobileNet y el piloto de COCO con los comandos de descarga anteriores. En `reports/pixels-local/birds/` deben estar también `annotations.json` y `captions.json`, correspondientes a `instances_val2017.json` y `captions_val2017.json` de la [revisión de COCO usada](https://huggingface.co/datasets/merve/coco/tree/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations). El programa verifica sus hashes. ISyCode debe tener configurado Adaption. Cada ejecución envía fotografías públicas a dos modelos y consume tokens que pueden tener costo.

Estos son los lanzamientos desde la raíz de ISyCo. Para repetir, sustituye `20261220a` por un identificador alfanumérico nuevo en la variable `id`. Mantén la sesión activa, la máquina despierta y la conexión disponible. La ventana de aprendizaje comienza tras el control inicial y dura 3600 segundos. El servicio tiene un límite de 4500 segundos para incluir preparación y evaluación.

```bash
fs="$HOME/Development/ISyCo_Git/FlowSight"; isy="$HOME/Development/ISyCo_Git/ISyCode"
export PYTHONPATH="$fs/bench:$isy/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
set -eo pipefail
umask 077
id=20261220a
systemd-run --user --unit="flowsight-$id" --description="FlowSight COCO visual lesson hour $id" --property=WorkingDirectory="$PWD" --property=RuntimeMaxSec=4500 --property=TimeoutStopSec=20 --property=Nice=5 --property=UMask=0077 --property=MemoryMax=2400M --property=CPUQuota=300% --property=Restart=no --setenv="PYTHONPATH=$PYTHONPATH" --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OPENCV_FOR_THREADS_NUM=2 --setenv=OMP_NUM_THREADS=1 -- /usr/bin/taskset -c 0-3 /usr/bin/python3 -B -u "$fs/bench/visual_hour.py" --send-public-coco --run-id "$id"
systemd-run --user --unit="flowsight-report-$id" --description="FlowSight live metrics $id" -p WorkingDirectory="$fs" -p UMask=0077 -p Nice=10 -p RuntimeMaxSec=4500 -- /usr/bin/python3 -B bench/hour_report.py "reports/pixels-local/hour-$id" --watch
```

```text
Running as unit: flowsight-20261220a.service; invocation ID: 98f4269e254145538b9a8d2aed455a2c
Running as unit: flowsight-report-20261220a.service; invocation ID: eac611d638d34fc09b5f0f9878d8b368
```

Las dos bases SQLite quedan en `~/.local/share/flowsight/hour-20261220a/`. La carpeta `frozen` contiene las 40 lecciones iniciales y `learner` incorpora las nuevas. Para consultar la segunda desde un MCP independiente usa esa carpeta como `FLOWSIGHT_VISUAL_DIR`. La memoria diaria permanece separada. No se ajustan los pesos de los modelos.

## Selección de regiones y consolidación

```bash
FLOWSIGHT_VISUAL_DIR="$HOME/.local/share/flowsight/rank-1220/approved" python3 -B flowsight_mcp.py
```

**Regla de oro.** Evalúa una copia privada y conserva intacta la referencia. Para usar la selección automática apunta el cliente MCP a la carpeta aprobada. El servidor espera solicitudes por stdio. El arranque por sí solo no imprime un informe.

En `visual_recall` puedes probar `selector="context"` sin cambiar la memoria. Usa `selector="legacy"` para comparar. Con `selector="auto"` se requiere la aprobación guardada en esa copia. Si la memoria cambia al enseñar, rechazar o retirar una lección, pierde la aprobación y vuelve al método anterior hasta validar otra copia. La memoria de uso diario sigue en su directorio habitual.

La segunda etapa conserva la lista original de etiquetas y las propuestas ciegas. Solo revisa la ubicación del primer objeto con atención aprendida. Las escenas, las consultas a un recorte dado, las imágenes ya corregidas y `propose_only=true` quedan fuera de este ajuste. El modo `grid` sigue disponible como control.

- `rank_score` ordena las etiquetas. `similarity` corresponde al ejemplo de la caja devuelta.
- `selection.previous` y `selection.challenger` muestran la caja anterior y la que recibió la mejor puntuación en la segunda etapa. `changed` indica si cambió. La comparación considera semejanza con varios ejemplos, proporciones, solapamiento con otras propuestas, competencia con otras etiquetas, activación espacial y contraejemplos.
- Para cambiar de caja, la ventaja total debe superar 0,05 y la ventaja visual, descontando penalizaciones por falsos positivos, debe superar 0,01. Estos umbrales son experimentales. Una puntuación no equivale a una probabilidad.

### Preparar los dos grupos

Usa Linux y Python 3.12 con las dependencias del piloto, el extractor local, los archivos de anotaciones y una hora finalizada. Los siguientes comandos parten de la raíz del clon. Cambia los identificadores y las salidas para una nueva ejecución. Cada ruta de salida tiene que ser nueva.

```bash
python3 -B bench/selection_plan.py --hour reports/pixels-local/hour-20261220a --out reports/pixels-local/rank-1220/replay
```

```text
guard 30 0b0987afcd22c34088f7cc92c7830106f26c5ae44bc263f544f7591143cc059f
fresh 92 55f845b651a9fbaa73f303968964604318783e489df16a9be3c9bb8cb566f584
```

El control reúne las diez fotos de seguimiento y las veinte de la evaluación anterior. El grupo nuevo toma hasta diez fotos por categoría del resto de la misma revisión de COCO. Excluye los identificadores y hashes descargados por el piloto y la hora, incluido el lote incompleto. Repetir este plan con la misma hora reproduce la muestra. Una vez inspeccionada, úsala como control histórico en futuros ajustes.

### Comparar y exportar

```bash
priv="$HOME/.local/share/flowsight/rank-1220"
out=reports/pixels-local/rank-1220
taskset -c 3-6 python3 -B bench/selection_eval.py --memory "$priv/source" --control "$out/guard.json" --fresh "$out/fresh.json" --out "$out/run3" --promote-to "$priv/approved"
```

En esta ejecución `source` era una copia privada de la carpeta `learner` de la hora. Puedes pasar la ruta del propio `learner` a `--memory` si está cerrado. Los archivos de `replay` generados arriba son idénticos a `guard.json` y `fresh.json` del ejemplo. Sustituye sus rutas por `"$out/replay/guard.json"` y `"$out/replay/fresh.json"` al reproducirlo. Ajusta la afinidad de CPU según tu equipo. La última línea obtenida fue

```json
{"status": "APPROVED", "lost_ids": [], "new_joint_ids": [190676, 219283, 376284, 427055, 428867, 435205, 475223, 516316, 569030]}
```

El evaluador descarga imágenes públicas en lotes de hasta diez y compara dos servidores MCP locales sobre los mismos bytes. Comprueba los hashes, impide repetir imágenes decodificadas y excluye fotos de ambas memorias. Conserva las anotaciones y las dos respuestas en JSONL. Las fotografías se procesan en memoria. Para probar un lote de nuevas lecciones, añade `--reference` con la carpeta de la versión anterior y pasa la memoria candidata a `--memory`. Sin `--promote-to` solo mide.

| Estado | Interpretación |
|---|---|
| `APPROVED` | Ganó al menos un acierto conjunto y conservó los aciertos protegidos en ambos grupos. Exporta una copia nueva si se pidió. |
| `REJECTED` | Perdió al menos un nombre, un acierto conjunto o una localización entre las diez propuestas. Revisa los identificadores en `report.json`. |
| `UNCHANGED` | No perdió aciertos protegidos ni ganó aciertos conjuntos. No exporta. |

La comparación exige IoU de al menos 0,50 para contar una localización. Puede bajar el solapamiento sin cambiar el estado de acierto. La versión de prueba vio el control durante el desarrollo. Usa las cifras del grupo nuevo para evaluar la transferencia. El filtro no garantiza que una foto futura mejore.

## Selector experimental de las diez propuestas

```bash
python3 -B -m pytest -q tests/test_coverage.py tests/test_selection.py tests/test_visual_memory.py tests/test_attention_pilot.py
```

**Regla de oro** · Entrena en una copia privada nueva. Mantén la reserva fuera de los ajustes y conserva las dos predicciones de cada foto. El modo habitual `auto` sigue usando el localizador anterior.

La última línea de la prueba local del 20 de diciembre de 2026 fue

```text
23 passed in 4.82s
```

### Entrenar

El ejemplo parte del modelo MobileNet instalado y de una copia cerrada de la memoria aprobada en la sección anterior. En esta corrida, `mem` era una copia byte por byte de `rank-1220/approved`. El archivo `plan.json` es idéntico a [coverage_plan.json](coverage_plan.json). Para repetirlo desde cero usa esa ruta del repositorio en ambos comandos y elige directorios de salida nuevos. Los datos son anotaciones y hashes de COCO val2017, con fuentes y licencias individuales. Las fotos se descargan por separado en lotes de diez. La procedencia se describe en [los avisos de terceros](../THIRD_PARTY_NOTICES.md).

```bash
D="$HOME/.local/share/flowsight/selector-1220"
python3 -B bench/coverage_train.py --plan "$D/plan.json" --memory "$D/mem" --out "$D/replay"
```

Última línea obtenida

```text
2026-12-20T09:08:40+00:00 coverage-1 273 decaf977401787dd478f9484a5c4d98f383087f127a9f8bc8a181288e348d447
```

Los grupos de este plan son `train` (273 objetos), `dev` (135) y `fresh` (70). El campo histórico `split` de 80 fotos del piloto describe su uso en aquel experimento. Todas esas fotos son de entrenamiento aquí. El modelo aprende una estimación de ocupación en una cuadrícula de 14 × 14 y luego puntúa ventanas con predicciones obtenidas en cinco particiones. Cada foto se puntúa con un modelo de ocupación entrenado sin esa foto. Durante la inferencia el selector recibe activaciones y geometría, sin etiquetas ni cajas de referencia.

### Evaluar

La copia `experiment` de esta ejecución y la reproducción `replay` dieron el mismo SHA-256. Si acabas de ejecutar el entrenamiento, puedes usar `replay` como memoria en el comando siguiente.

```bash
python3 -B bench/coverage_eval.py --plan "$D/plan.json" --memory "$D/experiment" --out "$D/paired"
```

Últimas líneas obtenidas

```text
fresh before {'both': {'name': [58, 70], 'region': [29, 70], 'joint': [27, 70]}, 'attention': {'region': [13, 70], 'any10': [53, 70]}}
fresh after {'both': {'name': [58, 70], 'region': [30, 70], 'joint': [28, 70]}, 'attention': {'region': [13, 70], 'any10': [55, 70]}}
{'status': 'APPROVED', 'lost_ids': [], 'new_joint_ids': [64499, 91921, 198641, 491613]}
```

Dos servidores MCP leen la misma instantánea. El evaluador comprueba que las propuestas a ciegas coincidan con las usadas al recuperar ejemplos. Escribe `control.jsonl`, `fresh.jsonl` y `report.json`. Cada acierto de localización requiere IoU ≥ 0,50.

| Campo o estado | Interpretación |
|---|---|
| `any10` | Al menos una de las diez regiones cubre el objeto. |
| `name` | La primera etiqueta es correcta. |
| `joint` | La primera etiqueta y su caja son correctas. |
| `APPROVED` | Hay al menos una ganancia conjunta entre ambos paneles y ninguna pérdida en las tres métricas. La activación sigue siendo manual. |
| `REJECTED` | Al menos una foto perdió un acierto protegido. Consulta los identificadores en el informe. |
| `UNCHANGED` | Ninguna pérdida protegida ni ganancia conjunta. |

### Usar desde MCP y evitar confusiones

Para una sesión experimental configura `FLOWSIGHT_VISUAL_DIR` en el proceso del servidor con la ruta absoluta de la copia entrenada y llama a `visual_recall` con `locator="coverage"`. Con `propose_only=true` se reciben las regiones sin hipótesis de clase. El campo `coverage.changed` indica si sustituyó una región. Se conservan las ocho primeras y se puede cambiar una de las dos últimas. Si la más débil ocupa menos del 8 % del fotograma o la ventaja de puntuación no supera 0,10, conserva las diez. No se consultan referencias durante esta decisión.

Una corrección, rechazo o retirada que modifique la memoria invalida el ajuste de cobertura. Si falta el ajuste, el modo experimental devuelve un error. Usa `locator="learned"` para comparar con el control. Evita usar las 70 fotos de esta reserva para medir una versión que ya se haya ajustado con estos resultados. La reserva no incluye hidrantes y un acierto conjunto adicional no demuestra una mejora general.

## Elegir la caja final con Decision-2

```bash
python3 -B -m pytest -q tests/test_decision.py tests/test_coverage.py tests/test_visual_memory.py tests/test_selection.py
```

**Regla de oro** · Usa una copia de Coverage-1 y conserva el panel de reserva fuera del entrenamiento. Las dos consultas deben recibir las mismas diez propuestas y devolver las mismas etiquetas en el mismo orden.

La última línea de las pruebas locales del 20 de diciembre de 2026 fue

```text
26 passed in 3.05s
```

### Entrenar la elección final

Desde el repositorio, con MobileNet ya instalado y la copia privada de Coverage-1 del experimento anterior, ejecuté

```bash
P="$HOME/.local/share/flowsight/selector-1220"
D="$HOME/.local/share/flowsight/final-1220/v2"
OPENCV_FOR_THREADS_NUM=2 python3 -B bench/decision_train.py --plan bench/decision_guard_plan.json --memory "$P/experiment" --out "$D/replay"
```

Las últimas líneas fueron

```text
2026-12-20T16:01:50+00:00 train 135 usable 106
2026-12-20T16:01:50+00:00 decision-2 a3a060b854be5227e4e0bfdc0891b4ac9868d93b68fd9a0de7a6a96967f6a6b8
```

Para repetirlo, cambia `D` a una ubicación privada nueva fuera de Git. Puedes sustituir `$P/experiment` por la reproducción de Coverage-1. El [plan de la decisión final](decision_guard_plan.json) usa referencias de COCO val2017 y conserva los identificadores, fuentes y hashes. Las fotos se descargan por separado y se procesan en lotes de hasta diez.

El entrenamiento usa las 135 fotos de ajuste del selector anterior. Solo sirven las fotos con la primera etiqueta correcta y al menos dos cajas elegibles. Cada foto tiene el mismo peso. El ajuste aprende a comparar regiones dentro de cada foto usando ocupación, geometría, ejemplos vecinos, evidencia espacial de la clase y contraejemplos. Los pesos de MobileNet permanecen fijos.

### Comparar por MCP

En la prueba local se usó la carpeta `experiment`. La segunda ejecución del entrenamiento generó una copia idéntica en `replay`. El siguiente comando usa la copia reproducida en el paso anterior. Se abre un par de servidores por grupo para comparar contexto y decisión final sobre los mismos bytes.

```bash
python3 -B bench/decision_eval.py --plan bench/decision_guard_plan.json --memory "$D/replay" --out "$D/paired"
```

Últimas líneas de la corrida del 20 de diciembre de 2026

```text
fresh before {'both': {'name': [106, 209], 'region': [46, 209], 'joint': [44, 209]}, 'attention': {'region': [38, 209], 'any10': [86, 209]}}
fresh after {'both': {'name': [106, 209], 'region': [48, 209], 'joint': [46, 209]}, 'attention': {'region': [38, 209], 'any10': [86, 209]}}
REJECTED [77595, 155291, 186296, 211042, 375278, 389316, 567886] [333772]
```

El informe `paired/report.json` separa los cambios por foto, categoría y grupo. `new_joint_ids` y `lost_ids` agregan ambos grupos. Los ficheros `control.jsonl` y `fresh.jsonl` contienen las dos predicciones completas de cada foto.

| Estado | Qué hacer |
|---|---|
| `APPROVED` | Hubo una ganancia conjunta en reserva y ninguna pérdida protegida. Revisar antes de activar. |
| `UNCHANGED` | Conservar el selector anterior. |
| `NO_FRESH_GAIN` | Solo hubo avances sobre imágenes vistas durante el desarrollo. Conservar el selector anterior. |
| `REJECTED` | Se perdió un acierto protegido. Inspeccionar los identificadores y mantener el control. |

### Resultado y uso experimental

La primera versión, conservada en el commit `c712494` con [su plan](decision_plan.json), mejoró de 28 a 33 aciertos conjuntos sobre 70 imágenes de ajuste. En 78 fotos nuevas bajó de 38 a 36. Tras analizar las pérdidas de un avión y un elefante, Decision-2 conserva la caja de contexto si cualquiera de las dos cajas toca tres o más bordes. El [segundo plan](decision_guard_plan.json) agrupa las 148 imágenes anteriores como control. Los pesos aprendidos son los mismos y la regla se verificó con otra reserva.

| Panel de Decision-2 | Contexto | Decisión | Ganancias | Pérdidas |
|---|---:|---:|---:|---:|
| Control, 148 fotos | 66 | 70 | 4 | 0 |
| Reserva con filtro original, 92 fotos | 36 | 38 | 3 | 1 |
| Reserva con tamaños extremos, 117 fotos | 8 | 8 | 0 | 0 |

El campo `standard_count` marca el final de las 92 fotos con el filtro original, de las cuales 86 son gatos. Las otras 117 contienen objetos fuera del intervalo de tamaño original, con un mínimo de 14 píxeles por lado y del 0,2 % de la superficie del fotograma. La reserva ya se evaluó y debe excluirse de futuras reservas independientes. El caso COCO 333772 perdió precisión al pasar de IoU 0,633 a 0,485. Por ello Decision-2 sigue siendo experimental.

Para reproducir una consulta aislada, inicia el servidor MCP con `FLOWSIGHT_VISUAL_DIR` apuntando a la copia privada de Decision-2. En `visual_recall` usa una foto completa, `locator="coverage"` y `selector="decision"`. Para el control cambia únicamente el selector a `context`. El modo `auto` permanece sin cambios. No uses la instantánea de Decision-1 con el código de Decision-2. Una enseñanza, rechazo o retirada que cambie la memoria invalida ambos ajustes de localización y decisión.

La traza `selection` explica el resultado de contexto. La traza `decision` indica si se sustituyó esa caja y por qué. La ventaja mínima sobre el contexto es 0,07 y sobre el segundo candidato es 0,02. Se conserva la elección anterior cuando la caja original ocupa menos del 8 % del fotograma. Una caja que representa la foto completa no puede desplazarla. Los márgenes son puntuaciones relativas. La traza puede faltar en escenas, imágenes ya corregidas y consultas de propuestas ciegas.

## Explorar objetos pequeños con atención multiescala

```bash
python3 -B -m pytest -q tests/test_multiscale.py tests/test_coverage.py tests/test_decision.py tests/test_visual_memory.py tests/test_selection.py
```

**Regla de oro** · Para medir si encontró el objeto por su cuenta, entrega la foto completa sin etiqueta ni coordenadas, con `propose_only=true`. La comparación usa diez propuestas en ambos lados. Solo después se cotejan con las anotaciones.

Última línea de la prueba local

```text
32 passed in 1.97s
```

### Probar una foto en MCP

Inicia el servidor de este repositorio con `FLOWSIGHT_VISUAL_DIR` apuntando a una copia privada entrenada de Coverage-1. Usa en `visual_recall` los siguientes argumentos y sustituye la ruta por la de tu foto.

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","propose_only":true}
```

Para que también consulte la memoria, omite `propose_only` y agrega `"selector":"context"`. En la prueba con COCO 19042, al imprimir el estado de la primera consulta, su traza y la primera etiqueta de la segunda, obtuve

```text
PROPOSALS {'version': 'multiscale-1', 'crops': 6, 'slots': [10, 9, 8]} hidrante
```

Una de las diez regiones cubrió el ave con IoU 0,802. La elección final fue incorrecta. La lista `slots` numera desde uno las posiciones sustituidas. Las siete primeras se conservan. El algoritmo combina contornos a dos resoluciones y máximos locales de activación. Revisa hasta seis recortes con MobileNet, vuelve a medir los contornos y traslada las coordenadas al fotograma original. Puede abstenerse si predomina un objeto grande, no hay contraste suficiente o ninguna propuesta supera el umbral.

### Repetir la comparación

Desde la raíz de FlowSight, con la memoria privada de la sección de Coverage-1 y una carpeta de salida nueva, ejecuté

```bash
P="$HOME/.local/share/flowsight/selector-1220"
M="$HOME/.local/share/flowsight/multiscale-1220"
python3 -B bench/multiscale_eval.py --memory "$P/experiment" --out "$M/paired"
```

Últimas líneas del 20 de diciembre de 2026

```text
small {'both': {'name': [15, 108], 'region': [0, 108], 'joint': [0, 108]}, 'attention': {'region': [0, 108], 'any10': [0, 108]}} {'both': {'name': [16, 108], 'region': [8, 108], 'joint': [8, 108]}, 'attention': {'region': [0, 108], 'any10': [22, 108]}}
REJECTED [14007, 23230, 59386, 149222, 169076, 269314, 366141, 494913, 577182]
```

| Estado o campo | Cómo interpretarlo |
|---|---|
| `PROPOSALS` | Examina las coordenadas de `regions`. En modo ciego la lista de etiquetas queda vacía. |
| `any10` | Al menos una propuesta alcanza IoU de 0,50 con un objeto de la clase de referencia. |
| `joint` | La primera etiqueta y su región son correctas. |
| `REJECTED` | Al menos un acierto anterior se perdió. Consulta `changes` por métrica en `paired/report.json`. Mantén el modo habitual. |
| `EXPERIMENTAL` | Sin pérdidas en la comparación. Revisar las ganancias y el coste antes de generalizar. |

Sobre 108 controles pequeños, el zoom localizó 22 objetos que se escapaban a Coverage-1. De esos 22, acertó el nombre y la caja en siete relojes y un oso de peluche. Localizó cinco aves. En cuatro eligió otra etiqueta y en la quinta acertó el nombre pero eligió una caja incorrecta. En los otros 101 controles se mantuvieron los recuentos de localización y de acierto conjunto. En total se ganaron siete nombres y se perdieron nueve. Por eso el modo `auto` sigue intacto.

La [reserva independiente](multiscale_fresh.json) contiene 100 fotos de diez clases distintas a las enseñadas en esta prueba. Se pasó de cero a tres localizaciones. Solo se midió la atención ciega. Las 209 fotos del [ensayo anterior](decision_guard_plan.json) se reutilizaron como controles. Excluye todos estos identificadores y hashes de futuras reservas. Los JPEG se procesan en memoria y se conservan los registros por foto.

**Trampas** · Cambia `M` antes de repetir la corrida. Los resultados existentes están protegidos. Una modificación de las lecciones invalida Coverage-1. El selector experimental `decision` se entrenó con las regiones anteriores y requiere `locator="coverage"`. La mediana de tiempo por consulta ciega en esta corrida concurrente pasó de 119 a 237 ms. Diez regiones de salida pueden requerir varias evaluaciones internas.

## Relacionar embeddings de una misma corrección

```bash
python3 -B -m pytest -q tests/test_linked.py tests/test_visual_memory.py tests/test_multiscale.py tests/test_decision.py
```

**Regla de oro** · Solo enlaza vistas de objetos confirmados por una persona o por una anotación verificada. Conserva el identificador de la lección. Nunca enseñes al sistema su propia hipótesis.

Salida de las pruebas locales

```text
25 passed in 3.85s
```

### Enseñar una foto nueva por MCP

En `visual_teach` proporciona `image_path`, `label`, `box` en píxeles originales como `[x,y,ancho,alto]`, `confirmed=true`, `source` y `link_scales=true`. Se guardan vectores privados en SQLite. Una enseñanza positiva ya registrada puede incorporar las vistas si se repite con el mismo archivo, etiqueta y caja. La respuesta indica `linked-1`, versión del formato de almacenamiento.

Para la consulta usa `visual_recall` con `selector="linked"` y una foto distinta. Puedes indicar una caja para comparar un recorte concreto. En una foto completa solo se reconsideran propuestas que ocupen hasta el 2 % de la imagen. Usa `locator="multiscale"` cuando la copia tenga Coverage-1 vigente. Si acabas de agregar o retirar una lección, usa `locator="auto"` o una caja conocida mientras reconstruyes Coverage-1. La vinculación de una lección existente sin cambios de atención conserva Coverage-1.

Cada objeto tiene un vector de apariencia, la escena, un recorte con el doble de ancho y alto cuando cabe, una vista de 32 × 32, detalles relativos de cuatro cuadrantes y un mapa de bordes. La séptima señal es la diferencia normalizada entre el objeto y su entorno. Los cuadrantes representan activaciones locales y carecen de nombres anatómicos.

El sistema aprende a combinar las similitudes comparando pares de la misma clase y de clases distintas. En cada consulta calcula los pesos a partir de hasta 256 ejemplos activos, sin comparar una foto consigo misma. La recuperación usa todas las vistas vinculadas vigentes. Una foto solo aporta un voto por clase. Se necesitan al menos dos fotos de la clase y otra clase para contrastar. La evidencia combina hasta tres vecinos. La comparación conserva el veto de los contraejemplos.

Consulta `linked.neighbors` y usa sus identificadores con `visual_history`. El orden final es el de `hits`. Los campos `rank_score` y `similarity` siguen describiendo la etapa de apariencia. Los pesos de la comparación y el apoyo son medidas relativas, pueden superar uno. Si se retira una lección con `visual_forget`, sus vistas salen de la memoria activa en la misma transacción.

### Reconstruir los enlaces de la prueba

Desde la raíz del repositorio, con MobileNet instalado y la copia privada del ensayo Coverage-1, ejecuté

```bash
P="$HOME/.local/share/flowsight/selector-1220"
R="$HOME/.local/share/flowsight/linked-1220"
python3 -B bench/linked_train.py --memory "$P/experiment" --out "$R/experiment"
```

Últimas líneas de la corrida del 20 de diciembre de 2026

```text
2026-12-20T16:35:19+00:00 273 225
2026-12-20T16:35:19+00:00 linked-1 225 b0000937ec98ccc4b4e031036b06f9e9633954eabc509c9c718fa50050ef7849
```

El proceso coteja los hashes de las 273 imágenes del plan con la instantánea. Solo las 225 lecciones activas de objeto recibieron vistas. Usa una nueva carpeta privada para `R` en cada repetición. Esta reconstrucción está preparada para este plan y una lección de objeto por foto. Para tus imágenes usa la enseñanza MCP.

### Comparar las vistas con cajas conocidas

```bash
python3 -B bench/linked_folds.py --memory "$R/experiment" --out "$R/folds.json"
```

```text
{'object': 214, 'local': 213, 'linked': 213} of 225
1712712c9edc5470f2f9511099eee4157441d3282c7c5cfa02bb43443e1e4c5c
```

Cada una de las cinco particiones deja fuera las fotos que va a clasificar. Las tres variantes usan el mismo voto de tres vecinos por clase. `object` utiliza la apariencia del recorte, `local` agrega baja resolución, cuadrantes y bordes, y `linked` agrega entorno, escena y contraste. Esta prueba aislada proporciona la caja correcta.

### Evaluar la selección en fotos completas

```bash
python3 -B bench/linked_eval.py --memory "$R/experiment" --out "$R/guard"
```

Última línea de la ejecución

```text
REJECTED [60363, 508602]
```

| Señal | Qué significa y qué hacer |
|---|---|
| `TAUGHT` o `DUPLICATE` con `linked` | Las vistas quedaron vinculadas. Conserva el ID. |
| `need_pairs` o `need_support` | Faltan comparaciones entre clases o fotos distintas que respalden al candidato. Conserva el resultado original. |
| `no_eligible_crop` | No hay región o candidato apto para reconsiderar. |
| `same_image` | Se respeta la corrección previa. Usa otra foto para medir generalización. |
| `weak_agreement` | El apoyo fue menor a 0,85 o el margen menor a 0,12. Mantén la hipótesis anterior. |
| `weaker_same_class_crop` | El detalle pierde más de 0,02 de similitud respecto de la caja con esa misma etiqueta. Se conserva la caja anterior. |
| `confirmed` | Las vistas coinciden con la primera hipótesis. Sigue pendiente la confirmación humana. |
| `agreement` | La hipótesis cambió. Revisa las fotos de apoyo antes de aceptarla. |
| `REJECTED` | Hubo pérdidas de nombres o aciertos conjuntos. Inspecciona los ID del informe y mantén `auto`. |
| `EXPERIMENTAL` | Sin pérdidas en el panel. La prueba nunca cambia el modo habitual. |

El ensayo compara `selector="context"` y `selector="linked"` sobre las mismas diez propuestas multiescala. En el primer ensayo se perdieron dos cajas correctas al elegir un detalle del mismo objeto. El segundo ensayo conserva el formato de vistas `linked-1` y aplica la política `linked-2` con la protección de similitud. Los 209 controles se usaron durante el desarrollo. Las 148 fotos adicionales proceden de otros ensayos de FlowSight y no se usaron para escoger esa protección.

| Panel | Nombre y caja con contexto | Nombre y caja con enlaces |
|---|---:|---:|
| 108 objetos pequeños | 8 | 15 |
| 9 grandes | 8 | 8 |
| 92 habituales | 36 | 36 |
| 148 controles adicionales | 62 | 61 |

**Trampas** · Una escena parecida puede respaldar una etiqueta equivocada. El sistema perdió el ave 508602 y el reloj 60363. Mantén el selector experimental separado de la memoria diaria. Si un agente usa otra instalación de FlowSight, comprueba que el esquema MCP incluya `link_scales` y `selector="linked"`. En diferentes procesos las huellas de los vectores pueden variar por redondeos numéricos. Para reproducir las pruebas comprueba la identidad de las fotos y compara las predicciones.

## Relacionar partes del objeto y separar el fondo

```bash
python3 -B -m pytest -q tests/test_parts_reserve.py tests/test_parts.py tests/test_linked.py tests/test_multiscale.py tests/test_visual_memory.py
```

**Regla de oro** · Enseña solo el área de una instancia confirmada. No rellenes una máscara adivinando qué hay detrás de una rama. En la evaluación ciega entrega únicamente la foto completa.

Salida local del 20 de diciembre de 2026

```text
35 passed in 2.60s
```

Los ejemplos MCP y los 357 controles corresponden a Parts-1. Desde `a986f45`, el selector informa `parts-2` y lee los mismos mapas `parts-1`. La política nueva se evaluó por separado.

### Enseñar un objeto por MCP

En `visual_teach`, la opción `part_mask` activa también `link_scales`. Usa 49 enteros de 0 a 100 en orden de lectura. Imagina la caja dividida en siete filas y siete columnas. Cada número indica qué porcentaje de la celda cubre el objeto visible. Una celda debe tener al menos un 50 % de ocupación. Si solo conoces la caja, omite la máscara y usa la enseñanza anterior.

Ejemplo verificado de la primera lección en una copia vacía. La ruta corresponde al conjunto de prueba local.

```json
{
  "image_path": "reports/pixels-local/birds/000000561009.jpg",
  "label": "ave",
  "box": [241, 154, 159, 269],
  "source": "coco val2017 561009",
  "confirmed": true,
  "part_mask": [
     0,   0,  34,  84,  81,  27,  0,
     0,  47,  97, 100, 100,  99, 44,
    41, 100, 100, 100, 100, 100, 84,
    72, 100, 100, 100, 100, 100, 94,
    92, 100, 100, 100, 100, 100, 69,
    82, 100, 100, 100, 100, 100, 27,
    65,  95,  96,  98, 100,  84,  0
  ]
}
```

Cada corrección conserva el mapa de activaciones cuantizado, los porcentajes y el ID de la lección. El formato se identifica como `parts-1`. Repetir una lección con una máscara actualiza su mapa. Al retirar esa lección, `visual_forget` retira también sus vistas y su mapa. Para la prueba por MCP utilicé tres aves y tres gatos en una memoria privada. La última línea muestra la respuesta para una imagen ya corregida.

```text
561009 1 ave max_abs 0.0
501523 2 gato max_abs 0.0
126107 3 ave max_abs 0.0
309452 4 ave max_abs 0.0
286708 5 gato max_abs 0.0
277584 6 gato max_abs 0.0
{'version': 'parts-1', 'reason': 'same_image', 'changed': False}
```

### Consultar una fotografía diferente

En `visual_recall`, usa `selector="parts"`. Puedes pasar una caja concreta o usar `locator="multiscale"` sobre la foto entera si tienes Coverage-1 vigente. El modo `propose_only=true` mantiene la búsqueda ciega. Las propuestas nunca reciben la máscara de la respuesta. El selector compara las hipótesis de Linked-2 y contexto, y respeta los filtros de ejemplos negativos.

El mapa de consulta se compara con hasta nueve zonas relativas de una plantilla 3 × 3. Se usan como máximo 256 fotos distintas con máscara, de las más recientes a las más antiguas. Se necesitan tres fotos por clase y dos clases para contrastar. Los enlaces aprenden frecuencia de coincidencia, desplazamiento y variación. Se admite reflexión horizontal y pueden quedar zonas sin pareja. Las zonas describen patrones locales de MobileNet. Para afirmar que una zona corresponde a una parte anatómica se necesitarían anotaciones específicas.

| Campo de `parts` | Interpretación |
|---|---|
| `proposal` y `incumbent` | Evidencia para el recorte candidato y para el anterior si existe. |
| `nodes` | Cada fila contiene la zona de plantilla de 0 a 8, celda de consulta de 0 a 48 y afinidad. Ambos índices empiezan arriba a la izquierda. |
| `edges` | Zona inicial, zona final, frecuencia de aparición conjunta y acuerdo del desplazamiento. |
| `missing` | Zonas sin pareja. Pueden faltar por oclusión, baja resolución o un error. |
| `foreground` | Valores positivos favorecen objeto y negativos favorecen fondo. Son puntuaciones relativas. |
| `no_candidate`, `need_examples`, `same_image`, `abstain` | Se conserva el resultado de Linked-2. |
| `protect_object` o `contradiction` | Se recupera la hipótesis anterior a Linked-2. Revisar ambas cajas. |
| `corroborated` | El grafo respalda una propuesta débil de Linked-2. Revisar la identificación antes de enseñarla. |

### Reconstruir y evaluar

Desde la raíz del repositorio se necesita la instantánea de Linked-2, MobileNet y el archivo verificado `reports/pixels-local/birds/annotations.json`. Usa para `T` un directorio privado nuevo fuera de Git. Los comandos no sustituyen una corrida anterior.

```bash
R="$HOME/.local/share/flowsight/linked-1220"
T="$HOME/.local/share/flowsight/parts-1220"  # Ruta histórica. Elige una nueva para repetir.
python3 -B bench/parts_train.py --memory "$R/experiment" --out "$T/experiment"
```

Últimas líneas de la reconstrucción local

```text
2026-12-20T17:09:37+00:00 273 225
2026-12-20T17:09:38+00:00 parts-1 225 4244ebad5ae1424cc6eedc6a85c01e6212789fe0e2abb65484804e8607fd4ad2
```

Prueba por cinco particiones de recortes confirmados. En `missing` se quitan tres columnas después de calcular las activaciones. En `shuffled` se altera la posición de las celdas. Se compara la apariencia de los nodos con el resultado que incorpora sus enlaces.

```bash
python3 -B bench/parts_folds.py --memory "$T/experiment" --out "$T/folds.json"
```

```text
225 {'intact': {'appearance': 214, 'prediction': 213, 'coherence': 0.19781}, 'missing': {'appearance': 215, 'prediction': 212, 'coherence': 0.19326}, 'shuffled': {'appearance': 214, 'prediction': 213, 'coherence': 0.07646}, 'foreground': [4611, 6136], 'background': [3155, 4889]}
e0c01e286181fdbcd4bd2c035b09ed0eba055cca5bcafd4c25e10dc97c29aeec
```

Comparación por MCP sobre los 357 controles reutilizados

```bash
python3 -B bench/linked_eval.py --parts --memory "$T/experiment" --out "$T/paired"
```

Última línea del informe

```text
REJECTED [94157, 395801, 425925]
```

`REJECTED` indica pérdida de un acierto de nombre o conjunto. `EXPERIMENTAL` indica que no hubo pérdidas protegidas en ese panel. Ninguna de las dos respuestas cambia el modo habitual. Linked-2 y Parts-1 terminaron con 120 aciertos conjuntos cada uno. Se recuperaron el ave 508602 y el reloj 60363. Se perdieron los relojes 94157 y 395801, además del nombre correcto en 425925. Consulta `paired/report.json` y las trazas por foto antes de decidir.

### Evaluar en fotos nuevas y tapar parte del objeto

Usamos dos paneles de COCO train2017 solo para evaluar. Cada panel incluye 100 fotos de ocho categorías, con 12 o 13 fotos por categoría. El plan se guarda antes de predecir. Se excluyen los identificadores de val2017 y se verifican las huellas de los píxeles frente a las lecciones y al ajuste de atención. La segunda corrida excluye también la primera por ID y huella. El preentrenamiento de MobileNet queda fuera de esta comprobación.

Se necesita PyArrow para leer el fragmento Parquet. Se probó con PyArrow 26.0.1 en una carpeta privada. En las corridas originales, `$T/path.txt` apuntaba a una copia temporal en RAM, verificada por SHA-256. Para repetir en Linux, omite `--source` y su argumento para descargar el fragmento de unos 485 MB o usa una copia local del mismo archivo. Todas las salidas requieren directorios nuevos.

Primera reserva con `c761165` y política Parts-1

```bash
export PYTHONPATH="$T/lib:$PYTHONPATH"
python3 -B bench/parts_reserve.py --memory "$T/experiment" --source "$(cat "$T/path.txt")" --out "$T/reserve"
```

```text
context {'both': {'name': [57, 100], 'region': [25, 100], 'joint': [23, 100]}, 'attention': {'region': [14, 100], 'any10': [49, 100]}}
linked {'both': {'name': [60, 100], 'region': [26, 100], 'joint': [24, 100]}, 'attention': {'region': [14, 100], 'any10': [49, 100]}}
parts {'both': {'name': [59, 100], 'region': [25, 100], 'joint': [23, 100]}, 'attention': {'region': [14, 100], 'any10': [49, 100]}}
{'intact_graph': 89, 'intact_appearance': 89, 'covered_graph': 83, 'covered_appearance': 83}
```

En COCO 384, Parts-1 sustituyó un reloj correcto por un gato. Ahora, si ambos recortes respaldan sus respectivas etiquetas, la hipótesis previa debe superar el margen de la propuesta de Linked-2 para desplazarla. Se comprobó la reparación por MCP en esa misma fotografía. Desde ese momento, la primera reserva cuenta como desarrollo.

```text
384 parts-2 abstain reloj [206, 276, 29, 30]
```

Segunda reserva con `a986f45` y política Parts-2

```bash
python3 -B bench/parts_reserve.py --memory "$T/experiment" --source "$(cat "$T/path.txt")" --exclude "$T/reserve/fresh.jsonl" --out "$T/reserve2"
```

```text
context {'both': {'name': [76, 100], 'region': [43, 100], 'joint': [41, 100]}, 'attention': {'region': [20, 100], 'any10': [73, 100]}}
linked {'both': {'name': [77, 100], 'region': [41, 100], 'joint': [39, 100]}, 'attention': {'region': [20, 100], 'any10': [73, 100]}}
parts {'both': {'name': [78, 100], 'region': [42, 100], 'joint': [40, 100]}, 'attention': {'region': [20, 100], 'any10': [73, 100]}}
{'intact_graph': 92, 'intact_appearance': 91, 'covered_graph': 89, 'covered_appearance': 89}
```

**Cómo leerlo** · En la foto completa, `joint` exige etiqueta correcta y una caja con IoU de al menos 0.50. La columna `any10` comprueba si alguna de las diez propuestas alcanzó esa superposición antes de elegir. En la segunda reserva, 27 fotos carecían de una caja válida entre las diez. En otras 33 existía una caja válida y Parts-2 falló al elegir o identificar. Recuperó el reloj 3314. El ave 9695 siguió mal identificada.

Por separado, se entregó el recorte anotado y se cubrió su tercio izquierdo con gris antes de extraer las activaciones. Los aciertos con y sin enlaces empataron bajo esta oclusión en ambos paneles. Un solo acierto adicional frente a Linked-2 en la segunda reserva no demuestra una mejora general. Mantén `selector="parts"` como experimento. Guarda `plan.json`, `fresh.jsonl` y `report.json` de cada corrida. Excluye ambos paneles en experimentos futuros mediante un archivo combinado de sus filas JSONL.

## Segunda mirada guiada por la memoria de partes

```bash
python3 -B -m pytest -q tests/test_guided.py tests/test_parts.py tests/test_linked.py tests/test_visual_memory.py
```

**Regla de oro** · Entrega únicamente la foto completa. La segunda mirada conserva la clase predicha por Parts-2 y solo puede sustituir su caja por otra propuesta admisible de esa misma clase. La evaluación consulta la anotación después de decidir.

Salida local del 20 de diciembre de 2026

```text
31 passed in 2.35s
```

### Probarlo en MCP

En una instancia que apunte a una copia privada con el ajuste de atención, las vistas enlazadas y las máscaras de Parts-2, llama a `visual_recall` con `locator="multiscale"` y `selector="guided"`. Usa `selector="parts"` para comparar con la decisión anterior. El selector automático sigue igual. Para obtener exclusivamente las propuestas, usa `propose_only=true`.

El campo `guided` contiene la decisión. Los índices `previous`, `chosen` e `index` empiezan en cero dentro de `regions`. En el visor se numeran de 1 a 10. Los valores de `rank_score` ordenan las etiquetas y se mantienen fijos. La similitud y el identificador de la lección corresponden al recorte elegido.

| Motivo | Qué ocurrió |
|---|---|
| `replace` | Cambió la caja. Comprueba el resultado antes de enseñar una corrección. |
| `keep`, `tie` | Se mantuvo la caja por puntuación, margen insuficiente o casi empate. |
| `weak`, `unconfirmed` | La alternativa carecía de suficiente apoyo de partes o de confirmación en ambos mapas. |
| `same_image` | Se respetó una corrección sobre la misma imagen. |
| `no_object`, `outside`, `need_examples` | Falta un objeto, la decisión inicial queda fuera de las propuestas o faltan ejemplos de la clase. |

**Lectura de las puntuaciones** · La señal global mide la coincidencia de la caja con las activaciones de la fotografía orientadas por la plantilla de clase. La señal local compara sus partes con las del recorte. Se reutilizan las activaciones de MobileNet calculadas en la primera pasada. La decisión combina media similitud, coincidencia global y apariencia local ponderada por la coherencia de los enlaces. La versión `guided-2` exige una ventaja total mayor que 0.15, una separación mayor que 0.01 del segundo lugar, cuatro nodos como mínimo, apariencia de al menos 0.10 y aumentos mínimos de 0.08 en atención y 0.03 en apariencia. Estos valores se eligieron sobre controles de desarrollo con predominio de gatos.

### Repetir la evaluación en Linux

Usa la carpeta privada de Parts-2 como `T` y una carpeta nueva como `D`. Se requieren los dos archivos `fresh.jsonl`, sus informes, la copia `experiment/memory.sqlite`, las anotaciones verificadas de val2017, el modelo y PyArrow. En esta corrida `$D/path.txt` contenía la ruta del fragmento Parquet verificado en RAM. Para repetir, sustituye el argumento de `--source` por una copia del mismo archivo o quita esa opción y su valor para descargarlo. `--viewer` conserva vistas WebP privadas junto a los resultados. Omítelo si solo necesitas las mediciones.

```bash
python3 -B bench/guided_eval.py --prior "$T" --source "$(cat "$D/path.txt")" --out "$D/panels" --viewer --workers 3
```

Última línea de cada panel, primero las reservas conocidas y al final la nueva

```text
reserve 24 {'joint': 25, 'mean_iou': 0.4466, 'swaps': 3, 'gain': [974], 'loss': [], 'delta_pp_bootstrap95': [0.0, 3.0]}
reserve2 40 {'joint': 44, 'mean_iou': 0.506, 'swaps': 8, 'gain': [5437, 5755, 8320, 10867], 'loss': [], 'delta_pp_bootstrap95': [1.0, 8.0]}
fresh 30 {'joint': 31, 'mean_iou': 0.4431, 'swaps': 9, 'gain': [8066], 'loss': [], 'delta_pp_bootstrap95': [0.0, 3.0]}
```

Los conjuntos se comparan dentro de cada panel. En el diagnóstico se recuperaron 4 de las 24 oportunidades de localizar un objeto ya identificado y se conservaron los 40 aciertos previos. En el panel nuevo se recuperó 1 y se conservaron los 30 anteriores. Los controles sin enlaces y con posiciones barajadas obtuvieron 29 y 30 aciertos en ese último panel. El intervalo bootstrap de 95 % para la diferencia de Guided-2 frente a Parts-2 en las fotos nuevas abarca de 0 a 3 puntos porcentuales. La generalización sigue pendiente.

### Inspeccionar fotos y decisiones

```bash
python3 -B bench/guided_view.py "$D/panels"
```

Salida local, incluidos dos ejemplos históricos adicionales en `examples/raw.jsonl` y sus vistas previas

```text
302 casos
```

Abre `$D/panels/visor.html` en un navegador. Mantén el HTML junto a las subcarpetas del experimento. Una reproducción con los tres paneles genera 300 casos. Alterna Parts-2 y Guiada, pulsa una propuesta y después un nodo. «Proyectar grafo» superpone el mapa a la fotografía. «Revelar anotación» muestra las referencias y la IoU. Los filtros de visualización no recalculan la inferencia.

**Trampas** · Una caja nueva puede seguir siendo errónea. En COCO 5694 la superposición bajó de 0.437 a 0.276. Ninguna de las dos alcanzó 0.50. Consulta `scores.json` para detectar estos retrocesos. El panel llamado `fresh` ya está visto tras esta corrida. Excluye sus IDs y sus huellas para una futura validación. No publiques las previsualizaciones privadas junto al código.

## Atención recurrente para buscar regiones nuevas

```bash
python3 -B -m pytest -q tests/test_recurrent.py tests/test_guided.py tests/test_multiscale.py tests/test_parts.py
```

**Regla de oro** · Envía la foto completa sin etiqueta ni recorte. Guarda por separado la cobertura de las diez propuestas iniciales, la cobertura ampliada y el acierto final de clase y caja. Una caja útil puede quedar sin elegir.

Salida local del 20 de diciembre de 2026

```text
28 passed in 1.74s
```

### Probar por MCP

En una instancia con la memoria privada preparada para Guided-2, llama a `visual_recall` con `locator="multiscale"` y `selector="recurrent"`. Usa `selector="guided"` para volver al comportamiento anterior. El selector predeterminado conserva su política.

La búsqueda inicial se guarda en `regions`. La nueva pasada identifica hasta dos máximos separados y vuelve a calcular activaciones sobre los recortes a 448 × 448. Combina la plantilla de la clase predicha con el mapa que estima la presencia de objetos. Agrupa celdas vecinas a varios umbrales y convierte los extremos de cada caja a coordenadas de la foto. Sin una plantilla utilizable, todavía puede explorar con la señal general. La búsqueda termina después de esta pasada.

| Campo | Cómo leerlo |
|---|---|
| `regions` | Lista inicial, independiente de la hipótesis. Con `propose_only=true` termina aquí. |
| `recurrent.frames` | Hasta dos recortes en coordenadas originales. Cada caja usa x, y, ancho y alto en píxeles. |
| `recurrent.proposals` | Hasta seis alternativas adicionales. La escala 0 corresponde a la foto entera y las escalas 1 y 2 a los recortes. |
| `recurrent.candidates` | Cajas que pasaron los filtros de similitud y ejemplos negativos. El índice empieza en cero dentro de las propuestas adicionales. |
| `recurrent.chosen` | Índice de la sustitución si se produjo. El primer resultado puede quedar fuera de las diez regiones iniciales. |
| `replace` | Se conservó la etiqueta y cambió la caja. Comprueba el resultado antes de enseñarlo. |
| `protected`, `tie`, `keep`, `veto` | Se conserva la caja por respaldo previo, empate, mejora insuficiente o falta de candidatos admisibles. |
| `no_object`, `outside`, `same_image`, `small_image`, `no_proposals` | No hay una comparación válida. Consulta los datos de la primera búsqueda. |

### Repetir la comparación

Usa `T` para la carpeta privada de Parts-2 con su subcarpeta `experiment`, `G` para la corrida de Guided-2 con sus tres paneles originales y `D` para una carpeta privada nueva. Se requieren el modelo, las anotaciones de val2017 y acceso a las fotos COCO train2017. El plan `$D/new_plan.json` de esta corrida está incluido como `bench/recurrent_plan.json`. Para reproducirlo sustituye la ruta del argumento `--plan` por esa copia. El plan se obtuvo del fragmento 1 de [COCO en Hugging Face](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d/data). Las imágenes se solicitan al almacén de [COCO](https://cocodataset.org/) según su ID. La opción `--previews` guarda copias WebP para el visor local.

```bash
for panel in fresh new reserve2; do
  python3 -B bench/recurrent_eval.py --prior "$T" --history "$G" --plan "$D/new_plan.json" --panel "$panel" --out "$D/$panel" --previews --workers 3
done
```

Última línea de cada evaluación. En orden aparecen el panel, la cobertura inicial y ampliada, los aciertos iniciales y finales, los ID ganados y los perdidos.

```text
fresh 63 82 31 34 [5259, 7498, 9262, 10077, 11948] [8066, 8549]
new 58 68 37 37 [15599] [14940]
reserve2 73 84 44 45 [1505, 2931, 4157, 6599] [977, 1311, 1350]
```

En este ensayo, `fresh` es el panel histórico con 37 fotos sin caja adecuada. `new` fue la reserva inédita de 100 fotos. Para comparar el efecto del acercamiento con el mismo número de propuestas, consulta `matched_global` y `matched_zoom` en cada `report.json`. Las dos opciones se truncan por foto al número de alternativas disponibles en ambas. En la reserva nueva dieron 66 y 67 respectivamente. La salida completa llegó a 68 con todas las alternativas, frente a 58 con las diez iniciales.

### Inspeccionar las alternativas

```bash
python3 -B bench/recurrent_view.py "$D"
```

```text
300 casos
```

Abre `$D/atencion.html` manteniendo las carpetas contiguas. Filtra por «Región válida nueva sin acierto», selecciona la foto y revela la anotación. Pulsa cualquier miniatura para comparar su ubicación. «Ver acercamiento» muestra el recorte de origen cuando la propuesta procede de un zoom.

**Trampas** · Una búsqueda más amplia puede empeorar el resultado elegido. En el panel nuevo se ganó el elefante 15599 y se perdió el gato 14940. El modo recurrente es experimental. El selector por omisión sigue igual. Conserva los archivos `plan.json`, `raw.jsonl` y `report.json` fuera del repositorio y excluye los cuatro paneles usados de las futuras reservas. Cada ejecución requiere un directorio de salida nuevo.

## Elegir una caja y verificar una hipótesis

En `visual_recall`, usa una fotografía completa con `locator="multiscale"` y `selector="hypotheses"`. Necesitas la memoria multiescala con ejemplos por partes de la sección anterior. El modo habitual sigue siendo `auto`. Para una consulta sin etiqueta ni recorte, un ejemplo de argumentos es

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","selector":"hypotheses"}
```

Lee `hits[0]` como propuesta y `hypotheses.verification` como estado. La propuesta sigue pendiente incluso si gana por mucho. El selector compara solamente cajas admitidas por los filtros de similitud y contraejemplos de la clase ganadora. Mantiene la etiqueta y su orden. `propose_only=true` sigue devolviendo solo las regiones iniciales.

| Campo o motivo | Interpretación |
|---|---|
| `incumbent`, `challenger`, `chosen` | Índices dentro de `hypotheses.candidates`. Cada fila remite por `stage` e `index` a `regions` para guided o a `recurrent.proposals` para recurrent. |
| `keep`, `tie` | Coincidencia o diferencia de hasta 0,05 entre los dos primeros candidatos. |
| `no_contest`, `outside` | No hay suficientes cajas admisibles o falta la elegida inicialmente. Se conserva la salida anterior. |
| `insufficient_gain`, `replace` | La calibración histórica aconseja conservar o cambiar. Los logits sirven para ordenar. La ganancia estimada mide aciertos netos por caso en esa celda, sin garantía individual. |

El codificador agrupa las cajas de cada foto, usa 22 características y 12 unidades ocultas. En desarrollo se probaron diferentes regularizaciones y márgenes. La versión congelada agrupa los desacuerdos según la ventaja del codificador frente a la caja anterior (cortes en 0,5 y 1) y si subió la activación. Cada foto aporta como máximo una observación fuera de su pliegue. Se cambia con al menos 12 casos y (ganados − perdidos) / (casos + 2) superior a 0,05. Se eligieron las reglas viendo datos históricos. Recalibra antes de extrapolar a otras memorias o clases.

### Repetir el ensayo con los archivos privados

Desde la raíz de FlowSight, con los paneles históricos y planes COCO conservados, prepara una carpeta de salida nueva. El primer comando de Python recalcula los pesos con SciPy. El archivo de pesos que usa MCP permanece intacto. Los dos siguientes comandos descargan JPEG en memoria, comparan los selectores y guardan miniaturas WebP locales. Las anotaciones intervienen en la puntuación después de predecir.

```bash
umask 077
S="$HOME/.local/share/flowsight"
T="$S/parts-1220"
G="$S/guided-1220"
R="$S/recurrent-1220"
E="$S/encoder-1220"
D="$S/hypotheses-1220"
export PYTHONPATH="$T/lib:$PWD/bench:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
mkdir "$D"
python3 -B bench/box_train.py "$R" "$D/retrained.json"
cmp flowsight_box_encoder.json "$D/retrained.json"
python3 -B bench/hypotheses_eval.py --prior "$T" --history "$G" --recurrent "$R" --plan "$E/plan2.json" --out "$D/2" --workers 3 --previews
python3 -B bench/hypotheses_eval.py --prior "$T" --history "$G" --recurrent "$R" --plan "$E/plan3.json" --out "$D/complete3" --workers 3 --previews --exclude "$D/2"
python3 -B bench/visual_quorum.py "$D/2" "$D/complete3" --out "$D/receipts.jsonl"
python3 -B bench/hypotheses_view.py "$D/2" "$D/complete3" --out "$D/decisiones.html" --native "$D/vista.json" > "$D/stats.json"
```

Cambia `D` al repetir y omite `--native "$D/vista.json"` si no dispones de una segunda lectura. El archivo opcional asocia cada ID de foto con una lista de etiqueta, cajas enteras [x, y, ancho, alto] y nota. Abre el HTML sin conexión y activa las capas. Puedes añadir `#43610` a la URL local para inspeccionar el pájaro entre ramas.

**Verificación por procedencia.** La función local `adjudicate` recibe un registro confiable separado de las observaciones. Vincula cada revisión al hash de los píxeles, la etiqueta, la caja exacta y la regla IoU. Dos métodos con procedencias declaradas disjuntas permiten `CORROBORATED`. Una oposición explícita produce `CONFLICT` incluso con mayoría favorable. Una sola fuente o una copia dejan `PENDING`. El comando de auditoría solo usa COCO y simula un segundo lector de esa misma fuente. Una anotación ausente jamás implica un rechazo. Estas pruebas no escriben lecciones. La independencia real y las copias ocultas requieren auditoría externa.

### Resultado del 20 de diciembre de 2026

| Selector sobre las mismas 200 fotos | Cambios de caja | Ganados | Perdidos | Clase correcta e IoU ≥ 0,50 |
|---|---:|---:|---:|---:|
| Recurrent-3 | 0 | 0 | 0 | 58 |
| Codificador sin calibración, con desempate | 105 | 16 | 13 | 61 |
| Hipótesis con calibración | 16 | 4 | 2 | 60 |

Las dos reservas pasaron de 33 a 34 y de 25 a 26. La diferencia conjunta de +1 punto tiene intervalo bootstrap emparejado del 95 % de −1,5 a +3,5 puntos. Ambos retrocesos correspondieron a elefantes. Hubo 5 aciertos conjuntos en 77 fotos con objetos pequeños, igual que antes. El modo automático se conserva. El primer ajuste agotó 400 iteraciones. El límite de 2.400 permitió converger y repetir los pesos byte a byte.

En la segunda reserva, dos procesos terminaron con código 143. El comando para la reserva completa de arriba describe una repetición limpia. En la corrida real se unieron las primeras 72 predicciones con las 28 restantes del mismo plan, sin recalibrar. El reintento intermedio reprodujo 60 salidas idénticas, salvo tiempos, y se excluyó del conteo. Conservar los archivos parciales y contrastar hashes antes de reunir lotes. El resultado esperado del control de copias con COCO es

```json
{"NO_OBJECT": 32, "PENDING": 168, "copied_control": 60}
```

## 21 de diciembre de 2026 · Elegir entre cajas de la misma foto

Usa `visual_recall` con una foto completa y la memoria multiescala de las secciones anteriores. La opción experimental `ranked` reutiliza las propuestas de Recurrent-3 y la etiqueta ya predicha. Para volver al comportamiento habitual, omite `selector` o usa `auto`.

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","selector":"ranked"}
```

* La respuesta conserva el orden de clases y `rank_score`. Consulta `hits[0].box` en píxeles `[x, y, ancho, alto]`. Cuando hay cambio, `ranked.previous_hit` guarda la propuesta anterior. Con una memoria vacía puedes recibir `UNKNOWN`. Con `propose_only=true` se devuelven las regiones iniciales.
* `ranked.candidates` enumera cajas que superaron los filtros de la memoria. Cada fila apunta a `regions` o a `recurrent.proposals` mediante `stage` e `index`. Los índices `incumbent`, `challenger` y `chosen` se refieren a esa lista. El campo `logit` expresa una preferencia relativa. La ventaja sobre la caja inicial debe superar 1 y la distancia al segundo puesto debe superar 0,05.
* `unsupported_label` conserva la caja de una clase sin entrenamiento. El ajuste cubre avión, hidrante, ave, gato, elefante, cebra, reloj y oso de peluche. `ranked.verification` sigue en `PENDING`. Una consulta deja intactas las lecciones de la memoria.

### Cómo se obtuvo la regla

En 500 fotos históricas de cinco paneles, 346 tenían al menos dos candidatas y la etiqueta objetivo correcta. Se normalizaron 5.462 cajas. En 310 fotos había tanto aciertos como fallos de localización. Cada una recibió el mismo peso al entrenar con 11.258 pares. Una caja acierta si alcanza IoU ≥ 0,50 con alguna anotación de la clase objetivo. El modelo ajusta 22 coeficientes compartidos y 22 adicionales por clase sobre similitud, partes, atención y geometría. Solo utiliza la etiqueta predicha en la consulta.

La comparación por paneles de desarrollo ayudó a elegir la regla y el margen. El resultado de 174 a 196 aciertos en los casos evaluables incluye esa selección. Las dos reservas nuevas se analizaron después de congelar los pesos. Para este experimento se usó `multiscale`. El rendimiento con `adaptive` queda por medir.

### Repetir en una carpeta privada nueva

Desde la raíz de FlowSight, usa la misma copia privada de la memoria y las trazas históricas. Para usar el selector ya entrenado bastan los pesos distribuidos junto al código y la memoria compatible. Los planes públicos [7](pairwise_plan7.json) y [8](pairwise_plan8.json) contienen identificadores y anotaciones de [COCO train2017](https://cocodataset.org/#termsofuse), seleccionados en los fragmentos 7 y 8 de [esta revisión](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d/data) por turnos entre clases y tamaños. Cada foto tiene una clase objetivo. En escenas con varias clases, identificar otra puede contar como fallo.

```bash
set -eu
umask 077
S="$HOME/.local/share/flowsight"
T="$S/parts-1220"
G="$S/guided-1220"
R="$S/recurrent-1220"
H="$S/hypotheses-1220"
D="$(mktemp -d "$S/ranked.XXXXXXXX")"
export PYTHONPATH="$T/lib:$PWD/bench:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
python3 -B bench/pairwise_train.py "$R" "$H" "$D/retrained.json"
cmp flowsight_pairwise.json "$D/retrained.json"
extra=()
for n in 7 8; do
  python3 -B bench/pairwise_eval.py --prior "$T" --history "$G" \
    --recurrent "$R" --hypotheses "$H" --plan "bench/pairwise_plan$n.json" \
    --out "$D/panel$n" --workers 3 "${extra[@]}"
  extra=(--exclude "$D/panel$n")
done
python3 -B bench/pairwise_report.py "$D/panel7" "$D/panel8" \
  --out "$D/visor.html" > "$D/resumen.json"
printf '%s\n' "$D/visor.html"
```

El evaluador descarga los JPEG en memoria en lotes de diez. Guarda predicciones, IDs, hashes, anotaciones y tiempos. El visor muestra las cajas sin conexión. Activa **Ver fotos originales en línea** para cargar el JPEG correspondiente desde Amazon S3. La capa **Mejor admisible** usa las anotaciones después de la predicción y permite distinguir un error del selector de una búsqueda que nunca encontró el objeto. Usa los filtros de aciertos recuperados y perdidos para auditar ambos sentidos.

### Resultados en las dos reservas

| Panel | Fotos | Recurrent-3 | Hypotheses | Ranked | Ganados frente a Recurrent-3 | Perdidos |
|---|---:|---:|---:|---:|---:|---:|
| 7 | 100 | 28 | 29 | 31 | 4 | 1 |
| 8 | 100 | 25 | 25 | 27 | 3 | 1 |
| Total | 200 | 53 | 54 | 58 | 7 | 2 |
| Subconjunto de objetos pequeños | 77 | 4 | 4 | 3 | 0 | 1 |

Con IoU ≥ 0,50, Ranked cambió 26 decisiones frente a Recurrent-3. La diferencia fue de +2,5 puntos porcentuales con intervalo bootstrap emparejado del 95 % de −0,5 a +5,5. Frente a Hypotheses ganó 9, perdió 5 y terminó +2 puntos por encima, con intervalo de −1,5 a +5,5. Los dos intervalos incluyen cero. Al exigir IoU ≥ 0,75, Recurrent-3 obtuvo 17 aciertos y Ranked 16. Se mantiene el selector habitual.

De las 200 fotografías, la etiqueta objetivo quedó primera en 126. En 17 de esas 126 faltó una propuesta con solapamiento suficiente. En las otras 109 había al menos una caja correcta admisible. Ranked eligió bien en 58 y dejó escapar 51. En el subconjunto pequeño, definido por un área del objeto mayor de la clase objetivo de hasta el 2 % de la foto, la etiqueta acertó en 23 de 77 y hubo una caja correcta con la etiqueta acertada en 14.

Una prueba de signos exacta sobre las fotos donde cambió el resultado da p = 0,18 frente a Recurrent-3 (7 ganadas y 2 perdidas) y p = 0,42 frente a Hypotheses (9 y 5). Este análisis, igual que el siguiente, se hizo con las predicciones ya cerradas.

En 6 de los 26 cambios, Ranked multiplicó el área de la caja por más de cuatro. Ese grupo reúne 2 recuperaciones (COCO 103582 y 116622) y 1 pérdida (COCO 104345). Bloquear esas ampliaciones habría evitado la pérdida, pero también habría eliminado las dos recuperaciones. Los 16 cambios con área entre la cuarta parte y cuatro veces la original sumaron 5 recuperaciones y 1 pérdida. Las 4 reducciones grandes no cambiaron ningún acierto. Por eso no se añade un tope de ampliación.

El selector es ligero. Con las propuestas ya calculadas, en las 89 fotos del panel 7 donde podía actuar, calcular las señales y elegir la caja tomó entre 0,50 y 0,68 ms de mediana en cinco repeticiones, con un p95 de hasta 3,9 ms. Leer la foto sigue siendo la parte costosa, entre 1,4 y 1,8 s por foto en los dos paneles.

Para revisar ejemplos en el visor, filtra por **Recuperados** y gato. En COCO 103582, el cambio de la cabeza al cuerpo subió el IoU de 0,13 a 0,63. En **Perdidos** y avión, COCO 104345 muestra el riesgo de ampliar demasiado una caja precisa. El IoU cayó de 0,85 a 0,04. Ambos paneles quedan identificados como evaluados para futuros experimentos.

## 22 de diciembre de 2026 · Ajustar los bordes de la caja

La opción experimental `edges` ejecuta `ranked` y después mueve los lados de la caja del objeto principal. No cambia la etiqueta, el orden de clases ni las regiones. Para volver al comportamiento habitual, omite `selector` o usa `auto`.

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","selector":"edges"}
```

* `edges.previous` guarda la caja de `ranked` y `edges.box` la nueva. `edges.moves` indica qué lados se movieron y en qué fracción del ancho o del alto (negativo encoge, positivo amplía). `edges.verification` sigue en `PENDING`.
* Cada lado prueba cinco movimientos (−30 %, −15 %, +15 %, +30 % y +60 %). Cada caja movida se codifica con el mismo MobileNet y se compara solo con las lecciones de la clase ya predicha. Además se calcula un mapa de similitud de clase de 14 × 14 celdas sobre un recorte de contexto un 60 % mayor que la caja. Las señales más útiles resultaron ser la similitud media de la franja que se gana o se pierde y su diferencia con el interior de la caja.
* Una regla lineal con pesos separados para ampliar y para encoger decide cada lado. Se aplica como mucho un movimiento por lado, el de mayor puntuación por encima del umbral −0,5. Una clase sin lecciones conserva la caja (`unsupported_label`).

### Cómo se obtuvo la regla

Se partió de la caja de Recurrent-3 en las 500 fotos históricas de los cinco paneles usados por `ranked`. En 346 la etiqueta coincidía con la clase objetivo. Se registraron 5.636 movimientos de un solo lado con su IoU respecto de COCO, que solo sirve como objetivo de entrenamiento. Mover un único lado de forma perfecta habría llevado esas fotos de 174 a 246 aciertos. Con validación cruzada de cinco partes por foto, la regla pasó de 174 a 217 (+56, −13). Sin separar ampliar y encoger se quedaba en 174, porque la misma señal significa lo contrario en cada dirección. El umbral se eligió en esa validación. El ajuste final es reproducible byte a byte.

### Resultados en dos reservas nuevas

Los planes [9](edges_plan9.json) y [10](edges_plan10.json) salen de los fragmentos 9 y 10 de la misma revisión de COCO train2017, con la misma selección por clases y tamaños y excluyendo todos los paneles anteriores, incluidos el 7 y el 8. Se congelaron pesos, memoria y código antes de evaluarlos.

| Panel | Fotos | Recurrent-3 | Ranked | Edges | Ganados frente a Ranked | Perdidos |
|---|---:|---:|---:|---:|---:|---:|
| 9 | 100 | 26 | 24 | 31 | 8 | 1 |
| 10 | 100 | 29 | 34 | 39 | 10 | 5 |
| Total | 200 | 55 | 58 | 70 | 18 | 6 |

Con IoU ≥ 0,50, `edges` sumó 6 puntos frente a `ranked`, con intervalo bootstrap emparejado del 95 % de +1,5 a +10,5 y prueba de signos p = 0,023. Frente a Recurrent-3 ganó 22, perdió 7 y subió 7,5 puntos (+2,5 a +12,5; p = 0,008). Con IoU ≥ 0,75 no hay mejora clara: 14 frente a 16 aciertos, con intervalo de −3 a +5. La regla acerca cajas que estaban cerca, pero no las vuelve precisas. En las fotos con etiqueta correcta, el IoU medio pasó de 0,459 a 0,488. En el subconjunto de objetos pequeños (87 fotos) pasó de 2 a 3 aciertos.

La regla movió alguna caja en 157 de las 200 fotos. Entre las de etiqueta correcta, el IoU subió en 75 y bajó en 42. Las ganancias típicas son cuerpos completos de cebras y elefantes que `ranked` había cortado (COCO 130714: IoU 0,38 → 0,70). Las pérdidas suelen ser recortes de partes finas: las patas de un ave (COCO 145100) o un lado del oso de peluche (COCO 147142). La mediana por foto fue de 1,6 s con tres procesos, incluida la búsqueda completa.

### Repetir

```bash
set -eu
umask 077
S="$HOME/.local/share/flowsight"
T="$S/parts-1220"; G="$S/guided-1220"; R="$S/recurrent-1220"; H="$S/hypotheses-1220"
D="$(mktemp -d "$S/edges.XXXXXXXX")"
export FLOWSIGHT_VISUAL_DIR="$T/experiment" PYTHONPATH="$T/lib:$PWD/bench:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
python3 -B bench/edges_collect.py --panel "$R/fresh" result --panel "$R/reserve2" result \
  --panel "$R/new" result --panel "$H/2" base --panel "$H/complete3" base --out "$D/dev.jsonl"
python3 -B bench/edges_train.py "$D/dev.jsonl" /dev/null > "$D/cv.jsonl"  # validación cruzada
python3 -B bench/edges_train.py "$D/dev.jsonl" "$D/retrained.json" --threshold -0.5
cmp flowsight_edges.json "$D/retrained.json"
extra=(--exclude "$S/rank-1221/panel7" --exclude "$S/rank-1221/panel8")
for n in 9 10; do
  python3 -B bench/edges_eval.py --prior "$T" --history "$G" --recurrent "$R" \
    --hypotheses "$H" --plan "bench/edges_plan$n.json" --out "$D/panel$n" --workers 3 "${extra[@]}"
  extra+=(--exclude "$D/panel$n")
done
```

Cada panel guarda `raw.jsonl`, `plan.json` y `report.json`. El evaluador compara la respuesta MCP con la llamada directa en el primer cambio y en la primera conservación. Los paneles 9 y 10 quedan identificados como evaluados para futuros experimentos.

## 22 de diciembre de 2026 · Varias instancias: lo que todavía no funciona

Se intentó devolver una caja por cada objeto de la clase predicha, además de la principal. No se integró ninguna opción, porque ninguna regla alcanzó una precisión útil. Estas mediciones usan las 472 fotos de los siete paneles de desarrollo (cinco históricos más el 7 y el 8) con la etiqueta correcta. COCO marca 835 objetos de la clase objetivo en ellas. La caja principal cubre 227 con IoU ≥ 0,50.

* **Candidatas existentes.** En las 169 fotos con dos o más objetos, alguna candidata de Recurrent-3 cubre 268 de 532 objetos. Tras suprimir solapes (IoU ≥ 0,30), solo 157 de 2.236 candidatas extra coinciden con un objeto nuevo y 316 se quedan entre 0,30 y 0,50. Una regla logística sobre las señales de `ranked`, validada por foto en cinco partes, añadió como mucho 13 objetos con 5 errores.
* **Manchas del mapa de clase.** Un mapa de similitud de 20 × 20 celdas sobre la foto completa, separado en componentes, añadió en el mejor caso 26 objetos con 150 errores.
* **Separar cajas que juntan varios objetos.** En 39 de los 245 fallos de la caja principal, la caja contenía dos o más objetos. Sustituirla por la mejor candidata interior cuando había al menos dos no solapadas dio como mucho 11 ganancias y 8 pérdidas, o 31 y 30.
* **Ajustar también las candidatas extra.** Aplicar `edges` a las tres primeras extra sube las que coinciden de 149 a 205. Con una regla validada igual que antes, se añaden 35 objetos con 29 errores: la cobertura pasa del 27,2 % al 31,4 %, pero la mitad de las cajas extra no corresponde a un objeto. Cuesta alrededor de 1 s más por foto.

El cuello de botella es verificar si una caja contiene un objeto completo de la clase, no proponerla. Los scripts de estas pruebas quedaron en la carpeta privada `instances-1222` y no se publican porque no producen una opción utilizable.

## 22 de diciembre de 2026 · Verificar que la caja contiene un objeto completo

La opción experimental `verify` ejecuta `ranked`, puede cambiar a otra caja admisible que un verificador considere un objeto completo y después aplica `edges`. No cambia la etiqueta, el orden de clases ni las regiones.

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","selector":"verify"}
```

* `verify.previous` guarda la caja de `ranked`, `verify.box` la elegida antes de `edges` y `edges.previous` coincide con ella. `verify.probability` y `verify.previous_probability` son probabilidades del verificador, no detecciones. `verify.verification` sigue en `PENDING`.
* El verificador describe cada caja con dos vectores de MobileNet: el recorte y un contexto un 50 % mayor por cada lado. Tiene una regresión logística por clase. La regla suma a esa probabilidad 0,05 veces la puntuación de `ranked` y solo cambia la caja si otra la supera por más de 0,2.

### Cómo se entrenó

Se usaron los fragmentos 11 a 14 de COCO train2017, que ningún panel había usado: 2.052 fotos y 16.035 cajas. Los positivos son las cajas de COCO de las ocho clases y una variante desplazada como mucho un 8 % (IoU ≥ 0,75). Los negativos son partes del objeto, cajas desplazadas, cajas ampliadas entre 2,2 y 2,8 veces, uniones de dos objetos y fondo, todos con IoU < 0,4 frente a cualquier objeto de la clase. Entrenando con dos fragmentos y probando con los otros dos, el AUC fue de 0,93. El más difícil fue distinguir la unión de dos objetos (0,84). La penalización L2 de 3·10⁻⁵ se eligió así. El ajuste final es reproducible byte a byte.

La regla de cambio se eligió en las 472 fotos de los siete paneles de desarrollo, sobre las candidatas que ya produce FlowSight. Allí, el verificador separó cajas correctas (IoU ≥ 0,50) de incorrectas (< 0,30) con AUC 0,90. La regla elegida pasaba 78 fallos a aciertos y 10 aciertos a fallos.

### Resultados en dos reservas nuevas

Los planes [15](verify_plan15.json) y [16](verify_plan16.json) salen de los fragmentos 15 y 16 con la misma selección. Excluyen todos los paneles anteriores, del 2 al 10. Pesos, regla, memoria y código quedaron fijados antes de evaluarlos. Cada foto se evaluó con `edges` y con `verify`.

| Panel | Fotos | Ranked | Edges | Verify sin edges | Verify |
|---|---:|---:|---:|---:|---:|
| 15 | 100 | 34 | 35 | 39 | 38 |
| 16 | 100 | 31 | 36 | 37 | 39 |
| Total | 200 | 65 | 71 | 76 | 77 |

El verificador cambió la caja en 44 fotos. Frente a `ranked`, el cambio por sí solo ganó 11 aciertos y no perdió ninguno (intervalo bootstrap emparejado del 95 % de +2,5 a +9,0 puntos; prueba de signos p = 0,001). En esos 44 cambios, el IoU subió en 30 y bajó en 11. Frente a `edges`, la cadena completa ganó 6 y no perdió ninguno (+1,0 a +5,5 puntos; p = 0,03). Frente a `ranked`, ganó 21 y perdió 9. Con IoU ≥ 0,75 la diferencia no es clara: 14 con `edges` y 16 con `verify`. En las fotos con etiqueta correcta, el IoU medio pasó de 0,482 con `ranked` a 0,545. En los objetos pequeños (84 fotos) los aciertos pasaron de 7 a 12. La mediana por foto subió de 1,5 s con `edges` a 2,1 s.

Los cambios típicos son encontrar el objeto real cuando la caja de `ranked` cubría una zona grande: el avión sobre la autopista en COCO 244246 (IoU 0,03 → 0,51), el hidrante entre barriles en COCO 236246 (0,34 → 0,60) o el reloj de la torre en COCO 219329 (0,50 → 0,70).

### Repetir

```bash
set -eu
umask 077
S="$HOME/.local/share/flowsight"
T="$S/parts-1220"; G="$S/guided-1220"; R="$S/recurrent-1220"; H="$S/hypotheses-1220"
D="$(mktemp -d "$S/verify.XXXXXXXX")"
export FLOWSIGHT_VISUAL_DIR="$T/experiment" PYTHONPATH="$T/lib:$PWD/bench:$PWD"
# rows11..14.jsonl: fotos de esas ocho clases en los fragmentos 11 a 14 (identificador, tamaño y cajas de COCO)
python3 -B bench/verify_collect.py --rows "$D/rows11.jsonl" "$D/rows12.jsonl" --out "$D/train_a.npz"
python3 -B bench/verify_collect.py --rows "$D/rows13.jsonl" "$D/rows14.jsonl" --out "$D/train_b.npz"
python3 -B bench/verify_train.py --data "$D/train_a.npz" "$D/train_b.npz" --check
python3 -B bench/verify_train.py --data "$D/train_a.npz" "$D/train_b.npz" --out "$D/retrained.json" --l2 3e-5
cmp flowsight_verify.json "$D/retrained.json"
extra=(--exclude "$S/rank-1221/panel7" --exclude "$S/rank-1221/panel8" \
       --exclude "$S/edges-1222/panel9" --exclude "$S/edges-1222/panel10")
for n in 15 16; do
  python3 -B bench/verify_eval.py --prior "$T" --history "$G" --recurrent "$R" \
    --hypotheses "$H" --plan "bench/verify_plan$n.json" --out "$D/panel$n" --workers 3 "${extra[@]}"
  extra+=(--exclude "$D/panel$n")
done
```

Los paneles 15 y 16 quedan identificados como evaluados para futuros experimentos. Este verificador abre de nuevo la idea de varias instancias, porque ahora hay una señal para descartar cajas que no son un objeto completo. Esa prueba queda pendiente.

## 22 de diciembre de 2026 · Otros objetos de la misma clase

La opción experimental `instances` hace lo mismo que `verify` (ranked, verificador y `edges`) y además devuelve hasta cuatro objetos más de la clase predicha en `instances.boxes`. Cada uno trae `probability` del verificador y `source` (`candidate` o `window`). La caja principal no cambia respecto de `verify`. `instances.verification` sigue en `PENDING`. En las pruebas en fotos nuevas, más de la mitad de las cajas extra no correspondieron a un objeto, así que trátalas como sugerencias.

```json
{"image_path":"/ruta/foto.jpg","locator":"multiscale","selector":"instances"}
```

Las cajas extra salen de dos fuentes:

* **Candidatas de Recurrent-3** que el verificador acepta con probabilidad ≥ 0,95.
* **Ventanas del tamaño del objeto ya encontrado**, en tres escalas (0,75, 1 y 1,33) y como mucho 40 por escala. Las tres mejores con probabilidad ≥ 0,5 se ajustan con `edges` y se aceptan si después superan 0,8.

Se descarta cualquier caja que se solape con una ya aceptada (IoU ≥ 0,30) o que contenga, o esté contenida en, otra en más del 50 %.

### Cómo se eligió

Los umbrales se fijaron en las 472 fotos de desarrollo. Allí, las candidatas extra fallaban casi siempre por rozar otro objeto sin encuadrarlo (IoU entre 0,30 y 0,50). Las ventanas sin ajustar tampoco alcanzaban al verificador, que exige cajas precisas. La combinación elegida encontró 40 objetos más con 22 cajas falsas. La cobertura pasó del 35,3 % al 40,1 %.

### Resultados en dos reservas nuevas

Los planes [17](instances_plan17.json) y [18](instances_plan18.json) salen de los fragmentos 17 y 18. Excluyen todos los paneles anteriores, del 2 al 16.

La primera evaluación de estos paneles se hizo con un error: `instances` no pasaba por `ranked` ni por `edges` (usaba el codificador de `hypotheses` y el verificador). Se corrigió con `selector_modes` y se repitió la evaluación sobre las mismas fotos, sin cambiar pesos ni umbrales. Solo cuentan estos resultados repetidos.

| Panel | Fotos | Objetos en COCO | Encontrados por la caja principal | Extra correctas | Extra falsas |
|---|---:|---:|---:|---:|---:|
| 17 | 100 | 196 | 38 | 3 | 5 |
| 18 | 100 | 190 | 43 | 4 | 7 |
| Total | 200 | 386 | 81 | 7 | 12 |

La cobertura pasó del 21,0 % al 22,8 %. Solo 7 de 19 cajas extra correspondieron a un objeto, frente a 40 de 62 en desarrollo, así que la regla no generaliza. Hubo cajas extra en 17 de las 200 fotos. La mediana por foto fue de 6,0 s, frente a 1,6 s de `edges`, por las 120 ventanas y los tres ajustes de bordes.

### Comparación de la caja principal en los paneles 17 y 18

Para comparar con los modos anteriores se ejecutó también `edges` sobre las mismas fotos. La caja de `ranked` coincidió en las 200.

| Ranked | Edges | Verify sin edges | Verify |
|---:|---:|---:|---:|
| 66 | 74 | 74 | 81 |

Frente a `edges`, `verify` ganó 9 aciertos y perdió 2 (intervalo bootstrap emparejado del 95 % de +0,5 a +7,0 puntos; prueba de signos p = 0,065). Frente a `ranked` ganó 22 y perdió 7 (+2,5 a +13,0; p = 0,008). El cambio de caja por sí solo ganó 13 y perdió 5 frente a `ranked`. A diferencia de los paneles 15 y 16, aquí sí perdió algunos aciertos. La dirección se repite, pero esta segunda comparación se hizo después de elegir la regla en los paneles 15 y 16, sobre fotos que ya se habían usado para `instances`.

Para repetir, usa el bloque de `verify` con `bench/instances_eval.py` y los planes 17 y 18, añadiendo `--exclude` para los paneles 15 y 16. Los scripts del análisis de desarrollo y de la comparación quedaron en la carpeta privada `verifier-1222`.

## 22 de diciembre de 2026 · `verify` como opción automática

Con `selector` y `locator` en `auto` (sus valores por omisión), una foto completa sin etiqueta y sin caja usa ahora `selector="verify"` con `locator="multiscale"`. La respuesta lo indica en `auto`. Hace falta que la memoria tenga atención y cobertura entrenadas, vistas enlazadas confirmadas y máscaras de partes, todo lo que necesita `verify`. Si falta algo, la consulta sigue el camino automático anterior, igual que cuando se pasa una etiqueta, una caja o `propose_only`. Para pedir el comportamiento anterior a mano, usa `selector="context"` o `"legacy"`.

Los objetos de clases sin cabeza del verificador (fuera de las ocho entrenadas) conservan la caja de `ranked`: no se cambia la caja ni se ajustan sus bordes. Una escena se trata igual.

### Frente al camino automático anterior

El camino anterior (`context`, que es la política guardada en la memoria de experimentos, con `locator="auto"`) nunca se había medido en estas reservas. Se ejecutó sobre las mismas 400 fotos de los paneles 15 a 18.

| Paneles | Anterior | `verify` | Ganados | Perdidos | Etiqueta correcta antes → ahora | Mediana por foto |
|---|---:|---:|---:|---:|---:|---|
| 15 y 16 | 47 | 77 | 40 | 10 | 113 → 121 | 0,36 s → 2,1 s |
| 17 y 18 | 49 | 81 | 39 | 7 | 119 → 124 | 0,35 s → ~2,1 s |

Las dos diferencias son claras (prueba de signos p < 0,001). El coste es el tiempo: cada consulta automática tarda unas seis veces más. Parte de la mejora viene de la cadena Recurrent-3, que también cambia algunas etiquetas, y no solo del verificador. En los paneles 17 y 18 se midió `instances`, que tarda 6,0 s. La cifra de `verify` en esos paneles se toma de los paneles 15 y 16, porque la caja principal es la misma.

La memoria diaria de esta máquina todavía no tiene cobertura entrenada, así que en ella las consultas automáticas no cambian.

```bash
mkdir -p reports/pixels-local/guia && python3 bench/pixel_roundtrip.py evidence/m5/seven_shots/shot_02_code_editor.png --html reports/pixels-local/guia/editor.html
```

**Regla de oro.** Conserva el original. El paquete guarda los valores RGBA decodificados en el orden en que están almacenados. El mapa breve puede perder detalle. Los archivos de salida deben tener nombres nuevos.

# Laboratorio de píxeles

Para comparar el enfoque aprendido con una cuadrícula uniforme, exportar el mosaico a ISyVG o probar un agente de texto en ISyCode, abre la [guía de enfoque](bench/GUIA.md).

Desde la raíz de FlowSight, con las dependencias de requirements.txt, abre el archivo editor.html generado arriba en un navegador con DecompressionStream. Arrastra la barra para comparar el mapa textual con la imagen. Selecciona un píxel con un clic o las flechas. Cambia de canal y de bit para inspeccionar las diferencias más pequeñas. En RGBA16 la vista muestra los ocho bits altos y el lector numérico conserva los dieciséis.

Cambia la ruta de entrada por una fotografía para repetirlo. Usa una carpeta de salida nueva en cada sesión. El HTML es autónomo y contiene todos los píxeles, también los transparentes. Los siguientes ejemplos usan la captura incluida en el repositorio. Los tamaños pueden cambiar con las versiones de las bibliotecas.

## Comparar el texto con la imagen en el navegador

```json
{
  "size": [
    1280,
    720
  ],
  "depth": 8,
  "file_bytes": 21388,
  "rgba_bytes": 3686400,
  "packet_bytes": 6193,
  "codec": "webp-lossless",
  "ascii_bytes": 7749,
  "sha256_wh_rgba": "4d9503508aa2f41eeaf38c21770137c60f4fde94f628304679c6af96acf00981",
  "exact": true,
  "maps": [
    {
      "budget": 512,
      "chars": 476,
      "grid": [
        23,
        13
      ],
      "mae_rgba": 2.4265,
      "peak": 233,
      "peak_xy": [
        100,
        556
      ]
    },
    {
      "budget": 2048,
      "chars": 1872,
      "grid": [
        53,
        30
      ],
      "mae_rgba": 2.1569,
      "peak": 220,
      "peak_xy": [
        263,
        194
      ]
    },
    {
      "budget": 8192,
      "chars": 8129,
      "grid": [
        117,
        66
      ],
      "mae_rgba": 1.6814,
      "peak": 217,
      "peak_xy": [
        131,
        563
      ]
    },
    {
      "budget": 16384,
      "chars": 16271,
      "grid": [
        168,
        94
      ],
      "mae_rgba": 1.4953,
      "peak": 233,
      "peak_xy": [
        107,
        558
      ]
    }
  ]
}
```

## Pedir el mapa de la escena

Usa una carpeta nueva porque tee escribe el mapa en map.txt.

```bash
python3 flowsight_pixels.py map evidence/m5/seven_shots/shot_02_code_editor.png --budget 384 | tee reports/pixels-local/guia/map.txt
```

```text
FSM1 0 0 1280 720 18 10 APPROX RGBA8 mae=2.770 max=228 at=100,556
0=242730ff 1=1a1d27ff 2=182425ff 3=12141cff 4=1b5636ff 5=1f603cff 6=133a28ff
000000111111111111
122021111333333333
300001333333333333
333333333333333333
333333333333333333
333333333333333333
333333333333333333
345633333333333333
322233333333333333
333333333333333333
```

## Guardar los píxeles exactos

```bash
python3 flowsight_pixels.py pack evidence/m5/seven_shots/shot_02_code_editor.png reports/pixels-local/guia/editor.fsp
```

```text
EXACT 1280x720 codec=webp-lossless raw=3686400 packet=6193 written=6193 sha256_wh_rgba=4d9503508aa2f41eeaf38c21770137c60f4fde94f628304679c6af96acf00981
```

## Leer un píxel

```bash
python3 flowsight_pixels.py point reports/pixels-local/guia/editor.fsp 100 550
```

```text
EXACT (100,550) RGBA8 #16a34aff MSB..LSB 00010110 10100011 01001010 11111111
```

## Aislar un plano de bits

```bash
python3 flowsight_pixels.py plane reports/pixels-local/guia/editor.fsp R 7 --box 90 555 24 16
```

```text
EXACT R bit=7 (0=LSB) xy=90,555 24x16
000000000000000000000000
000000000111111100000000
000000000111111111000000
000000000110000111000000
000000000110000011000000
000000000110000011000011
000000000110000111000011
000000000111111110000011
000000000111111100000011
000000000110000110000011
000000000110000111000011
000000000110000011000011
000000000110000011100011
000000000110000001100011
000000000110000001100011
000000000110000000110001
```

## Pedir una región exacta

```bash
python3 flowsight_pixels.py map reports/pixels-local/guia/editor.fsp --box 90 555 5 4 --exact
```

```text
FSM1 90 555 5 4 1 1 EXACT RGBA8
hex
16a34aff
```

## Transportar el paquete como texto ASCII

```bash
python3 flowsight_pixels.py pack evidence/m5/seven_shots/shot_02_code_editor.png reports/pixels-local/guia/editor.fsp85 --text
```

```text
EXACT 1280x720 codec=webp-lossless raw=3686400 packet=6193 written=7749 sha256_wh_rgba=4d9503508aa2f41eeaf38c21770137c60f4fde94f628304679c6af96acf00981
```

## Recuperar el PNG desde el texto completo

```bash
python3 flowsight_pixels.py rebuild reports/pixels-local/guia/editor.fsp85 reports/pixels-local/guia/editor.png
```

```text
PNG 1280x720 sha256_wh_rgba=4d9503508aa2f41eeaf38c21770137c60f4fde94f628304679c6af96acf00981
```

## Reconstruir solo lo que está en el mapa breve

```bash
python3 flowsight_pixels.py render reports/pixels-local/guia/map.txt reports/pixels-local/guia/map.png
```

```text
PNG 1280x720 sha256_wh_rgba=fb245cf2eb4e5bb841f27b993512bf49d1b789345b1f63fd539cf51ace789c64
```

## Cómo leer el resultado

| Marca | Qué significa | Qué hacer |
|---|---|---|
| EXACT | Los valores se conservaron en la región pedida. | Comprueba el hash de dimensiones y muestras al reconstruir un paquete. |
| APPROX | Cada celda representa una zona del original. | Amplía alrededor de la posición at o solicita una región pequeña con --exact. |
| DENY | Entrada incompatible, presupuesto insuficiente, paquete dañado o archivo de destino existente. | Lee el motivo y ajusta el pedido. |
| FSM1 | Origen x, y, ancho y alto originales, columnas y filas de la cuadrícula, fidelidad y profundidad. | Lee las filas de izquierda a derecha, de arriba abajo. El origen es la esquina superior izquierda. |
| hex | Cada píxel se escribe en hexadecimal en orden RGBA. | Lee 8 dígitos para RGBA8 y 16 para RGBA16. En mapas con paleta cada símbolo equivale a un píxel de la cuadrícula. |
| mae, max, at | Error absoluto medio en los cuatro canales, mayor error de una muestra y primera coordenada global donde ocurre. | Compara presupuestos sobre la misma región. La escala máxima es 255 o 65535. |

## Desde MCP

En flowsight_inspect_lossless indica mode="pixels" e image_path. Pide query="summary" con max_chars entre 256 y 16384. Luego usa query="region" con x, y, w, h y exact=true si necesitas todos los valores. query="point" devuelve los canales y query="plane" toma channel y bit, con 0 como bit de menor peso. Los extremos derecho e inferior se excluyen. El servidor lee la imagen o el paquete sin escribir un índice.

## Trampas

- Un JPEG ya tiene pérdidas. El contrato empieza en la decodificación. El paquete omite EXIF, perfiles, rotación automática y metadatos. Guarda el archivo original por separado.
- Una cuadrícula pequeña puede ocultar un objeto. La coordenada de error máximo es una pista para ampliar. No identifica el objeto.
- El presupuesto se mide en caracteres ASCII del mapa, sin el salto final de la consola. Los tokens dependen del modelo. Base85 transporta todos los bytes y puede consumir mucho contexto.
- El empaquetador compara candidatos disponibles y verifica la reconstrucción por SHA-256. El mínimo entre los candidatos probados puede superar el tamaño del original. El hash cubre ancho y alto en dos enteros de 16 bits seguidos por las muestras RGBA en orden de lectura, todo en big-endian.
- El límite es de 8192 por lado y 16777216 píxeles. Usa imágenes estáticas. OpenCV permite preservar PNG de 16 bits. WebP requiere que Pillow incluya su códec.
- Un mapa FSM1 puede reconstruirse solo. Si alguien edita el texto, su etiqueta de fidelidad ya no sirve como verificación. Usa el paquete FSP1 o su versión ASCII FSP85 para comprobar los valores exactos.
- El HTML y los paquetes son copias de los píxeles. Mantén archivos privados en una carpeta privada. reports/pixels-local/ queda fuera de Git.

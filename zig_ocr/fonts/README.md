# Fuentes fijas del atlas OCR

Estas 16 fuentes son las que usa `build_atlas.py` para construir `../atlas.fsoa`. Están en el repo para que el atlas no dependa de qué fuentes tenga instaladas cada máquina. `../atlas.manifest.json` guarda el `sha256` de cada una, el del atlas y las versiones de Pillow, FreeType y numpy con que se construyó.

| Archivo | Paquete Debian/Ubuntu | Licencia |
| --- | --- | --- |
| `UbuntuSans[wdth,wght].ttf`, `UbuntuSansMono[wght].ttf`, `Ubuntu[wdth,wght].ttf`, `UbuntuMono[wght].ttf` | `fonts-ubuntu` | Ubuntu Font Licence 1.0 |
| `NotoSans-*.ttf`, `NotoSansMono-*.ttf` | `fonts-noto-core` | SIL OFL 1.1 |
| `DejaVuSans*.ttf` | `fonts-dejavu-core` | Bitstream Vera (y dominio público para los cambios de DejaVu) |
| `LiberationSans-*.ttf`, `LiberationMono-*.ttf` | `fonts-liberation` | SIL OFL 1.1 |

Los textos completos de las licencias están en [`LICENSES/`](LICENSES/), copiados del archivo `copyright` de cada paquete. Los archivos de fuente están sin modificar.

`Ubuntu[wdth,wght].ttf` aparece dos veces en la lista de `build_atlas.py` porque las rutas viejas `Ubuntu-R.ttf` y `Ubuntu-B.ttf` del sistema eran enlaces a esa misma fuente variable; se conserva así para que el atlas siga dando el mismo `sha256`.

Para comprobar que el atlas del repo sale igual al reconstruirlo:

```bash
cd zig_ocr
python3 -m pip install $(python3 build_atlas.py --pip-pins)   # mismas versiones que el manifiesto
python3 build_atlas.py --check
```

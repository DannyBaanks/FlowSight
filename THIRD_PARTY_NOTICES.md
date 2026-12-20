# Componentes y datos de terceros

La declaración [CC0 de FlowSight](LICENSE) cubre las contribuciones propias del proyecto. Los terceros conservan sus correspondientes avisos y condiciones.

## Fuentes incluidas

El motor de OCR de Zig usa [fuentes redistribuidas](zig_ocr/fonts/) para generar su atlas. El [manifiesto del atlas](zig_ocr/atlas.manifest.json) identifica los archivos, las versiones y sus hashes. Los textos originales se conservan junto a las fuentes.

- [DejaVu](zig_ocr/fonts/LICENSES/fonts-dejavu-core.copyright)
- [Liberation](zig_ocr/fonts/LICENSES/fonts-liberation.copyright)
- [Noto](zig_ocr/fonts/LICENSES/fonts-noto-core.copyright)
- [Ubuntu](zig_ocr/fonts/LICENSES/fonts-ubuntu.copyright)

## Datos y modelos opcionales

Los comandos de descarga obtienen estos recursos por separado. Revisa las condiciones de cada origen antes de redistribuirlos.

| Recurso | Uso |
|---|---|
| [MobileNetV2 de ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mobilenetv2-7/tree/b055c14ebe95ca2df473547484e4d447867951ed) | Representación de regiones para la memoria visual |
| [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | Modelo cuantizado y tokenizador para búsquedas por texto |
| [COCO](https://cocodataset.org/#termsofuse) y [revisión utilizada](https://huggingface.co/datasets/merve/coco/tree/9e50abcdc1361852f34841af4939cbcd2d37c92f) | El [manifiesto de evaluación](bench/coco100.json) contiene una selección de anotaciones de COCO 2017 y datos de verificación. Las fotografías se descargan por separado |

Las bibliotecas instaladas se enumeran en [requirements.txt](requirements.txt), [requirements-dev.txt](requirements-dev.txt) y [requirements-rag.txt](requirements-rag.txt). RapidOCR y sus modelos se instalan con las dependencias de desarrollo. Tesseract y Zig son instalaciones externas opcionales.

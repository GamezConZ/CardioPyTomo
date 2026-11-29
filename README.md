# CardioPyTomo

> ⚠️ **EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS**
>
> CardioPyTomo es software de investigación. No es un producto sanitario, no está validado clínicamente y no
> debe usarse para diagnóstico, tratamiento ni para tomar ninguna decisión clínica.

CardioPyTomo es una aplicación de escritorio (PySide6 + PyQtGraph) para importar estudios SPECT de perfusión
miocárdica en DICOM, reconstruirlos con OSEM mediante [PyTomography](https://github.com/PyTomography/PyTomography)
y reorientarlos a los ejes cardíacos (SA / HLA / VLA). Registra todos los parámetros aplicados para que cada
resultado se pueda reproducir.

Replica y amplía el tutorial oficial
[Cardiac Reorientation](https://pytomography.readthedocs.io/en/latest/notebooks/t_CardiacReorientation.html)
de PyTomography.

## Estado del desarrollo

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Estructura del repositorio, entorno y verificación de la API de PyTomography 4.0 | ✅ |
| 1 | Motor científico (`core/`) y tests con fantoma sintético y mock Mediso | ✅ |
| 2 | Interfaz base, visor de cortes interactivo, consola técnica y ejecución en segundo plano | ✅ |
| 3 | Las 5 pestañas del flujo de trabajo y las recetas JSON | ✅ (en prueba) |
| 4 | Empaquetado (AppImage, instalador Windows) y GitHub Actions | pendiente |

Los cinco pasos del flujo, la consola técnica, el autodiagnóstico y las recetas JSON (guardar, importar y
ejecutar) ya funcionan. Falta el empaquetado (Fase 4).

## Flujo de trabajo (5 pasos)

1. **Importación y QC.** Proyecciones NM DICOM, un volumen ya reconstruido (DICOM / NIfTI) o el fantoma
   sintético de demostración. Muestra metadatos técnicos, ventanas energéticas, cine de proyecciones y
   sinograma.
2. **Reconstrucción OSEM.** Colimador (presets de PyTomography o parámetros manuales), energía, iteraciones,
   subconjuntos, filtro gaussiano posterior (FWHM en mm) y CPU/CUDA.
3. **Recorte y segmentación.** Visor triplanar sincronizado, recorte en Z o en caja 3D para excluir actividad
   extracardíaca y máscara miocárdica superpuesta.
4. **Reorientación.** Centrado y búsqueda de ángulos automáticos, con ajuste manual en grados sobre un vector
   interactivo y máscara circular opcional.
5. **Revisión y exportación.** Vistas SA / HLA / VLA. Exporta a DICOM, NIfTI (`.nii.gz`), TIFF float32 por eje,
   mosaico PNG/SVG y el manifiesto `pipeline_manifest.json`, que se puede volver a importar como receta.

## Requisitos

- Python 3.11 o 3.12.
- Linux x86_64 o Windows 10/11 x64.
- Opcional: GPU NVIDIA con un driver compatible con CUDA 13.2 (para `requirements-cuda.txt`).

## Instalación (desarrollo)

```bash
git clone https://github.com/GamezConZ/CardioPyTomo.git
cd CardioPyTomo
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt   # PyTorch CPU + dependencias + pytest y ruff
python -m pip install -e . --no-deps
```

Para usar una GPU NVIDIA, instala además `requirements-cuda.txt`, que cambia PyTorch por su variante CUDA, y
comprueba que la ve PyTorch:

```bash
python -m pip install -r requirements-cuda.txt
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Si tu driver no admite CUDA 13.2, `requirements-cuda.txt` indica qué índices alternativos usar.

Las dependencias de ejecución tienen versiones exactas en `requirements-common.txt`. Los archivos
`requirements-cpu.txt` y `requirements-cuda.txt` solo cambian la variante de PyTorch. Las herramientas de
desarrollo (`pytest`, `ruff`) están en `requirements-dev.txt` y las de empaquetado, en `requirements-build.txt`.

## Uso

```bash
cardiopytomo               # o: python -m cardiopytomo
cardiopytomo --version
cardiopytomo --self-test   # autodiagnóstico sin interfaz (fantoma → OSEM → reorientación → exportación)
cardiopytomo --self-test --gui              # además abre la ventana, recorre los pasos 3–5 y la cierra
cardiopytomo --self-test --report informe.txt   # guarda también el informe en un archivo
```

El código de salida es 0 si todas las comprobaciones pasan. En la versión de Windows sin consola, el informe se
guarda por defecto en la carpeta de logs (`self_test_report.txt`).

En la interfaz, **Ayuda → Autodiagnóstico** ejecuta la misma prueba y abre un **visor de prueba** sobre el
fantoma.

Ratón en los visores:
- rueda = corte; `Ctrl` + rueda = zoom;
- arrastre izquierdo = desplazar; arrastre derecho = ventana/nivel;
- doble clic o `R` = restablecer.

Por privacidad, la consola y el log (en la carpeta de datos de usuario) no muestran nombres de archivo ni rutas
por encima del nivel DEBUG.

Para probar con datos reales, puedes descargar el estudio público anonimizado del tutorial (Tc-99m, en reposo,
Siemens) dentro de `local_data/`, que git ignora:

```bash
python -c "from pytomography import datasets; datasets.fetch('SPECT/Tc99m-Cardiac', data_dir='local_data/pytomography_data')"
```

## Tests y calidad de código

```bash
python -m pytest                       # suite completa
python -m pytest -m "not slow"         # sin reconstrucciones largas
QT_QPA_PLATFORM=offscreen python -m pytest -m gui   # tests de interfaz sin pantalla (conftest ya lo fija)
ruff check . && ruff format --check .
```

Los tests marcados `realdata` usan el estudio del tutorial descargado en `local_data/` (ver «Uso») y se saltan
si no está.

`tests/test_pytomography_api.py` comprueba las firmas y comportamientos de PyTomography 4.0 de los que depende
la aplicación. Si falla tras actualizar PyTomography, hay que revisar los wrappers de `core/` antes de seguir.

## Compilación local

El empaquetado usa PyInstaller (`--onedir`, PyTorch CPU) en un entorno **limpio**, `.venv-build/`. No uses el
`.venv` de desarrollo: puede tener paquetes que no son dependencias (el metapaquete `PySide6`, `torchvision`…)
y acabarían dentro del ejecutable.

```bash
python3.12 -m venv .venv-build
.venv-build/bin/python -m pip install -r requirements-cpu.txt -r requirements-build.txt
packaging/linux/build_appimage.sh          # → dist/CardioPyTomo-<versión>-x86_64.AppImage y dist/SHA256SUMS
```

`build_appimage.sh` reinstala el código actual en `.venv-build/` y luego:

1. Genera el directorio `dist/CardioPyTomo/` con PyInstaller y le añade las licencias de todo lo empaquetado
   (`licenses/`).
2. Lo audita con `packaging/check_bundle.py` (archivos obligatorios y prohibidos, tamaños, glibc mínima).
3. Lo prueba con `--self-test` y `--self-test --gui`.
4. Crea el AppImage con `appimagetool`; esta herramienta y el runtime están fijados por versión y SHA-256.
5. Vuelve a probar el AppImage ya terminado con `--appimage-extract-and-run`, que no necesita FUSE.

Ejecutar el AppImage:

```bash
chmod +x CardioPyTomo-*.AppImage
./CardioPyTomo-*.AppImage                       # Qt elige Wayland o X11
QT_QPA_PLATFORM=xcb ./CardioPyTomo-*.AppImage   # forzar X11 (XWayland)
./CardioPyTomo-*.AppImage --appimage-extract-and-run --self-test   # sin FUSE (contenedores, CI)
```

**glibc.** Un AppImage solo funciona en distribuciones con una glibc igual o más nueva que la del sistema donde
se compiló. Compilado directamente en Fedora 45 sirve para **validar en local**, pero enlaza con la glibc de
Fedora (2.44) y no arrancaría en distribuciones más antiguas. El AppImage que se publica se compila en
Ubuntu 22.04 (en CI, o en local con podman):

```bash
packaging/linux/build_in_container.sh      # → dist/ubuntu-22.04/
```

Ese AppImage necesita **glibc ≥ 2.35** y libstdc++ de GCC 11 o posterior (`GLIBCXX_3.4.29`), según mide
`check_bundle.py`. Funciona en Ubuntu 22.04, Debian 12 y Fedora 36, y en sus versiones posteriores. No funciona
en RHEL/Rocky/Alma 9, que traen glibc 2.34.

El AppImage usa las librerías gráficas del sistema anfitrión (X11/xcb base, OpenGL/EGL, Wayland, fontconfig,
D-Bus, libstdc++) para que coincidan siempre con sus drivers. Las demás dependencias van dentro.

- **Windows** *(Bloque 4B, pendiente)*: el mismo spec de PyInstaller más un instalador de Inno Setup
  (`packaging/windows/installer.iss`) y un `.zip` portable.

## CI/CD *(Fase 4, pendiente)*

- `ci.yml`: `ruff` + `pytest` con PyTorch CPU en Linux, en cada push y pull request.
- `release.yml`: se lanza con tags `v*.*.*` o manualmente. Compila el AppImage (`ubuntu-22.04`) y el
  instalador/ZIP (`windows-latest`) y los publica en GitHub Releases.

## Estructura

```
CardioPyTomo/
├── CLAUDE.md                 # memoria del proyecto (arquitectura, API verificada, convenciones)
├── pyproject.toml            # metadatos, ruff, pytest
├── requirements-common.txt   # dependencias de ejecución con versión exacta
├── requirements-cpu.txt      # + PyTorch CPU (por defecto)
├── requirements-cuda.txt     # + PyTorch CUDA (opcional)
├── requirements-dev.txt      # + pytest y ruff
├── requirements-build.txt    # PyInstaller (entorno limpio .venv-build/)
├── src/cardiopytomo/
│   ├── main.py  config.py
│   ├── resources/            # icono SVG (fuente única)
│   ├── core/                 # motor científico, sin Qt
│   ├── workers/              # hilos Qt
│   └── ui/                   # ventana, pestañas y widgets PySide6
├── packaging/
│   ├── pyinstaller/          # spec, lanzador y runtime hook
│   ├── linux/                # AppImage: build_appimage.sh, build_in_container.sh, AppRun, .desktop
│   ├── licenses/             # textos LGPL-3.0 / GPL-3.0 (Qt)
│   └── check_bundle.py  collect_licenses.py  bundle_filter.py
└── tests/
```

## Privacidad de los datos

No se versiona ningún dato de pacientes. `.gitignore` excluye `local_data/`, los archivos DICOM, NIfTI y TIFF,
las exportaciones, los builds y los logs. Guarda los estudios reales siempre en `local_data/`: muchos DICOM no
tienen extensión y no los atraparía ningún patrón. En pantalla, en los logs y en el manifiesto solo aparecen
identificadores anonimizados y el hash SHA-256 de los archivos de origen.

## Créditos y licencia

- [PyTomography](https://github.com/PyTomography/PyTomography): reconstrucción tomográfica y utilidades de
  reorientación cardíaca. Si publicas resultados, cítalo como indica su documentación.
- El método de reorientación sigue a Germano et al., *J Nucl Med* (1995).
- Licencia MIT (ver [LICENSE](LICENSE)).

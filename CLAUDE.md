# CLAUDE.md — CardioPyTomo

Memoria del proyecto para sesiones de Claude Code. Léela entera antes de tocar código.

> **EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS.** Este texto exacto (`config.DISCLAIMER`)
> debe verse siempre en la barra de título/estado y escribirse en los metadatos de todo lo que se exporte
> (DICOM, NIfTI, TIFF, PNG/SVG, manifiesto JSON). Un test comprueba el texto.

## 1. Qué es

App de escritorio PySide6 (paquete `cardiopytomo`, layout `src/`) que envuelve **PyTomography 4.0** para:
importar proyecciones SPECT NM DICOM (o un volumen ya reconstruido) → reconstruir con OSEM → recortar y
segmentar el ventrículo izquierdo → reorientar a ejes cardíacos (SA/HLA/VLA) → exportar con un manifiesto de
auditoría reproducible. Replica y extiende el tutorial oficial `t_CardiacReorientation`.

Repositorio privado: https://github.com/GamezConZ/CardioPyTomo (rama `main`, remoto `origin`). Licencia MIT.

## 2. Reglas de trabajo

- **Desarrollo por fases.** Al iniciar cada fase, presentar un plan breve de archivos y esperar la confirmación
  del usuario. No adelantar trabajo de fases futuras.
- **Cierre de fase:** `ruff check .`, `ruff format --check .` y `pytest` en verde; después **sugerir** los
  comandos `git add` / `git commit` / `git push origin main` con un mensaje atómico. No hacer commit ni push
  salvo que el usuario lo pida.
- **Verificar la API antes de usarla.** Antes de escribir código que llame a `pytomography`, comprobar firmas en
  la versión instalada (`inspect.signature`, `dir()`, o leer el fuente en
  `.venv/lib/python3.12/site-packages/pytomography/`). Los tutoriales y respuestas de 3.x NO valen. La §5 está
  verificada contra 4.0.0 y la protege `tests/test_pytomography_api.py`.
- **Idioma:** código, identificadores, docstrings, logs y mensajes de commit en inglés. `README.md`,
  `CLAUDE.md` y textos de la interfaz en español (con la terminología técnica estándar: OSEM, FWHM,
  SA/HLA/VLA…).
- **Decisiones aprobadas por el usuario (2026-11-29):**
  1. Pins exactos compartidos en `requirements-common.txt`.
  2. `PySide6-Essentials` en vez de `PySide6`: prioridad a un AppImage y un instalador Windows ligeros.
  3. Idioma como se indica arriba.
  4. El colimador manual usa **nuestra propia fórmula explícita** de orificios paralelos sobre la clase pública
     `SPECTPSFMeta` (§5). **Prohibido** depender de módulos o funciones privadas de PyTomography
     (`pytomography.io.SPECT._energy`, cualquier `_nombre`): son frágiles ante parches internos y opacos para
     la trazabilidad.
- **Datos reales de destino:** Mediso Nucline DHV / InterViewXP. Su perfil y sus anomalías condicionan el
  diseño de `core/` (§8).

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Fundación: repo, entorno, verificación de API, documentación, esqueleto, tests de contrato | ✅ 2026-11-29 |
| 1 | `core/` completo + suite pytest end-to-end con el fantoma sintético y el mock Mediso | ✅ 2026-11-29 |
| 2 | UI base: `main_window`, consola de logs, `qt_workers`, `slice_viewer` con overlays, autodiagnóstico | ✅ 2026-11-29 |
| 3A | `core/pipeline.py`, tira EJEC/ELV/ELH, triplanar, informe de carga, Pasos 1–3 | ✅ 2026-11-29 |
| 3B | Pasos 4–5, receta JSON (guardar / importar / ejecutar), flujo completo | ✅ 2026-11-29 (pendiente de prueba en pantalla) |
| 4A | Cierre limpio de Qt, CLI (`--self-test --gui`, `--report`), PyInstaller, AppImage local | ✅ 2026-11-29 |
| 4B | Windows (Inno Setup, `.zip`), `ci.yml` y `release.yml` | ✅ 2026-11-29 (pendiente del primer `workflow_dispatch` en GitHub) |

Actualiza esta tabla al cerrar cada fase.

## 3. Entorno y comandos

- `.venv/` local (no versionado): Python 3.12.16, `pytomography 4.0.0`, `torch 2.15.0+cpu`, PySide6 6.12.0,
  pyqtgraph 0.14.0, pydicom 3.0.2, SimpleITK 2.5.8, nibabel 5.5.0, tifffile 2026.11.26, numpy 2.5.4,
  scipy 1.18.1. El paquete está instalado en modo editable (`pip install -e . --no-deps`). Ojo: este `.venv` tiene
  además el metapaquete `PySide6` (Addons, WebEngine), `torchvision` y `opencv`: **nunca se empaqueta desde él**.
- `.venv-build/` local (no versionado): entorno LIMPIO de empaquetado, creado solo con
  `requirements-cpu.txt` + `requirements-build.txt` (PyInstaller 6.22.3, hooks-contrib 2026.10) y
  `pip install . --no-deps` (no editable; `build_appimage.sh` lo reinstala en cada build).
- Máquina de desarrollo: GPU NVIDIA RTX 3050 (6 GB, driver 620.70), pero la torch del `.venv` es CPU-only
  (`torch.cuda.is_available() == False`). Para CUDA: `requirements-cuda.txt` (`torch==2.15.0+cu132`).
- Usa siempre el intérprete del venv:

```bash
.venv/bin/python -m pytest                       # suite completa (~2 min, 382 tests, GUI offscreen incluida)
.venv/bin/python -m pytest -m "not slow"         # sin pipelines completos (~13 s)
.venv/bin/python -m pytest -m gui                # solo tests de interfaz (offscreen)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python -m cardiopytomo                 # GUI (--log-level DEBUG para ver rutas en la consola)
.venv/bin/python -m cardiopytomo --self-test     # autodiagnóstico sin GUI (código 0 = superado)
QT_QPA_PLATFORM=offscreen .venv/bin/python -m cardiopytomo --self-test --gui   # + ventana, pasos 3–5 y cierre
packaging/linux/build_appimage.sh                # AppImage local (.venv-build/; ~4 min) → dist/
packaging/linux/build_in_container.sh            # AppImage de release en Ubuntu 22.04 (podman) → dist/ubuntu-22.04/
```

- **Comprueba siempre el código de salida de pytest**, no solo el resumen: hasta la Fase 4 la salida pasaba por
  `| tail` y ocultaba que el proceso moría con `segfault` al salir con todos los tests en verde (ver §7, «Cierre
  de Qt»). Usa `; echo $?` o `${PIPESTATUS[0]}`.

- `tests/conftest.py` fija `QT_QPA_PLATFORM=offscreen`; la fixture `pytomography_cpu` fuerza la CPU y
  restaura el dispositivo global; `phantom_study` (64³) y `small_study` (32³) cachean fantomas por sesión.
- `tests/dicom_mocks.py` escribe NM mocks: `MEDISO_INTERVIEWXP` (perfil exacto de la §8) y `WELL_FORMED`.
- Tests `realdata`: usan el estudio público del tutorial en `local_data/` (se saltan si no está):
  `.venv/bin/python -c "from pytomography import datasets; datasets.fetch('SPECT/Tc99m-Cardiac', data_dir='local_data/pytomography_data')"`.
- Dependencias: pins exactos de ejecución en `requirements-common.txt`, que incluyen `requirements-cpu.txt` y
  `requirements-cuda.txt` (estos dos solo cambian `torch`); `requirements-dev.txt` añade pytest y ruff, y
  `requirements-build.txt` fija PyInstaller (decisión D3 del 2026-11-29). Rangos compatibles en `pyproject.toml`.
  Si cambias una versión, actualiza ambos sitios y ejecuta `tests/test_pytomography_api.py`.
- Dependemos de **`PySide6-Essentials`**, no del metapaquete `PySide6` (que arrastra WebEngine y Addons y
  engorda el AppImage). Usa solo módulos de Essentials: QtCore, QtGui, QtWidgets, QtSvg, QtOpenGL,
  QtConcurrent…
- `torchvision` está en el `.venv`, pero NO es dependencia: no lo importes.

## 4. Arquitectura

```
src/cardiopytomo/
  __init__.py   __version__ (única fuente de la versión; pyproject la lee dinámicamente)
  config.py     constantes, presets, LUTs (datos puros), rutas de usuario — sin Qt ni torch
  core/         motor científico: numpy / torch / pytomography / pydicom / SimpleITK — Qt PROHIBIDO
  workers/      puente Qt ↔ core (QThread / QRunnable; señales progress, log, result, error)
  ui/           PySide6 + pyqtgraph; sin lógica científica
  main.py       punto de entrada (gui-script `cardiopytomo`, también `python -m cardiopytomo`): streams nulos de
                Windows, --self-test [--gui] [--report], cierre ordenado
  resources/    cardiopytomo.svg: icono propio, fuente única (ventana, AppImage, .ico de Windows)

core/
  __init__.py          importa PyTomography vía runtime.import_pytomography() ANTES que cualquier otro módulo
  runtime.py           importación protegida (warnings), dispositivo (use_device), memoria CUDA, versiones
  progress.py          ProgressCallback, OperationCancelled, check_cancelled, report
  models.py            dataclasses + to_dict/from_dict (recetas) + PipelineManifest/Recipe
  collimator.py        fórmula explícita de colimador (§5) y presets de PyTomography
  dicom_loader.py      inspect_nm_header → lector pytomography o fallback; load_volume
  reconstructor.py     reconstruct_osem (PSF / atenuación / scatter / OSEM / filtro posterior)
  reorienter.py        recorte (suggest_crop), máscara, estimadores de ángulos, reorient, vistas ASNC, flecha
  exporter.py          DICOM, NIfTI, TIFF float32, mosaico PNG/SVG, manifiesto (todo verificado al releer)
  synthetic_phantom.py fantoma con verdad conocida + proyecciones simuladas + estudio demo
  display.py           planos radiológicos, píxel <-> vóxel, cajas de recorte, ángulo de flecha pantalla <-> rotate_object
  privacy.py           registro de rutas sensibles y redact() (nada de rutas por encima de DEBUG)
  diagnostics.py       run_self_test(): fantoma -> OSEM -> reorientación -> exportaciones (UI y --self-test)
  pipeline.py          PipelineSession (etapas, invalidación en cascada, manifiesto, export(), write_recipe,
                       copy_source) + run_recipe / replay_recipe

ui/
  __init__.py          pg.setConfigOptions(useOpenGL=False, imageAxisOrder="row-major")
  application.py       create_application(): nombres, setDesktopFileName("cardiopytomo") (app id Wayland), icono
  icons.py             icono rasterizado con QSvgRenderer (no depende del plugin de iconos SVG)
  lifecycle.py         dispose_top_level_widgets(): cierre determinista (ver §7, «Cierre de Qt»)
  gui_check.py         mitad Qt de --self-test --gui (plataforma, icono, ventana, pasos 3–5, tira, cierre)
  logging_bridge.py    handler Qt seguro entre hilos, log rotativo en user_log_dir(), warnings, RedactingFormatter
  theme.py / state.py  temas claro/oscuro (Fusion) / SessionState (dispositivo, receta; datos en la Fase 3)
  main_window.py       pestañas, selector CPU/CUDA, consola (QDockWidget), barra de tareas con cancelar, menús
  self_test.py         diálogo del autodiagnóstico + visor de prueba (todas las interacciones sobre el fantoma)
  widgets/slice_viewer.py  ClinicalViewBox + SliceViewer
  widgets/overlays.py      crosshair, máscara, caja de recorte, flecha del ápex, ViewerGroup, bind_angle_spinbox
  widgets/log_console.py   consola técnica con filtro de nivel, copiar/guardar/limpiar
  widgets/triplanar.py     3 planos sincronizados (crosshair, recorte, máscara, LUT y niveles comunes)
  widgets/cardiac_strip.py tira EJEC/ELV/ELH (Paso 5): cuadros contiguos, etiquetas, escala común, suavizado
  widgets/report_panel.py  informe de carga legible con insignias (fallback, ROR, FFS/HFS, intensidades)
  tabs/                Pasos 1–5 (tab_import, tab_reconstruct, tab_crop_mask, tab_reorient, tab_export)
workers/qt_workers.py  TaskSignals, CoreTask (QRunnable), TaskRunner (pool de 1 hilo, cancelación, busy,
                       arranque diferido al bucle de eventos, shutdown())

packaging/
  pyinstaller/cardiopytomo.spec  --onedir, torch CPU; pytomography "pyz+py"; exclusiones medidas; bundle-manifest.json
  pyinstaller/launcher.py, rthook_cardiopytomo.py (MPLBACKEND=Agg)
  bundle_filter.py     Linux: plugins Qt sobrantes, librerías del anfitrión, ctypes inútiles, barrido DT_NEEDED
  check_bundle.py      auditoría del onedir (requeridos, prohibidos, tamaños, glibc/GLIBCXX mínimos)
  collect_licenses.py  licencias de todo lo empaquetado → licenses/ (Qt: LGPL-3.0 + GPL-3.0 de packaging/licenses/)
  linux/               build_appimage.sh, build_in_container.sh, AppRun, cardiopytomo.desktop
  windows/             installer.iss (UTF-8 con BOM), disclaimer.txt, build_windows.ps1, test_installer.ps1,
                       get_innosetup.ps1 (Inno Setup 6.7.4 por SHA-256)
  make_icons.py        .ico multirresolución desde el SVG (QtSvg + Pillow) → build/icons/cardiopytomo.ico
  release_notes.md     plantilla de las notas de la release ({version})
.github/workflows/     ci.yml (ruff + pytest, Ubuntu 22.04) y release.yml (check → linux + windows → publish)
```

- Dependencias en un solo sentido: `ui → workers → core → config`.
- `core/`, `config.py` y `__init__.py` no pueden importar `PySide6`, `shiboken6`, `pyqtgraph` ni `PyQt*`. Lo
  vigilan ruff (TID251, con per-file-ignores para `ui/`, `workers/`, `main.py` y `tests/`) y
  `tests/test_architecture.py` (análisis AST + importación en un subproceso).
- **Progreso y cancelación sin Qt:** las funciones largas de `core/` aceptan
  `progress: Callable[[float, str], None] | None` y `cancel_event: threading.Event | None`; el worker los
  traduce a señales. En OSEM se hace con un `pytomography.callbacks.Callback`: el algoritmo llama a
  `run(object, n_iter, n_subset)` tras cada subiteración (n_iter y n_subset empiezan en 0) y usa el objeto
  devuelto. Para cancelar, se lanza una excepción propia (`OperationCancelled`) desde `run`; está verificado que
  aborta OSEM.
- **Frontera de datos:** los dataclasses de `core/models.py` guardan volúmenes como `numpy.ndarray` float32,
  ejes (x, y, z) y vóxel en mm. Los `torch.Tensor` solo viven dentro de los wrappers (`reconstructor`,
  `reorienter`).
- **El estado de PyTomography es global** (`pytomography.device`, `pytomography.dtype`): solo un trabajo de
  PyTomography a la vez. El worker llama a `pytomography.set_device(...)` antes de montar el pipeline.
- **Logging:** módulo estándar `logging`, loggers `cardiopytomo.<módulo>`. En INFO van formas de tensores,
  espaciado (mm), dispositivo, tiempos y parámetros exactos; el detalle va en DEBUG. La UI añade un handler que
  alimenta la consola Glass-Box. No se usa `print` en `src/` (salvo la salida de CLI de `main.py`).
- **Auditoría:** todo parámetro aplicado (automático o manual) se guarda en los dataclasses de auditoría para
  escribirlo en `pipeline_manifest.json` y reproducirlo con «Importar Receta JSON».

## 5. PyTomography 4.0.0: API verificada (2026-11-29)

### Equivalencias con la especificación original y el tutorial 3.x

| Especificación / v3 | Real en 4.0.0 |
|---|---|
| `io.SPECT.dicom.get_projections(file, index_peak)` | `io.SPECT.read_dicom(file, energy_window=None, *, time_slot=None)` → `(proj, object_meta, proj_meta)`; `proj` es `[θ, r, z]`, o `[W, θ, r, z]` con `energy_window=None`. Los estudios gated exigen `time_slot` |
| `get_metadata(file, index_peak)` | `io.SPECT.dicom.read_metadata(file)` → `(object_meta, proj_meta)`. **Solo existe en `io.SPECT.dicom`** (no se re-exporta en `io.SPECT`). Ventanas en `proj_meta.energy_windows` (`EnergyWindow(name, ranges, photon_energy)`); `io.SPECT.dicom.print_energy_window_info(file)` |
| `index_peak` | índice entero `energy_window` |
| `get_psfmeta_from_scanner_params('SY-LEHR', energy_keV=140.5)` | `io.SPECT.collimator_psf(collimator, photon_energy, intrinsic_fwhm=0.0, *, intrinsic_fwhm_140keV=None, material='lead', shape='gaussian', min_sigmas=3)` → `SPECTPSFMeta`. Tablas: `io.SPECT.collimators()` (124 filas: `code, family, kind, hole_shape, hole_diameter, hole_length, septal_thickness…`), `io.SPECT.collimator(code)`, `io.SPECT.cameras()` (solo «Siemens Symbia T»). Los CZT de agujero cuadrado (p. ej. `GZ-LEHR`) requieren `shape='square'` |
| colimador manual | **Fórmula propia** (decisión 4 de la §2) → clase pública `SPECTPSFMeta(sigma_fit_params, sigma_fit, kernel_dimensions='2D', min_sigmas=3, shape='gaussian')`. `SPECTPSFTransform` llama a `sigma_fit(distances, *sigma_fit_params)`, con d en mm desde la cara del colimador. Física (la misma que `collimator_psf`): FWHM_geo(d) = D·(L_eff + d)/L_eff con L_eff = L − 2/μ; σ(d) = √((a·d + b)² + c²) con a = D/(L_eff·2.3548), b = D/2.3548 y c = FWHM_int/2.3548, donde FWHM_int(E) = FWHM_int(140 keV)·(E/140)^−½. μ del septo (1/mm): lo introduce el usuario o se calcula con la función **pública** `pytomography.utils.get_mu_from_spectrum_interp(csv, E)` (devuelve 1/cm, hay que dividir por 10) sobre las tablas NIST del paquete, `pytomography/data/NIST_attenuation_data/<material>.csv`. `sigma_fit` debe ser una función de módulo (no una lambda) y aceptar arrays numpy. Un test la compara con `collimator_psf` |
| `SPECTPSFTransform(psf_meta)` | igual (+ `assume_padded=True`); el `psf_operator` de v3 se eliminó |
| `SPECTSystemMatrix` | `SPECTSystemMatrix(obj2obj_transforms, proj2proj_transforms, object_meta, proj_meta, object_initial_based_on_camera_path=False)` |
| atenuación | `io.attenuation_map(source, object_meta, energy)` (1/mm, CT en HU o mapa μ) → `SPECTAttenuationTransform(mu)`; el ejemplo oficial lo pone antes del PSF: `[att, psf]` |
| scatter DEW/TEW | `io.SPECT.energy_window_scatter(proj_all[W,θ,r,z], proj_meta, peak, lower, upper=None, …)` → `additive_term` |
| `PoissonLogLikelihood(H, proj)` | `PoissonLogLikelihood(system_matrix, projections=None, additive_term=None, additive_term_variance_estimate=None)` |
| `OSEM(lik)(n_iters, n_subsets)` | igual: `__call__(n_iters, n_subsets=1, n_subset_specific=None, callback=None)`. `OSEM(lik).estimate_memory(n_subsets=…)` devuelve un informe imprimible de RAM/GPU |
| filtro gaussiano posterior | `transforms.shared.GaussianFilter(fwhm, n_sigmas=3)`, con fwhm en **mm** (`FWHM=` está deprecado). Sobre un volumen ya reconstruido es más directo `scipy.ndimage.gaussian_filter` con σ = FWHM / (2.3548 · dr) |
| `dicom.save_dcm(...)` | `io.save_dicom(image, folder, object_meta=None, *, reference=None, units=None, modality=None, slice_thickness=None, series_description='PyTomography reconstruction', series_number=1000, overwrite=False)`: enteros de 16 bits + RescaleSlope; `series_description` de 64 caracteres como máximo; `reference=file_NM` hereda paciente, estudio y frame of reference |
| NIfTI | `io.save_nifti(image, path, object_meta=None, *, units=None, description=None)`: float32, sform/qform en RAS; `description` de 80 caracteres como máximo |
| cargar un volumen reconstruido | `io.load_image(source)` → `io.Image` (`.data` numpy con ejes x, y, z; `.affine` de vóxel a LPS mm; `.voxel_size`, `.object_meta`, `.on(object_meta)`). Lee DICOM, NIfTI, NRRD e Interfile |
| dataset del tutorial | `pytomography.datasets.fetch("SPECT/Tc99m-Cardiac", data_dir=...)` → `SPECT/Tc99m-Cardiac/anonymized_file.dcm`. Por defecto va a `~/pytomography_data` (fuera del repo); para tests `realdata`, usa `local_data/` |
| dispositivo | `pytomography.set_device('cpu' \| 'cuda')`, `pytomography.device`, `pytomography.set_dtype(...)` |

### Convenciones geométricas

- Todo PyTomography 4 trabaja en **mm** (v3 usaba cm). `SPECTObjectMeta` avisa si los vóxeles parecen cm.
- Objeto `[Lx, Ly, Lz]` con `Lx == Ly`, frame `'patient'` en LPS: +x izquierda, +y posterior, +z superior.
- Proyecciones `[θ, r, z]`: β = 0 es el detector anterior, β = 90 está a la derecha del paciente, β crece en
  sentido antihorario visto desde los pies y las filas z van de pies a cabeza.

### `pytomography.utils.cardiac_spect` (si hay dudas, lee el fuente)

- `get_mask(object, lowerThreshold, upperThreshold)` → 1 donde `lower·max < v < upper·max`. Emite un
  `UserWarning` inocuo (copy-construct de un tensor): fíltralo en el wrapper.
- `get_shift_values(slice2d)` → `(slice_desplazado, shift_eje0, shift_eje1)`, con los shifts como tensores 0-D
  en CPU. El centro del corte es `shape / 2`.
- `shift_object(object, tx, ty, tz)`: **su semántica cambió en 4.0** (antes tx y ty iban intercambiados).
  Muestrea en `(i+tx, j+ty, k+tz)`, así que el contenido se mueve `(-tx, -ty, -tz)`. El tutorial llama a
  `shift_object(obj, -tx, -ty, -tz)` con `tx, ty` del corte axial `[:, :, k]` y `tz` del segundo shift del corte
  sagital `[i, :, :]`.
- `get_angle(slice2d, angle_range)`: el kwarg antiguo `angle_range_degrees` se renombró. Toma columnas = x y
  filas = y, prueba rectas por `(N0//2, N1//2)` con pendiente `tan θ` y devuelve el θ (en grados) con menor suma
  de distancias perpendiculares a los píxeles no nulos. `angle_range` es un tensor en el dispositivo del corte.
- `rotate_object(object, transaxial_angle, transsagittal_angle)`: hace `scipy.ndimage.rotate` con axes=(1, 0) y
  luego con axes=(2, 0), spline cúbico y `reshape=False`. **Siempre corre en CPU (scipy)**, aunque haya CUDA.
  Después hay que hacer `clamp(min=0)` por el overshoot del spline.
- `plot_arrow(image, angle)` usa **otra convención** (ángulo horario desde arriba) y llama a `plt.show()`. No lo
  uses en la app: reimplementa la flecha en pyqtgraph con su misma geometría,
  `end = (cx + L·sin a, cy − L·cos a)`.
- `create_circular_mask(h, w, radius)` → bool. `masking(object, radius)` aplica tres cilindros, uno por eje.
- Valores del tutorial (Tc99m-Cardiac, Siemens, SY-LEHR, OSEM 4×8): `recon[:, :, 30:45]`,
  `get_mask(0.55, 0.9)`, corte axial `[:, :, 7]` y sagital `[40, :, :]`, rangos `linspace(240, 270, 100)` y
  `linspace(335, 355, 100)`, `rotate_object(shifted, axial, sagittal)` sin transformar los ángulos,
  `clamp(min=0).permute(2, 1, 0)` y `masking(radius=10)`. Vistas del tutorial: «VLA» `t[7, :, :]` con
  flip(0) y `.T`; «HLA» `t[:, 32, :]` con flip(0, 1); SA `t[:, :, 32]` con flip(0). **Esos nombres están
  intercambiados respecto a ASNC** y su SA tiene el septo a la derecha: la app usa ASNC (ver más abajo).

### Semántica verificada de los ángulos y limitación de `get_angle` (Fase 1, 2026-11-29)

- **Qué hace `rotate_object(A, S)`** (verificado con una varilla trazadora, error < 0.2°): lleva la dirección
  del ápex d = (dx, dy, dz) (ejes de índice) a **−x** cuando A = atan2(dy, −dx) y
  S = atan2(dz, √(dx² + dy²)). A es el ángulo horario desde arriba (convención de `plot_arrow`) del ápex en el
  corte axial (filas x, columnas y); S es el mismo ángulo en el plano **x–z** (filas x, columnas z) del volumen
  ya rotado axialmente, no en el corte y–z que mide el tutorial. Tras `permute(2, 1, 0)` el eje largo queda en
  el último eje (SA = `t[:, :, k]`, del ápex a la base). Implementado en
  `reorienter.angles_from_apex_direction` y su inversa; es la base del ajuste manual y de la flecha de la UI.
- **`get_angle` no es un estimador robusto del eje largo:** minimiza la suma L1 de distancias perpendiculares
  desde una recta que pasa por el centro; en cortes huecos (anillo o U) ese mínimo se va hacia la diagonal.
  Además devuelve el ángulo de una *recta* (α_flecha = φ + 90°), no el de la flecha. Con el propio dataset del
  tutorial devuelve **los extremos de los rangos** (240.0° y 355.0°; sin restringir: 18.4° y 26.6°), es decir,
  son los rangos elegidos a mano los que fijan el resultado. `test_realdata.py` lo deja fijado.
- Por eso hay dos estimadores: `tutorial` (réplica exacta; se marca `reliable=False` si cae en un extremo) y
  `principal_axis`. Este último hace una PCA del **VI relleno**: la mayor componente conexa de la máscara más su
  envolvente convexa (`fill_convex_hull`), es decir, miocardio + cavidad. El ápex es el extremo que se estrecha.
  Informa de su anisotropía (λ1/λ2) y se marca no fiable si es < 1.5.
- Medido el 2026-11-29: en fantomas reconstruidos (4 orientaciones), el error del ápex es de 0.4–1.3° con el VI
  relleno, frente a 2.3–2.8° con solo la pared; la ponderación por intensidad no mejora. En el estudio Mediso
  real, la anisotropía pasa de 1.46 (pared) a 1.61 (relleno) y los ejes largos quedan visiblemente mejor
  alineados. En el dataset del tutorial (vóxeles de 6.6 mm) la pared sola da ~1.35.
- Por defecto: `principal_axis` en `config.DEFAULT_ANGLE_METHOD` desde la Fase 3 (decisión de la §9).

### Recorte automático sugerido (`reorienter.suggest_crop`)

El foco extracardíaco (vesícula, intestino) puede ser varias veces más intenso que el miocardio, así que un
umbral sobre el máximo global no aísla el corazón. La regla aprovecha que la adquisición cardíaca centra el
corazón en z:
1. Se busca solo en la mitad central de los cortes en z (`AUTO_CROP_Z_FRACTION = 0.5`).
2. Se umbraliza al 50 % del máximo de esa región (`AUTO_CROP_THRESHOLD`) y se toma la mayor componente conexa.
3. El recorte es su caja envolvente más 4 vóxeles (`AUTO_CROP_MARGIN`).

Devuelve un `CropSuggestion` y será el botón «Recorte automático sugerido» del Paso 3.

### Vistas cardíacas: convención ASNC (`reorienter.cardiac_views`)

Tras `reorient`, `t[a0, a1, a2]` tiene a0 inferior→anterior (el superior del paciente rotado), a1
lateral→septal (la perpendicular al eje largo en el plano axial, hacia la derecha del paciente) y a2
ápex→base. Las vistas son:

| Vista | Expresión | Orden de cortes | Bordes de la imagen |
|---|---|---|---|
| SA | `sa[k] = t[::-1, ::-1, k]` | ápex → base | anterior arriba, inferior abajo, septo izquierda, lateral derecha |
| VLA | `vla[i] = t[::-1, n1-1-i, ::-1]` | septal → lateral | anterior arriba, inferior abajo, base izquierda, ápex derecha |
| HLA | `hla[j] = t[j, ::-1, :].T` | inferior → anterior | ápex arriba, base abajo, septo izquierda, lateral derecha |

Lo verifica `test_asnc_orientation_with_anatomical_markers`, con marcadores en la pared anterior (el superior
del paciente proyectado), el septo (hacia la derecha del paciente) y el ápex del fantoma. `CardiacViews.orientation`
lleva estas etiquetas para la UI y el mosaico.

### Efectos secundarios que hay que gestionar

- `import pytomography` ejecuta `warnings.simplefilter("ignore")` si `sys.warnoptions` está vacío, lo que
  **silencia todos los warnings del proceso**, incluidos los nuestros. Resuelto en `core/__init__.py`: importa
  PyTomography dentro de `warnings.catch_warnings()` (`runtime.import_pytomography`). Por eso ningún módulo
  fuera de `core/` debe importar `pytomography` antes que `cardiopytomo.core`. La UI llamará a
  `runtime.configure_warning_capture()` (`logging.captureWarnings(True)`). Hay un test que vigila el efecto.
- Al importarse, imprime en stderr un aviso de dispositivo (p. ej. «WARNING: this machine has an NVIDIA
  GPU…»). No se puede desactivar; nuestro log debe registrar el dispositivo efectivo.

## 6. Privacidad y datos

- Los datos reales van **solo** en `local_data/` (ignorado). `.gitignore` excluye `*.dcm`, `*.ima`,
  `*.nii(.gz)`, `*.nrrd`, `*.tif(f)`, `pipeline_manifest.json`, `build/`, `dist/`, `*.AppImage` y logs. Muchos
  DICOM no tienen extensión: nunca los copies fuera de `local_data/`.
- Antes de proponer un commit, revisa `git status` para confirmar que no entra ningún dato médico ni binario.
- En la UI, los logs y el manifiesto, muestra solo un ID anonimizado (hash corto) y el SHA-256 del archivo
  fuente. Nunca el nombre, el ID ni la fecha de nacimiento del paciente.
- **Decisión del usuario (2026-11-29):** por encima de DEBUG, los logs muestran solo el ID anonimizado, nunca
  nombres de archivo ni rutas. Nombres y rutas quedan solo en DEBUG y en el manifiesto local.
  - En `core/`, los mensajes INFO usan `acquisition.anonymized_id` y las rutas van en `logger.debug`.
  - Todo archivo o carpeta que la app abre o escribe se registra con `privacy.register_sensitive_path`, y
    `RedactingFormatter` (consola y archivo) lo enmascara en cualquier mensaje por encima de DEBUG, también en
    trazas y en mensajes de terceros.
  - Los avisos de PyTomography que incluyen la ruta se guardan con `<source>`.
  - Lo cubren `tests/test_privacy.py` y `tests/test_logging_console.py`.

## 7. Convenciones de código

- **UI (Fase 2):**
  - Renderizado pyqtgraph 2D sin OpenGL, y solo módulos de PySide6-Essentials (QtCore, QtGui, QtWidgets,
    QtSvg). Lo verifica `test_architecture.py`.
  - Ratón en el visor: rueda = corte; Ctrl+rueda = zoom; arrastre izquierdo = desplazar (los overlays tienen
    prioridad); arrastre derecho = ventana/nivel; doble clic, `R` o el botón ⟲ = restablecer encuadre y
    ventana/nivel.
  - Las actualizaciones programáticas de los overlays nunca emiten las señales de usuario, así que los enlaces
    en los dos sentidos (crosshair, recorte, flecha ↔ spinbox) no hacen eco.
  - El ángulo de la flecha es siempre el de `rotate_object`, convertido desde la pantalla con `core/display.py`.
    La flecha nace en el centro de la imagen (donde `shift_object` deja el corazón), mide el 30 % del lado menor,
    lleva una línea guía discontinua a lo largo del eje y su asa mide 16 px de pantalla.
  - **Coordenadas de datos = píxeles de la imagen** (el píxel (fila, col) cubre `[col, col+1) × [fila, fila+1)`,
    con transformación identidad del `ImageItem`). Nunca uses `ImageItem.setRect`: llamado antes del primer
    `setImage`, escala por el tamaño nuevo (×64) y colapsa etiquetas y flechas en la esquina (bug corregido el
    2026-11-29). La relación de aspecto en mm la da `ViewBox.setAspectLocked(ratio=col_mm/row_mm)`.
  - Los tests de la UI deben comprobar también la **geometría en pantalla** (coordenadas de escena), no solo las
    coordenadas de datos: `test_slice_viewer.py` lo hace para etiquetas, flecha y arrastres.
  - **Suavizado visual:** `set_display_smoothing()` amplía la imagen ×4 con `upsample_for_display` y le aplica la
    escala inversa (los overlays no se mueven, verificado en pantalla). Solo existe en la visualización y en el
    mosaico; las funciones de exportación cuantitativa no tienen parámetro de suavizado (test en `test_pipeline`).
  - **Ventana por defecto:** del mínimo (o 0) al percentil 99.5 de los valores positivos (`display.default_window`),
    porque los focos extracardíacos pueden ser 6 veces el miocardio. El Paso 3 ajusta la ventana al máximo dentro
    del recorte sugerido. La tira del Paso 5 usa la escala común 0 → máximo del volumen reorientado (QGS).
  - **Estado:** las pestañas reciben `(SessionState, TaskRunner)`. Toda mutación pasa por `SessionState`, que emite
    una señal por etapa e `invalidated` con lo descartado; la ventana habilita cada pestaña según sus entradas.
  - Tests GUI sin `pytest-qt`: `tests/qt_helpers.py` (`wait_until`, `SignalRecorder`), fixture `qapp`
    offscreen y `qsettings` en un INI temporal (nunca las preferencias reales del usuario). Para comprobar
    visibilidad usa `isVisibleTo(parent)`: `isVisible()` es falso en un widget que nunca se ha mostrado y deja
    pasar errores de maquetación.
  - **Cierre de Qt (Fase 4A, verificado con gdb):** al salir, el `atexit` de PySide6
    (`destroyQCoreApplication`) borra los objetos Qt que Python aún retiene; un widget retenido por una conexión
    a un `lambda` que captura `self` (invisible para el `gc`) revienta en `QObject::~QObject`, y una escena de
    pyqtgraph destruida en la cascada C++ de su widget revienta en `QGraphicsScene::clear`. Síntoma: `segfault`,
    `bus error` o `corrupted double-linked list` DESPUÉS de una ejecución correcta. Reglas:
    - `ui/lifecycle.dispose_top_level_widgets()` cierra primero cada `pg.GraphicsView` (su `close()` vacía la
      escena desde Python) y luego hace `deleteLater` + `sendPostedEvents(DeferredDelete)` + `gc.collect()`
      con la `QApplication` viva. Lo llaman `run_gui` (tras `exec()`), `--self-test --gui` y los tests (fixture
      autouse `_dispose_qt_widgets` y teardown de `qapp`).
    - Orden en `run_gui`: `aboutToQuit` → `LoggingSetup.close()` (idempotente: quita handlers y desconecta la
      consola); `closeEvent` → `TaskRunner.shutdown()` (cancela y ESPERA: nunca queda un hilo vivo); tras
      `exec()` → `dispose_top_level_widgets()` → `app.shutdown()`.
    - Los `QObject` sin padre creados por la app llevan padre (`SessionState(parent=self)` en `MainWindow`); en
      los tests, el fixture que los crea los borra (`ui_env`).
    - `TaskRunner.submit()` arranca la tarea con `QTimer.singleShot(0)`: una señal encolada solo llega a los
      slots conectados al emitirla, y una tarea instantánea podía terminar antes de que el llamador conectara.
  - **Recetas y Pasos 4–5 (bloque 3B):**
    - La receta es el `pipeline_manifest.json` de los pasos hechos (`PipelineSession.write_recipe`, que la relee
      y verifica). «Importar receta JSON» rellena los controles de cada pestaña (`recipe_changed`).
    - «Ejecutar receta» llama a `replay_recipe` en el `TaskRunner`: trabaja sobre `copy_source()` (misma fuente;
      se recarga si la receta trae otra orientación o ROR) y conserva los ajustes manuales de ángulo como deltas
      sobre la estimación automática. Al terminar, `SessionState.replace_pipeline` adopta la sesión nueva y emite
      todas las señales.
    - Paso 4: las notas de fiabilidad de `core/` siguen en inglés en logs y manifiesto; la UI las traduce con
      `tab_reorient.translate_note`. La fila de comparación con/sin máscara solo ocupa altura cuando se muestra.
    - Paso 5: la exportación usa `PipelineSession.reoriented_volume` (con máscara circular si se aplicó). Las
      filas de la tira tienen altura fija igual a su contenido (`_balance_rows`, recalculada al redimensionar), así
      que no hay bandas negras entre filas; el espacio sobrante queda debajo.

- Python ≥ 3.11, `from __future__ import annotations`, type hints completos y docstrings estilo Google
  (Args / Returns / Raises; ruff `D` con `convention = "google"`).
- ruff es el linter y el formateador (configuración en `pyproject.toml`): el formateador parte el código a
  110 caracteres y E501 tolera prosa (docstrings, f-strings largas) hasta 120. Los dataclasses de parámetros
  congelados son valores por defecto válidos (`flake8-bugbear.extend-immutable-calls`).
- Estado en dataclasses (`slots=True`); los parámetros, inmutables (`frozen=True`).
- Tests con pytest y los marcadores `slow`, `gui` y `realdata` (este se salta si no hay dataset en
  `local_data/`). `tests/test_pytomography_api.py` es el contrato con PyTomography: si falla tras actualizar la
  librería, revisa la §5 antes de tocar los wrappers.
- Commits con Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `build:`, `ci:`, `chore:`), uno por
  fase o bloque coherente.

## 8. Datos reales de destino: Mediso Nucline DHV / InterViewXP

Los sinogramas crudos con los que se trabajará tienen este perfil. `core/` debe soportarlo de forma nativa, y
`tests/` lo reproduce con un DICOM mock.

### Perfil DICOM

| Campo | Valor |
|---|---|
| Modality / ImageType | `NM` / `ORIGINAL\PRIMARY\TOMO\EMISSION` |
| Matriz / frames / píxel | 64 × 64, `NumberOfFrames` 32, uint16 |
| PixelSpacing / ZoomFactor | 5.31 × 5.31 mm / 1.7778. PixelSpacing ya incluye el zoom: no se multiplica; ZoomFactor solo se registra. En el archivo real el ZoomFactor está **dentro de los ítems de `DetectorInformationSequence`**, no en el nivel superior |
| Radionúclido / ventanas | `^99m^Technetium`; 1 ventana de 126–154 keV; sin ventanas de scatter ni CT |
| Órbita | 180°, `StartAngle` 225°, `AngularStep` 5.625°, `RotationDirection` CW, STEP AND SHOOT, `NumberOfRotations` 1, `NumberOfFramesInRotation` 32 |
| Detectores | `NumberOfDetectors` 2, pero `DetectorVector` = 32 unos: un único detector «virtual» de 32 vistas. `DetectorInformationSequence` tiene 2 ítems **sin** `StartAngle` ni `RadialPosition` (están en `RotationInformationSequence`) |
| Fabricante | `Manufacturer` = `MEDISO`, `ManufacturerModelName` = `NUCLINE`, `SpecificCharacterSet` = `ISO_IR 192` |
| Posición | recumbent, supine, feet-first (FFS), vía `PatientGantryRelationshipCodeSequence` (0054,0414) |
| Colimador | `CollimatorGridName` = `LEHR`; `CollimatorType` (0018,1181) y `FocalDistance` (0018,1182) vacíos. En la tabla de PyTomography corresponde a `ME-LEHR` (Mediso Nucline Spirit DH-V: D 1.5 mm, L 35 mm, septo 0.16 mm, hexagonal) |

Anomalías:
- `RadialPosition` (0018,1142) = 0.
- `ImagePositionPatient` (0020,0032) e `ImageOrientationPatient` (0020,0037) vacíos en
  `DetectorInformationSequence`.
- `LargestImagePixelValue` (0028,0107) no es fiable (p. ej. 60 en cabecera frente a 653 reales).

### Comportamiento verificado de PyTomography 4.0.0 con este perfil (mock, 2026-11-29)

- Con IPP/IOP vacíos, `read_dicom` y `read_metadata` lanzan **`TypeError`** («'NoneType' object is not
  iterable»), no `ValueError`. Si la IOP existe pero su fila no coincide con (cos β, −sin β, 0) en el primer
  β, lanzan `ValueError`.
- `RadialPosition = 0` **no** da error: llega a `proj_meta.radii` como 0 y el PSF se modelaría mal. Hace falta
  ROR manual en las dos rutas de carga.
- Con un solo valor en `DetectorVector`, PyTomography usa 1 detector con `NumberOfFramesInRotation` vistas e
  ignora `NumberOfDetectors`.
- Ángulos: β = (StartAngle + s·step·k + 180) mod 360, con s = +1 para `CC`/`CCW` y −1 para `CW`, y las vistas
  se ordenan por β. Para 225° CW × 32 × 5.625° sale β ∈ [230.625°, 360°) ∪ [0°, 45°]: OAD 45° → anterior → OAI
  → lateral izquierdo → OPI 45°, la órbita cardíaca estándar. PyTomography solo ha validado esta convención con
  datos FFS (y avisa con otras posiciones), que es nuestro caso.
- La regla de fabricante `mediso-nm-projection` está marcada `unverified` en PyTomography («Code branch only;
  no local data») y emite `UnverifiedVendorRule`. Nuestros datos Mediso no están validados por la librería.
- `io.SPECT.dicom.patient_position(ds)` devuelve `'FFS'` a partir de los `CodeMeaning`; solo mira el texto, no
  el `CodeValue`.
- `io.save_dicom` / `io.save_nifti` con `SPECTObjectMeta(frame='scanner')` sintetizan IPP, IOP, PixelSpacing,
  SliceThickness y SpacingBetweenSlices a partir de `object_meta.affine`. SimpleITK lee ambos formatos con
  espaciado y origen correctos, e `io.load_image` hace round-trip.
- μ del plomo a 140.5 keV con las tablas NIST del paquete: 2.834 mm⁻¹ (tungsteno: 5.291 mm⁻¹).

### Requisitos de diseño para `core/` (Fase 1)

1. **`dicom_loader.py` tolerante.** Validar la cabecera ANTES de llamar a PyTomography (no basta con capturar
   `ValueError`). Si IPP/IOP son válidos y coherentes, ruta `pytomography`. Si no, ruta `fallback` con pydicom,
   que construye `SPECTObjectMeta` (frame `'scanner'`, centro (0, 0, 0)), `SPECTProjMeta` y el tensor
   `[θ, r, z]` en mm, con la misma convención de ángulos y orden por β que PyTomography. Si la ruta
   `pytomography` falla, se reintenta con `fallback` y se registra la causa. Cada valor completado o asumido
   (ROR, centro, frame, orientación de filas y columnas) va al log y al informe de carga, que se guarda en el
   manifiesto.
2. **Orientación sin IOP:** es una suposición explícita y configurable (invertir r / invertir z), registrada
   como «asumida». **Validada el 2026-11-29** con un estudio real (ver más abajo): `flip_r=False`, `flip_z=True`.
3. **Ángulos** desde `StartAngle`, `AngularStep`, `NumberOfFramesInRotation` y `RotationDirection`
   (`CW`/`CC`/`CCW`), contando los detectores con `np.unique(DetectorVector)`. Si `step × vistas ≠ ScanArc`, se
   avisa; si `frames ≠ ventanas × slots × detectores × vistas`, se lanza un error.
4. **Posición del paciente** (HFS/FFS/…) desde (0054,0414) y (0054,0410/0412), por `CodeValue` y por
   `CodeMeaning`, con `PatientPosition` como alternativa. Se guarda en el estudio y en el manifiesto; si no es
   FFS, se emite el mismo aviso que PyTomography.
5. **Intensidades** (mín., máx., suma, percentiles) siempre desde el array real, nunca desde (0028,0107). Si la
   cabecera discrepa, se registra.
6. **Reconstructor:** si los radios son ≤ 0 o faltan, se usa un ROR manual en mm (`DEFAULT_ROR_MM = 230.0`).
   Opción de reconstruir sin PSF. Presets de `io.SPECT.collimator_psf` más el modo manual con fórmula propia
   (§5), con un preset orientativo y editable para Mediso LEHR. Higiene de memoria en GPU (RTX 3050, 6 GB):
   `torch.no_grad()`, devolver `.detach().cpu().numpy()`, `del` de los tensores intermedios y
   `torch.cuda.empty_cache()` si se usó CUDA.
7. **Exportador:** el `object_meta` siempre es válido (sin geometría del paciente: frame `'scanner'`, centro en
   el origen). Tras exportar, se comprueba con pydicom y SimpleITK que IPP, IOP y espaciado se leen bien. Los
   campos binarios ASCII (descripción NIfTI, 80 bytes) usan el descargo en ASCII («-» en vez de «—»).
8. **Tests:** un mock DICOM con exactamente este perfil debe cargar, reconstruir con OSEM y exportar sin
   fallos.

Estado: los 8 requisitos están implementados en la Fase 1 y cubiertos por tests (`test_dicom_loader.py`,
`test_reconstructor.py`, `test_exporter.py`, `test_pipeline_e2e.py`). El lector `fallback` reproduce bit a bit
las proyecciones, ángulos y radios del lector de PyTomography en un archivo bien formado. En DICOM, el descargo
va en ASCII (`DISCLAIMER_ASCII`): el «—» no se puede codificar en Latin-1, el juego de caracteres por defecto.

### Validación con un estudio real Mediso (2026-11-29)

Estudio Mediso Nucline / InterViewXP, FFS, en `local_data/` (nunca se versiona; las salidas de QC van a
`local_data/qc_mediso/`). Aquí no se anota ningún dato del paciente.

- **Carga:** ruta `fallback` (IPP/IOP vacíos), ROR completado a 230 mm, un detector virtual de 32 vistas, FFS
  leído de los códigos y LargestImagePixelValue muy por debajo del máximo real (avisado).
- **`flip_r=False` y `flip_z=True` VALIDADOS** por el usuario:
  - En las proyecciones, el VI queda por encima de la actividad abdominal.
  - En la vista anterior (β = 0°) el corazón aparece a la izquierda del paciente, y en el lateral izquierdo, anterior.
  - En la OAI 45° se ve el anillo del VI.
  - En la reconstrucción, el VI es superior y anterior-izquierdo y el foco abdominal, inferior-derecho.
- El foco abdominal es unas 6 veces más intenso que el miocardio, lo que motivó `suggest_crop`.
- `principal_axis` sobre el VI relleno da una anisotropía de 1.61 (fiable) y vistas ASNC coherentes. Queda
  una inclinación residual pequeña, que se resuelve con el ajuste manual de la UI.

## 9. Pendientes para las fases siguientes

- **Decisión del usuario (2026-11-29), Paso 4 de la UI:**
  - El estimador predeterminado será **`principal_axis`**, con un selector para cambiar a **`tutorial`** (réplica
    exacta del notebook) o a **ajuste manual**.
  - El aviso de fiabilidad se muestra siempre (`AngleEstimate.reliable` / `notes`: anisotropía < 1.5 o ángulo
    en un extremo del rango).
  - La flecha axial va sobre el corte axial desplazado. La flecha sagital va sobre el corte posterior a la
    rotación axial (`reorienter.axial_rotated_reference`), que es el plano x–z real donde actúa
    `rotate_object`.
  - Hecho en la Fase 3: `config.DEFAULT_ANGLE_METHOD = "principal_axis"`.
- ~~Fase 3~~: implementada (bloques 3A y 3B); ver «Recetas y Pasos 4–5» en la §7.
- **Fase 4A (2026-11-29), lecciones del empaquetado (PyInstaller 6.22.3):**
  - PyTomography abre sus tablas con `os.path.join(dirname(__file__), "..", "data")` (`io/_hu.py`,
    `io/SPECT/_energy.py`). Dentro del PYZ ese directorio no existe en disco y en Linux la ruta con `..` falla:
    el spec la recoge como `module_collection_mode={"pytomography": "pyz+py"}`. El autodiagnóstico lo comprueba
    («data tables»: ME-LEHR, μ del plomo 2.834 mm⁻¹ y la ruta relativa de la librería).
  - Exclusiones MEDIDAS (`test_no_excluded_module_is_imported_at_run_time` importa la app en un subproceso):
    numba, llvmlite, pandas, cv2, rt_utils, spectarf, torchrbf, torchvision, sympy, networkx y los módulos Qt
    no usados. `torch.testing._internal` NO se puede excluir: torch 2.15 lo importa al arrancar
    (`torch.utils.checkpoint`).
  - En Fedora, el plugin `platformthemes/libqgtk3.so` arrastraba GTK/GDK/Pango/Cairo/glycin/TinySPARQL, los
    plugins vnc/tuio arrastraban QtNetwork + Kerberos + un segundo OpenSSL, y una referencia `ctypes` de torch,
    el runtime HIP de AMD. `packaging/bundle_filter.py` los quita (83 binarios) y deja en el anfitrión X11/xcb
    base, GL/EGL, Wayland, fontconfig/freetype, D-Bus y libstdc++/libgcc_s (lista de exclusión de AppImage).
  - `--self-test` no carga Qt: los smoke tests usan también `--self-test --gui` con `QT_QPA_PLATFORM=offscreen`.
  - Herramientas fijadas: appimagetool 1.9.1 y runtime tipo 2 `20251108`, por versión y SHA-256 (coinciden con
    el `digest` publicado por GitHub). appimagetool necesita el comando `file` (no viene en `ubuntu:22.04`).
  - Medido (2026-11-29): directorio de 1,1 GB (torch 507 MB, SimpleITK 259 MB, Qt 95 MB) → AppImage de 299 MB.
    En Fedora 45 la glibc mínima sale 2.44 (solo validación local); en Ubuntu 22.04
    (`build_in_container.sh`), **2.35** y `GLIBCXX_3.4.29`: Ubuntu 22.04+, Debian 12+ y Fedora 36+, pero no
    RHEL 9 (2.34).
  - Datos que PyInstaller no ve: `pydicom/data/urls.json` (pydicom lo lee al importarse) y
    `awkward_cpp/lib/libawkward-cpu-kernels.so` (`ctypes`, vía uproot → PyTomography). El spec los incluye y
    `check_bundle.py` los exige; los smoke tests sobre el ejecutable congelado los detectaron.
  - `COLLECT` crea los enlaces de nivel superior (`libQt6X.so.6 -> PySide6/Qt/lib/...`) DESPUÉS del filtro,
    también para las librerías quitadas: el spec borra los enlaces colgantes y `check_bundle.py` los prohíbe.
  - Podman sin root: el `root` del contenedor ES el usuario del anfitrión; un `chown` a su UID dentro del
    contenedor deja los archivos a nombre de un subuid. `build_in_container.sh` usa `0:0` en ese caso (si
    ocurre, se arregla con `podman unshare chown -R 0:0 <ruta>`).
- **Fase 4B (2026-11-29), Windows y GitHub Actions:**
  - CI: los tests GUI usan `QT_QPA_PLATFORM=offscreen` y necesitan fuentes (`fonts-dejavu-core`) y las librerías
    de sistema de Qt (`libegl1`, `libgl1`, `libxkbcommon0`, `libxcb-cursor0` y demás `libxcb-*`,
    `libfontconfig1`, `libdbus-1-3`). El job de release las instala también para que PyInstaller empaquete las
    utilidades xcb. Reproducir el job en un contenedor `ubuntu:22.04` (Python 3.12 de deadsnakes) antes de
    subirlo detectó los dos fallos de la línea siguiente.
  - **Máquinas sin GPU** (los runners): al importarse, PyTomography imprime por **stdout** «PyTomography did not
    find a GPU…» (con GPU NVIDIA el aviso empieza por `WARNING` y va a stderr). Un test que compare la salida
    de un subproceso debe mirar la última línea.
  - Acciones fijadas por SHA de commit (verificadas con la API el 2026-11-29): checkout v7.0.1, setup-python
    v7.1.0, upload-artifact v7.0.2, download-artifact v8.0.2 (todas `node24`). Permisos: solo lectura por
    defecto; los cuatro jobs de `release.yml` tienen `contents: write`, pero `GH_TOKEN` solo se da a los pasos
    `gh release` (lo vigila `test_release_workflow`).
  - Inno Setup 6.7.4 desde la release oficial de jrsoftware/issrc, fijado por SHA-256 (Chocolatey no tiene esa
    versión; la serie 7.x existe, pero el `.iss` está escrito para la 6). `installer.iss` y `disclaimer.txt`
    van en UTF-8 **con BOM** (el «—» del descargo); los `.ps1`, en **ASCII** (Windows PowerShell 5.1 lee los
    scripts sin BOM como ANSI).
  - `.exe` sin consola: los smoke tests usan `--report` y `Start-Process -PassThru` con `WaitForExit(timeout)`:
    un error no capturado de un ejecutable sin consola abre un diálogo que esperaría un clic indefinidamente.
  - El desinstalador de Inno se relanza desde una copia temporal y vuelve enseguida: `test_installer.ps1`
    espera a que desaparezcan los archivos.
  - Recurso de versión del `.exe` (`VSVersionInfo` en el spec, con el descargo en `Comments`), validado en
    Linux sustituyendo `win32api`.
  - **Cuota de *artifacts* (500 MB en un repositorio privado con el plan Free) frente a ~1 GB de paquetes por run:**
    los jobs `linux` y `windows` suben sus paquetes ya probados directamente al borrador de la release
    (`gh release upload --clobber`, con 3 intentos), que no cuenta en esa cuota. Solo los `SHA256SUMS` viajan
    como *artifacts* (`sha256sums-linux` y `sha256sums-windows`). `publish` descarga los paquetes del borrador,
    los verifica con esas sumas, sube el `SHA256SUMS` unificado, comprueba que el borrador tiene exactamente
    esos 4 archivos y solo publica en los runs de tag (`GITHUB_EVENT_NAME == push`).
  - Runs manuales: borrador temporal **`ci-test`**, que `check` borra y recrea en cada run (prerelease, con
    `--target` al commit). Nunca se publica, así que el tag `ci-test` no llega a existir. Los runs manuales
    comparten el grupo de concurrencia `release-ci-test`. Se prueba con
    `gh release download ci-test --dir dist/ci-run` y se borra con `gh release delete ci-test --yes`.
    La lógica bash de `check` y `publish` se probó en local con un `gh` simulado (borrador nuevo y reutilizado,
    paquete corrupto, asset sobrante, release ya publicada, tag distinto de `__version__`).
  - No validado en local: actionlint, el análisis de los `.ps1` con `pwsh` (el test se salta sin `pwsh`; en
    los runners de GitHub sí corre) ni la compilación del `.iss`. Los valida el primer `workflow_dispatch`.
- ~~Vistas ASNC~~ y ~~validación de los volteos Mediso~~: cerrados el 2026-11-29 (§5 y §8).
- **GPU:** el test CUDA se salta con la torch CPU del `.venv`; ejecutarlo con `requirements-cuda.txt` en la
  RTX 3050 antes de la Fase 4.

## 10. Requisitos de la Fase 3 (usuario, 2026-11-29)

### Estándar visual del Paso 5 y del mosaico exportado

- **Filas, en este orden y con nombres en español:**
  1. **EJEC (SA):** ápex → base, anterior arriba, septo a la izquierda.
  2. **ELV (VLA):** septal → lateral, anterior arriba, ápex a la derecha.
  3. **ELH (HLA):** inferior → anterior, ápex arriba, septo a la izquierda.

  Las orientaciones son las ASNC de `reorienter.cardiac_views` (§5).
- **LUT clínico `Cool` (estilo QGS):** negro → verde/turquesa oscuro → azul/violeta → magenta → naranja →
  amarillo. Está disponible en todos los visores y es el predeterminado del Paso 5 y del mosaico PNG/SVG.
- **Tira compacta:**
  - Filas contiguas de cortes seleccionables (inicio, fin y paso; de 8 a 12 cortes por fila) sobre fondo negro
    puro, sin márgenes entre cuadros.
  - Cada cuadro lleva una etiqueta discreta en su esquina superior izquierda (`6 EJEC`, `20 ELV`, `17 ELH`).
- **Suavizado visual (interpolación):**
  - Casilla «Suavizado visual (interpolación)» que solo afecta a la pantalla y al mosaico PNG/SVG.
  - Las exportaciones cuantitativas (DICOM, NIfTI, TIFF float32) **nunca** se interpolan ni cambian por esta
    opción, y un test lo garantiza.

### Requisitos por pestaña

1. **Importación y QC:**
   - Admite DICOM NM, un volumen ya reconstruido (DICOM/NIfTI, que salta el Paso 2) o el fantoma sintético.
   - Muestra el `LoadReport` de forma legible: fallback, RadialPosition = 0, FFS/HFS y avisos de intensidad.
   - Ofrece controles `flip_r`/`flip_z`, cine de proyecciones y sinograma.
2. **Reconstrucción OSEM:**
   - Sugiere `ME-LEHR` con Mediso + LEHR y destaca el ROR manual cuando la cabecera trae 0.
   - Modos de colimador: preset, manual y sin PSF.
   - Aviso visible si los subconjuntos no dividen las vistas, sugiriendo divisores (4, 8… para 32).
   - Filtro gaussiano en mm y exportación de la reconstrucción transaxial cruda.
3. **Triplanar, recorte y máscara:**
   - Triplanar sincronizado con la caja de recorte ligada a `CropBox`.
   - Botón «Sugerir recorte automático» (`suggest_crop`).
   - Máscara semitransparente con umbral editable.
4. **Reorientación:**
   - `principal_axis` por defecto, con selector para `tutorial` o manual, e indicador de fiabilidad.
   - Flechas A (axial desplazado) y S (plano x–z tras la rotación axial) enlazadas con spinboxes.
   - Vista previa inmediata de EJEC/ELV/ELH y comparativa de la máscara circular.
5. **Revisión y exportación:**
   - Tira EJEC/ELV/ELH con selección de rango, LUT `Cool` y suavizado visual.
   - Exportación seleccionable: DICOM, NIfTI, TIFF por eje, mosaico PNG/SVG y manifiesto.
   - «Guardar receta JSON» habilitado y ciclo completo de recarga con «Importar receta JSON».

### Mejora futura (v0.2), fuera de la Fase 3

- **Filas dobles pareadas Stress / Rest sincronizadas** (mismo corte y misma escala en ambos estudios). En la
  Fase 3 se trabaja con un estudio a la vez.

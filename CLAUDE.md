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

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Fundación: repo, entorno, verificación de API, documentación, esqueleto, tests de contrato | ✅ 2026-11-29 |
| 1 | `core/` completo + suite pytest end-to-end con el fantoma sintético | pendiente |
| 2 | UI base: `main_window`, consola de logs, `qt_workers`, `slice_viewer` | pendiente |
| 3 | Pestañas 1–5 conectadas a `core/` (recorte, ángulos manuales, SA/HLA/VLA, exportación, receta JSON) | pendiente |
| 4 | PyInstaller, AppImage, Inno Setup, `ci.yml` y `release.yml` | pendiente |

Actualiza esta tabla al cerrar cada fase.

## 3. Entorno y comandos

- `.venv/` local (no versionado): Python 3.12.16, `pytomography 4.0.0`, `torch 2.15.0+cpu`, PySide6 6.12.0,
  pyqtgraph 0.14.0, pydicom 3.0.2, SimpleITK 2.5.8, nibabel 5.5.0, tifffile 2026.11.26, numpy 2.5.4,
  scipy 1.18.1. El paquete está instalado en modo editable (`pip install -e . --no-deps`).
- Máquina de desarrollo: GPU NVIDIA RTX 3050 (6 GB, driver 620.70), pero la torch del `.venv` es CPU-only
  (`torch.cuda.is_available() == False`). Para CUDA: `requirements-cuda.txt` (`torch==2.15.0+cu132`).
- Usa siempre el intérprete del venv:

```bash
.venv/bin/python -m pytest                       # suite completa (~5 s en Fase 0)
.venv/bin/python -m pytest -m "not slow"         # sin reconstrucciones largas
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python -m cardiopytomo                 # app (GUI desde la Fase 2)
```

- `tests/conftest.py` fija `QT_QPA_PLATFORM=offscreen`; la fixture `pytomography_cpu` fuerza la CPU y
  restaura el dispositivo global.
- Dependencias: pins exactos en `requirements-common.txt`, que incluyen `requirements-cpu.txt` y
  `requirements-cuda.txt` (estos dos solo cambian `torch`). Rangos compatibles en `pyproject.toml`. Si cambias
  una versión, actualiza ambos sitios y ejecuta `tests/test_pytomography_api.py`.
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
  main.py       punto de entrada (gui-script `cardiopytomo`, también `python -m cardiopytomo`)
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
| colimador manual | `SPECTPSFMeta(sigma_fit_params, sigma_fit=a·d+b, kernel_dimensions='2D', min_sigmas=3, shape='gaussian')`, o los helpers **privados** `pytomography.io.SPECT._energy._psf_meta(hole_diameter, hole_length, mu, intrinsic_fwhm, shape, min_sigmas)` y `_mu_per_mm(material, photon_energy)`, que son los que usa `collimator_psf` (cubiertos por el test de contrato) |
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
  `clamp(min=0).permute(2, 1, 0)` y `masking(radius=10)`. Vistas: VLA `t[7, :, :]` con flip(0) y `.T`; HLA
  `t[:, 32, :]` con flip(0, 1); SA `t[:, :, 32]` con flip(0).

### Efectos secundarios que hay que gestionar

- `import pytomography` ejecuta `warnings.simplefilter("ignore")` si `sys.warnoptions` está vacío, lo que
  **silencia todos los warnings del proceso**, incluidos los nuestros. En `main.py`, tras importarlo, hay que
  restaurar los filtros y activar `logging.captureWarnings(True)` para que salgan en la consola. Hay un test
  que vigila este comportamiento.
- Al importarse, imprime en stderr un aviso de dispositivo (p. ej. «WARNING: this machine has an NVIDIA
  GPU…»). No se puede desactivar; nuestro log debe registrar el dispositivo efectivo.

## 6. Privacidad y datos

- Los datos reales van **solo** en `local_data/` (ignorado). `.gitignore` excluye `*.dcm`, `*.ima`,
  `*.nii(.gz)`, `*.nrrd`, `*.tif(f)`, `pipeline_manifest.json`, `build/`, `dist/`, `*.AppImage` y logs. Muchos
  DICOM no tienen extensión: nunca los copies fuera de `local_data/`.
- Antes de proponer un commit, revisa `git status` para confirmar que no entra ningún dato médico ni binario.
- En la UI, los logs y el manifiesto, muestra solo un ID anonimizado (hash corto) y el SHA-256 del archivo
  fuente. Nunca el nombre, el ID ni la fecha de nacimiento del paciente.

## 7. Convenciones de código

- Python ≥ 3.11, `from __future__ import annotations`, type hints completos y docstrings estilo Google
  (Args / Returns / Raises; ruff `D` con `convention = "google"`).
- ruff es el linter y el formateador (configuración en `pyproject.toml`, line-length 110).
- Estado en dataclasses (`slots=True`); los parámetros, inmutables (`frozen=True`).
- Tests con pytest y los marcadores `slow`, `gui` y `realdata` (este se salta si no hay dataset en
  `local_data/`). `tests/test_pytomography_api.py` es el contrato con PyTomography: si falla tras actualizar la
  librería, revisa la §5 antes de tocar los wrappers.
- Commits con Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `build:`, `ci:`, `chore:`), uno por
  fase o bloque coherente.

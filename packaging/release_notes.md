**EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS**

CardioPyTomo {version}: reconstrucción SPECT con PyTomography (OSEM), recorte y máscara del ventrículo izquierdo,
reorientación cardíaca (EJEC / ELV / ELH) y exportación auditada con manifiesto reproducible.

| Archivo | Para |
|---|---|
| `CardioPyTomo-{version}-x86_64.AppImage` | Linux x86_64 con glibc ≥ 2.35 (Ubuntu 22.04, Debian 12, Fedora 36 o posteriores) |
| `CardioPyTomo-{version}-win64-setup.exe` | Windows 10 (1809+) / 11 x64: instalación por usuario, sin administrador |
| `CardioPyTomo-{version}-win64-portable.zip` | Windows 10 / 11 x64, sin instalación (descomprimir y abrir `CardioPyTomo.exe`) |
| `SHA256SUMS` | Sumas de verificación: `sha256sum --check SHA256SUMS` |

- **Linux:** `chmod +x CardioPyTomo-{version}-x86_64.AppImage` y ejecutarlo. Sin FUSE (contenedores):
  `--appimage-extract-and-run`. Para forzar X11: `QT_QPA_PLATFORM=xcb`.
- **Windows:** los ejecutables no están firmados. SmartScreen puede mostrar «Windows protegió su PC»: «Más
  información» → «Ejecutar de todas formas». El desinstalador conserva las preferencias y los logs.
- **Autodiagnóstico:** `--self-test` (motor) y `--self-test --gui` (interfaz); código de salida 0 = superado.
- **Licencias de terceros:** carpeta `licenses/` del programa (Qt for Python: LGPL-3.0).

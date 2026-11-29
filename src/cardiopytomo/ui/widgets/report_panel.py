"""Readable report of how a study or a volume was loaded (step 1): reader, completed and assumed values, warnings."""

from __future__ import annotations

import html

from PySide6.QtWidgets import QTextBrowser, QWidget

from cardiopytomo.core.collimator import suggest_collimator
from cardiopytomo.core.models import LOADER_FALLBACK, ProjectionStudy, VolumeData

COLORS = {"ok": "#15803d", "info": "#1d4ed8", "warn": "#c2410c", "error": "#b91c1c"}


def _badge(text: str, kind: str) -> str:
    color = COLORS[kind]
    return (
        f'<span style="background:{color}; color:white; padding:1px 5px; border-radius:3px;">'
        f"&nbsp;{html.escape(text)}&nbsp;</span> "
    )


def _rows(items: list[tuple[str, str]]) -> str:
    cells = "".join(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in items)
    return f'<table cellspacing="2" cellpadding="1">{cells}</table>'


class LoadReportPanel(QTextBrowser):
    """Shows a :class:`ProjectionStudy`'s ``LoadReport`` and acquisition, or a loaded volume, with badges."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self.badges: list[str] = []
        self.clear_report()

    def clear_report(self) -> None:
        """Empty panel."""
        self.badges = []
        self.setHtml("<i>Carga un estudio DICOM NM, un volumen reconstruido o el fantoma sintético.</i>")

    def show_study(self, study: ProjectionStudy) -> None:
        """Report of projections (no patient identifiers: anonymised ID only)."""
        report, acq, geometry, stats = study.report, study.acquisition, study.geometry, study.stats
        badges: list[tuple[str, str, str]] = []
        if report.reader == LOADER_FALLBACK:
            badges.append(("fallback", "Lector alternativo (sin IPP/IOP)", "warn"))
        else:
            badges.append(("reader", f"Lector: {report.reader}", "ok"))
        if geometry.radii_source == "filled":
            badges.append(
                ("ror_filled", f"ROR completado: {geometry.radii_mm[0]:.1f} mm (RadialPosition = 0)", "warn")
            )
        position = acq.patient_position.code
        badges.append(
            (
                f"position:{position}",
                f"Posición: {position or 'desconocida'}",
                "ok" if position == "FFS" else "warn",
            )
        )
        if stats.header_mismatch:
            badges.append(("intensity_mismatch", "Máximo de cabecera ≠ máximo real", "warn"))
        if study.orientation is not None:
            badges.append(
                (
                    "orientation_assumed",
                    f"Orientación asumida: flip_r={study.orientation.flip_r}, flip_z={study.orientation.flip_z}",
                    "info",
                )
            )
        self.badges = [key for key, _, _ in badges]
        suggestion = suggest_collimator(acq.manufacturer, acq.collimator_name)
        windows = "; ".join(
            f"[{i}] {w.name}: "
            + ", ".join(f"{lo:g}-{hi:g}" for lo, hi in w.ranges_kev)
            + f" keV → {w.photon_energy_kev:g} keV"
            for i, w in enumerate(acq.energy_windows)
        )
        pixel = geometry.pixel_size_mm[0]
        projections = f"{geometry.n_views} vistas, matriz {acq.columns}×{acq.rows}, píxel {pixel:.3f} mm"
        if acq.zoom_factor:
            projections += f", zoom {acq.zoom_factor[0]:.4g}"
        arc = acq.scan_arc_deg if acq.scan_arc_deg is not None else "—"
        starts = ", ".join(f"{a:g}°" for a in acq.start_angles_deg)
        orbit = f"inicio {starts}, paso {acq.angular_step_deg:g}°, {acq.rotation_direction}, arco {arc}°"
        source = "completado" if geometry.radii_source == "filled" else "cabecera"
        radius = f"{geometry.radii_mm.min():.1f}–{geometry.radii_mm.max():.1f} mm ({source})"
        collimator = f"{acq.collimator_name or '—'}" + (f" → sugerido {suggestion}" if suggestion else "")
        acquisition = [
            ("ID anonimizado", acq.anonymized_id),
            ("Equipo", f"{acq.manufacturer} {acq.model}".strip()),
            ("Radionúclido", acq.nuclide or "—"),
            ("Ventanas", windows or "—"),
            ("Proyecciones", projections),
            ("Órbita", orbit),
            ("Detectores", f"cabecera {acq.n_detectors_header}, DetectorVector {list(acq.detector_ids)}"),
            ("Radio (ROR)", radius),
            ("Posición", f"{position or '—'} ({acq.patient_position.source or 'sin datos'})"),
            ("Colimador", collimator),
        ]
        intensity = [
            (
                "Rango real",
                f"{stats.minimum:g} – {stats.maximum:g} (media {stats.mean:.3g}, p99 {stats.p99:g})",
            ),
            ("Cuentas totales", f"{stats.total:.4g}"),
            (
                "LargestImagePixelValue",
                "—" if stats.header_largest_value is None else f"{stats.header_largest_value:g}",
            ),
        ]
        reading = [(f"Motivo {i + 1}", r) for i, r in enumerate(report.reasons)]
        reading += [(f"Completado: {k}", v) for k, v in report.filled.items()]
        reading += [(f"Asumido: {k}", v) for k, v in report.assumed.items()]
        warnings = "".join(f"<li>{html.escape(w)}</li>" for w in report.warnings)
        self.setHtml(
            "".join(_badge(text, kind) for _, text, kind in badges)
            + "<h4>Adquisición</h4>"
            + _rows(acquisition)
            + "<h4>Intensidades (del array real)</h4>"
            + _rows(intensity)
            + ("<h4>Lectura</h4>" + _rows(reading) if reading else "")
            + (f'<h4>Avisos</h4><ul style="color:{COLORS["warn"]}">{warnings}</ul>' if warnings else "")
        )

    def show_volume(self, volume: VolumeData) -> None:
        """Report of an already reconstructed volume (step 2 is skipped)."""
        stats = volume.stats
        self.badges = ["volume", f"frame:{volume.grid.frame}"]
        items = [
            (
                "Volumen",
                f"{volume.grid.shape}, vóxel {tuple(round(v, 3) for v in volume.grid.voxel_size_mm)} mm",
            ),
            ("Marco", volume.grid.frame),
            ("Unidades", volume.units),
            ("Rango", f"{stats.minimum:g} – {stats.maximum:g} (media {stats.mean:.3g})"),
        ]
        self.setHtml(
            _badge("Volumen reconstruido: se salta el Paso 2", "info")
            + _badge(f"Marco: {volume.grid.frame}", "ok" if volume.grid.frame == "patient" else "info")
            + "<h4>Volumen</h4>"
            + _rows(items)
        )

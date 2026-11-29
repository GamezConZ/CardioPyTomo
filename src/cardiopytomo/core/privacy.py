"""Privacy of logs: file names and paths never appear above DEBUG (CLAUDE.md §6).

File names and folders may carry patient names in some workflows. ``core`` modules log only anonymised IDs at INFO
and above, and keep paths for DEBUG. As a second line of defence, every path the application opens or writes is
registered here, and :func:`redact` replaces it in any text (the UI's log formatter applies it to every record
above DEBUG, including tracebacks and third-party messages).
"""

from __future__ import annotations

import threading
from pathlib import Path

_lock = threading.Lock()
_replacements: dict[str, str] = {}
_MIN_LENGTH = 4  # shorter strings would match ordinary words


def register_sensitive_path(path: str | Path, label: str = "file") -> None:
    """Registers a path, its resolved form, its file name and its folder for redaction.

    Args:
        path: A file or folder the application reads or writes.
        label: Replacement shown instead, as ``<label>`` (e.g. ``"source 13889677dc0b"``).
    """
    path = Path(path)
    candidates = {str(path), path.name}
    try:
        resolved = path.resolve()
        candidates |= {str(resolved), str(resolved.parent)}
    except OSError:
        pass
    if str(path.parent) not in (".", ""):
        candidates.add(str(path.parent))
    with _lock:
        for text in candidates:
            if len(text) >= _MIN_LENGTH and text not in ("/", "\\"):
                _replacements[text] = f"<{label}>"


def redact(text: str) -> str:
    """``text`` with every registered path or file name replaced by its label (longest matches first)."""
    with _lock:
        items = sorted(_replacements.items(), key=lambda item: len(item[0]), reverse=True)
    for sensitive, replacement in items:
        if sensitive in text:
            text = text.replace(sensitive, replacement)
    return text


def clear() -> None:
    """Forgets every registered path (tests)."""
    with _lock:
        _replacements.clear()

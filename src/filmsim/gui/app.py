"""GUI entry point: ``filmsim-gui [image or folder]``."""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from . import theme
    from .main_window import MainWindow

    argv = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("filmsim")
    theme.apply()
    win = MainWindow()
    if len(argv) > 1:
        path = Path(argv[1])
        win.open_folder(path) if path.is_dir() else win.open_image(argv[1])
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

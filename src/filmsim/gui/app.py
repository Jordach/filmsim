"""GUI entry point: ``filmsim-gui [image]``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    argv = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("filmsim")
    win = MainWindow()
    if len(argv) > 1:
        win.doc.set_session_value(("input", "path"), argv[1], "Open image", merge=False)
        win.doc.undo_stack.clear()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

try:
    import pyqtgraph as pg
except Exception as exc:
    raise ImportError("pyqtgraph is required. Install with: pip install pyqtgraph PySide6") from exc


def configure_plotting():
    pg.setConfigOptions(
        antialias=False,
        background="#FFFFFF",
        foreground="#111827",
        imageAxisOrder="row-major",
    )

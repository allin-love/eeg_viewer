from .model import EEGDataModel

__all__ = ["ChannelRow", "EEGDataModel", "EEGViewerWindow", "main"]


def __getattr__(name):
    if name in {"ChannelRow", "EEGViewerWindow"}:
        from .ui import ChannelRow, EEGViewerWindow

        return {"ChannelRow": ChannelRow, "EEGViewerWindow": EEGViewerWindow}[name]
    if name == "main":
        from .app import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

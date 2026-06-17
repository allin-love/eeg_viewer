try:
    from PySide6 import QtCore, QtWidgets
    QT_BINDING = "PySide6"
except Exception:
    from PyQt5 import QtCore, QtWidgets  # type: ignore
    QT_BINDING = "PyQt5"

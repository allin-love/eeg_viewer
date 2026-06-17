import argparse
import sys

from .qt import QtCore, QtWidgets
from .ui import EEGViewerWindow

def main():
    parser = argparse.ArgumentParser(description="EEG Data Viewer (PyQtGraph)")
    parser.add_argument("--file", type=str, default=None, help="Path to EEG file (CSV or EDF)")
    parser.add_argument("--fs", type=int, default=250, help="Sampling rate")
    parser.add_argument("--epoch", type=float, default=4.0, help="Epoch length in seconds")
    args = parser.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    viewer = EEGViewerWindow(data_file=args.file, fs=args.fs, epoch_sec=args.epoch)
    viewer.show()
    if args.file is None:
        QtCore.QTimer.singleShot(0, viewer._on_open)
    sys.exit(app.exec())

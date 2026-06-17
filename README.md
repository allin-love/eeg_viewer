# EEG Data Viewer

PyQtGraph-based EEG file viewer for CSV and EDF data.

## Run

```powershell
python eeg_data_viewer.py
python eeg_data_viewer.py --file path\to\data.csv --fs 250 --epoch 4
python -m eeg_viewer --file path\to\data.edf
```

`eeg_data_viewer.py` is kept as the compatibility entry point. The implementation now lives in the `eeg_viewer` package.

## Structure

- `eeg_viewer/app.py`: command-line parsing and Qt application startup.
- `eeg_viewer/model.py`: data loading, sampling metadata, filtering, overview data, PSD, and spectrogram computation.
- `eeg_viewer/ui.py`: Qt widgets, plotting layout, render scheduling, and UI event handlers.
- `eeg_viewer/cache.py`: small LRU cache used by the data model.
- `eeg_viewer/qt.py`: PySide6/PyQt5 compatibility imports.
- `eeg_viewer/plotting.py`: PyQtGraph import and global plotting defaults.

## Dependencies

Core:

```powershell
pip install -r requirements.txt
```

EDF support additionally requires:

```powershell
pip install -r requirements-edf.txt
```

## Development Notes

Keep data and signal-processing changes in `eeg_viewer/model.py`. Keep UI-only behavior in `eeg_viewer/ui.py`. This split makes it easier to test and evolve file loading, filtering, and spectrum logic without touching the Qt layout code.

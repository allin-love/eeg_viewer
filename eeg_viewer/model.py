import json
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, spectrogram, welch

from .cache import LRUCache
from .sleep_analysis import DEFAULT_SLEEP_EPOCH_SEC, compute_sleep_band_summary


LARGE_CSV_BYTES = 256 * 1024 * 1024
CSV_CHUNK_ROWS = 200_000


class RegularTimeArray:
    def __init__(self, n_samples, fs, start=0.0):
        self.n_samples = int(n_samples)
        self.fs = float(fs)
        self.start = float(start)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.n_samples)
            return self.start + np.arange(start, stop, step, dtype=np.float64) / self.fs
        idx = int(item)
        if idx < 0:
            idx += self.n_samples
        if idx < 0 or idx >= self.n_samples:
            raise IndexError(idx)
        return self.start + idx / self.fs


class EEGDataModel:
    def __init__(self, fs=250, epoch_sec=4.0, bp_band=(0.5, 100.0), notch_freq=50.0, notch_q=30.0):
        self.fs = float(fs)
        self.epoch_sec = float(epoch_sec)
        self.bp_band = bp_band
        self.notch_freq = float(notch_freq)
        self.notch_q = float(notch_q)

        self._time_from_file = False

        self.data_file = None
        self.channels = []
        self.channel_units = {}
        self.time_array = None
        self.time_start = 0.0
        self.time_end = 0.0
        self.samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))
        self.total_epochs = 0

        self._raw_data = {}
        self._storage_mode = "memory"
        self._csv_cache_dir = None
        self._csv_memmap_paths = {}
        self._edf_file = None
        self._edf_channel_indices = {}
        self._edf_channel_samples = {}
        self._edf_reader = None
        self._edf_io_lock = threading.RLock()
        self._sample_count = 0
        self._filtered_cache = {}
        self._overview_cache = {}
        self._spectrum_cache = LRUCache(max_items=512)
        self._bp_coeff = None
        self._notch_coeff = None
        self._version = 0
        self._closed = False
        self._lock = threading.RLock()
        self._rebuild_filter_coefficients_locked()

    @property
    def version(self):
        with self._lock:
            return self._version

    @property
    def has_data(self):
        with self._lock:
            return self.time_array is not None and len(self.time_array) > 0 and len(self.channels) > 0

    @property
    def is_lazy(self):
        with self._lock:
            return self._storage_mode in {"csv_memmap", "edf_lazy"}

    @staticmethod
    def _normalize_unit(unit):
        if unit is None:
            return "unknown"
        unit = str(unit).strip()
        if not unit:
            return "unknown"
        normalized = unit.replace("μ", "µ")
        aliases = {
            "uv": "µV",
            "uV": "µV",
            "microvolt": "µV",
            "microvolts": "µV",
            "µv": "µV",
            "µV": "µV",
            "mv": "mV",
            "mV": "mV",
            "v": "V",
            "V": "V",
        }
        return aliases.get(normalized, aliases.get(normalized.lower(), normalized))

    @staticmethod
    def _infer_unit_from_csv_column(column_name):
        text = str(column_name)
        lowered = text.lower().replace("μ", "µ")
        if "µv" in lowered or "uv" in lowered or "microvolt" in lowered:
            return "µV"
        if "mv" in lowered:
            return "mV"
        tokens = lowered.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
        tokens = tokens.replace("_", " ").replace("-", " ").replace("/", " ").split()
        if "v" in tokens:
            return "V"
        return "unknown"

    def get_channel_unit(self, channel, fallback="unknown"):
        with self._lock:
            return self.channel_units.get(channel, fallback) or fallback

    def close(self):
        with self._lock:
            self._closed = True
        self._close_edf_reader()

    def load_csv(self, data_file):
        data_path = Path(data_file)
        try:
            if data_path.stat().st_size >= LARGE_CSV_BYTES:
                self._load_csv_memmap(data_path)
                return
        except OSError:
            pass

        df = pd.read_csv(data_file)
        if df.empty:
            raise ValueError("CSV is empty")

        channels = [col for col in df.columns if "ch" in col.lower()]
        if not channels:
            raise ValueError("No channel columns found (expected ch1/ch2/...) ")

        if "time_s" in df.columns:
            time_array = df["time_s"].to_numpy(dtype=np.float64, copy=True)
            time_from_file = True
        else:
            n = len(df)
            time_array = np.arange(n, dtype=np.float64) / self.fs
            time_from_file = False

        raw_data = {ch: df[ch].to_numpy(dtype=np.float32, copy=True) for ch in channels}
        channel_units = {ch: self._infer_unit_from_csv_column(ch) for ch in channels}
        samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))
        total_epochs = max(1, int(np.ceil(len(df) / samples_per_epoch)))

        with self._lock:
            self.data_file = str(data_file)
            self.channels = channels
            self.channel_units = channel_units
            self.time_array = time_array
            self._time_from_file = bool(time_from_file)
            self.time_start = float(time_array[0]) if len(time_array) else 0.0
            self.time_end = float(time_array[-1]) if len(time_array) else 0.0
            self.samples_per_epoch = samples_per_epoch
            self.total_epochs = total_epochs
            self._raw_data = raw_data
            self._storage_mode = "memory"
            self._csv_cache_dir = None
            self._csv_memmap_paths = {}
            self._edf_file = None
            self._edf_channel_indices = {}
            self._edf_channel_samples = {}
            self._close_edf_reader()
            self._sample_count = len(time_array)
            self._filtered_cache = {}
            self._overview_cache = {}
            self._spectrum_cache.clear()
            self._rebuild_filter_coefficients_locked()
            self._version += 1

    def _load_csv_memmap(self, data_file):
        data_file = Path(data_file)
        header = pd.read_csv(data_file, nrows=0)
        channels = [col for col in header.columns if "ch" in col.lower()]
        if not channels:
            raise ValueError("No channel columns found (expected ch1/ch2/...) ")

        has_time = "time_s" in header.columns
        n_rows = self._count_csv_rows(data_file)
        if n_rows <= 0:
            raise ValueError("CSV is empty")

        cache_dir = self._csv_cache_dir_for(data_file)
        metadata_path = cache_dir / "metadata.json"
        if self._csv_cache_is_valid(metadata_path, data_file, channels, n_rows, has_time):
            self._attach_csv_memmaps(cache_dir, metadata_path)
            return

        cache_dir.mkdir(parents=True, exist_ok=True)
        time_path = cache_dir / "time_s.npy"
        channel_paths = {ch: cache_dir / f"ch_{i:03d}.npy" for i, ch in enumerate(channels)}
        time_map = np.lib.format.open_memmap(time_path, mode="w+", dtype=np.float64, shape=(n_rows,))
        channel_maps = {
            ch: np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_rows,))
            for ch, path in channel_paths.items()
        }

        usecols = ["time_s"] + channels if has_time else channels
        offset = 0
        for chunk in pd.read_csv(data_file, usecols=usecols, chunksize=CSV_CHUNK_ROWS):
            end = offset + len(chunk)
            if has_time:
                time_map[offset:end] = chunk["time_s"].to_numpy(dtype=np.float64, copy=False)
            else:
                time_map[offset:end] = np.arange(offset, end, dtype=np.float64) / self.fs
            for ch in channels:
                channel_maps[ch][offset:end] = chunk[ch].to_numpy(dtype=np.float32, copy=False)
            offset = end

        time_map.flush()
        for channel_map in channel_maps.values():
            channel_map.flush()

        stat = data_file.stat()
        metadata = {
            "source": str(data_file),
            "source_size": int(stat.st_size),
            "source_mtime_ns": int(stat.st_mtime_ns),
            "fs": float(self.fs),
            "epoch_sec": float(self.epoch_sec),
            "n_rows": int(n_rows),
            "channels": channels,
            "has_time": bool(has_time),
            "time_path": time_path.name,
            "channel_paths": {ch: channel_paths[ch].name for ch in channels},
            "channel_units": {ch: self._infer_unit_from_csv_column(ch) for ch in channels},
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._attach_csv_memmaps(cache_dir, metadata_path)

    def _count_csv_rows(self, data_file):
        rows = 0
        last_byte = b""
        with Path(data_file).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                rows += block.count(b"\n")
                last_byte = block[-1:]
        if rows == 0:
            return 0
        if last_byte and last_byte != b"\n":
            rows += 1
        return max(0, rows - 1)

    def _csv_cache_dir_for(self, data_file):
        stat = Path(data_file).stat()
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(data_file).stem).strip("_") or "csv"
        cache_name = f"{safe_stem}_{stat.st_size}_{stat.st_mtime_ns}"
        return Path(__file__).resolve().parent.parent / ".eeg_cache" / cache_name

    def _csv_cache_is_valid(self, metadata_path, data_file, channels, n_rows, has_time):
        if not metadata_path.exists():
            return False
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stat = Path(data_file).stat()
            if metadata.get("source_size") != int(stat.st_size):
                return False
            if metadata.get("source_mtime_ns") != int(stat.st_mtime_ns):
                return False
            if metadata.get("channels") != list(channels):
                return False
            if metadata.get("n_rows") != int(n_rows):
                return False
            if bool(metadata.get("has_time")) != bool(has_time):
                return False
            if not has_time and abs(float(metadata.get("fs", self.fs)) - float(self.fs)) > 1e-9:
                return False
            cache_dir = metadata_path.parent
            if not (cache_dir / metadata["time_path"]).exists():
                return False
            return all((cache_dir / metadata["channel_paths"][ch]).exists() for ch in channels)
        except Exception:
            return False

    def _attach_csv_memmaps(self, cache_dir, metadata_path):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        channels = list(metadata["channels"])
        time_array = np.load(cache_dir / metadata["time_path"], mmap_mode="r")
        raw_data = {
            ch: np.load(cache_dir / metadata["channel_paths"][ch], mmap_mode="r")
            for ch in channels
        }
        n_rows = int(metadata["n_rows"])
        samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))
        total_epochs = max(1, int(np.ceil(n_rows / samples_per_epoch)))

        with self._lock:
            self.data_file = metadata["source"]
            self.channels = channels
            self.channel_units = dict(metadata.get("channel_units", {}))
            self.time_array = time_array
            self._time_from_file = bool(metadata.get("has_time", False))
            self.time_start = float(time_array[0]) if len(time_array) else 0.0
            self.time_end = float(time_array[-1]) if len(time_array) else 0.0
            self.samples_per_epoch = samples_per_epoch
            self.total_epochs = total_epochs
            self._raw_data = raw_data
            self._storage_mode = "csv_memmap"
            self._csv_cache_dir = str(cache_dir)
            self._csv_memmap_paths = dict(metadata.get("channel_paths", {}))
            self._edf_file = None
            self._edf_channel_indices = {}
            self._edf_channel_samples = {}
            self._close_edf_reader()
            self._sample_count = n_rows
            self._filtered_cache = {}
            self._overview_cache = {}
            self._spectrum_cache.clear()
            self._rebuild_filter_coefficients_locked()
            self._version += 1

    def load_edf(self, data_file):
        try:
            import pyedflib
        except Exception:
            raise ImportError("pyedflib is required to read EDF files. Install with: pip install pyedflib")

        reader = pyedflib.EdfReader(str(data_file))
        try:
            n_signals = reader.signals_in_file
            labels = reader.getSignalLabels()
            sample_freqs = [reader.getSampleFrequency(i) for i in range(n_signals)]
            if len(set(sample_freqs)) != 1:
                raise ValueError("EDF contains channels with differing sample rates; unsupported by this reader.")
            fs = float(sample_freqs[0])
            channel_units = {}
            for i, label in enumerate(labels):
                try:
                    unit = reader.getPhysicalDimension(i)
                except Exception:
                    unit = "unknown"
                channel_units[label] = self._normalize_unit(unit)

            signal_samples = [int(value) for value in reader.getNSamples()] if n_signals else []
            n_samples = min(signal_samples) if signal_samples else 0
            time_array = RegularTimeArray(n_samples, fs) if n_samples else np.array([], dtype=np.float64)
            samples_per_epoch = max(1, int(round(fs * self.epoch_sec)))
            total_epochs = max(1, int(np.ceil(n_samples / samples_per_epoch))) if n_samples else 0
        finally:
            try:
                reader.close()
            except Exception:
                pass

        with self._lock:
            self.fs = fs
            self.data_file = str(data_file)
            self.channels = list(labels)
            self.channel_units = channel_units
            self.time_array = time_array
            self._time_from_file = False
            self.time_start = float(time_array[0]) if len(time_array) else 0.0
            self.time_end = float(time_array[-1]) if len(time_array) else 0.0
            self.samples_per_epoch = samples_per_epoch
            self.total_epochs = total_epochs
            self._raw_data = {}
            self._storage_mode = "edf_lazy"
            self._csv_cache_dir = None
            self._csv_memmap_paths = {}
            self._edf_file = str(data_file)
            self._edf_channel_indices = {label: i for i, label in enumerate(labels)}
            self._edf_channel_samples = {label: signal_samples[i] for i, label in enumerate(labels)}
            self._close_edf_reader()
            self._sample_count = n_samples
            self._filtered_cache = {}
            self._overview_cache = {}
            self._spectrum_cache.clear()
            self._rebuild_filter_coefficients_locked()
            self._version += 1

    def set_fs(self, fs_value: float):
        with self._lock:
            fs_value = float(fs_value)
            if fs_value <= 0:
                raise ValueError("Sampling rate must be positive")
            self.fs = fs_value
            if not getattr(self, "_time_from_file", False) and self._storage_mode != "edf_lazy" and self._raw_data:
                n = len(next(iter(self._raw_data.values())))
                self.time_array = np.arange(n, dtype=np.float64) / self.fs
                self.time_start = float(self.time_array[0]) if len(self.time_array) else 0.0
                self.time_end = float(self.time_array[-1]) if len(self.time_array) else 0.0
                self.samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))
                self.total_epochs = max(1, int(np.ceil(n / self.samples_per_epoch))) if n else 0
            elif self._storage_mode == "edf_lazy" and self._sample_count:
                self.time_array = RegularTimeArray(self._sample_count, self.fs)
                self.time_start = float(self.time_array[0]) if len(self.time_array) else 0.0
                self.time_end = float(self.time_array[-1]) if len(self.time_array) else 0.0
                self.samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))
                self.total_epochs = max(1, int(np.ceil(self._sample_count / self.samples_per_epoch)))
            else:
                self.samples_per_epoch = max(1, int(round(self.fs * self.epoch_sec)))

            self._filtered_cache = {}
            self._overview_cache = {}
            self._spectrum_cache.clear()
            self._rebuild_filter_coefficients_locked()
            self._version += 1

    def set_filter_params(self, bp_low, bp_high, notch_freq):
        with self._lock:
            self.bp_band = (float(bp_low), float(bp_high))
            self.notch_freq = float(notch_freq)
            self._filtered_cache = {}
            self._overview_cache = {}
            self._spectrum_cache.clear()
            self._rebuild_filter_coefficients_locked()
            self._version += 1

    def _rebuild_filter_coefficients_locked(self):
        nyq = max(1e-6, 0.5 * self.fs)
        low = max(1e-4, float(self.bp_band[0]))
        high = min(float(self.bp_band[1]), nyq * 0.95)
        if low >= high:
            low = max(0.1, nyq * 0.05)
            high = max(low + 0.1, nyq * 0.90)

        b_bp, a_bp = butter(4, [low / nyq, high / nyq], btype="band")
        if 0.0 < self.notch_freq < nyq:
            b_notch, a_notch = iirnotch(self.notch_freq, self.notch_q, self.fs)
        else:
            b_notch, a_notch = None, None

        self._bp_coeff = (b_bp, a_bp)
        self._notch_coeff = (b_notch, a_notch)

    def clamp_start_sec(self, start_sec):
        with self._lock:
            if self.time_array is None or not len(self.time_array):
                return 0.0
            max_start = max(self.time_start, self.time_end - self.epoch_sec)
            return max(self.time_start, min(float(start_sec), max_start))

    def get_epoch_indices(self, start_sec):
        with self._lock:
            if self.time_array is None or not len(self.time_array):
                return 0, 0, 0.0, 0

            start_sec = self.clamp_start_sec(start_sec)
            max_start_idx = max(0, len(self.time_array) - self.samples_per_epoch)
            start_idx = int((start_sec - self.time_start) * self.fs)
            start_idx = max(0, min(start_idx, max_start_idx))
            end_idx = min(start_idx + self.samples_per_epoch, len(self.time_array))
            start_sec = float(self.time_array[start_idx]) if end_idx > start_idx else start_sec
            epoch_idx = min(self.total_epochs - 1, start_idx // max(1, self.samples_per_epoch))
            return start_idx, end_idx, start_sec, epoch_idx

    def get_window_indices(self, start_sec, window_sec):
        with self._lock:
            if self.time_array is None or not len(self.time_array):
                return 0, 0, 0.0

            window_samples = max(1, int(round(self.fs * float(window_sec))))
            max_start_idx = max(0, len(self.time_array) - window_samples)
            start_sec = max(self.time_start, min(float(start_sec), self.time_end))
            start_idx = int((start_sec - self.time_start) * self.fs)
            start_idx = max(0, min(start_idx, max_start_idx))
            end_idx = min(start_idx + window_samples, len(self.time_array))
            start_sec = float(self.time_array[start_idx]) if end_idx > start_idx else start_sec
            return start_idx, end_idx, start_sec

    def get_signal_light(self, channel, filtered=False):
        if self.is_lazy:
            return self.get_signal(channel, filtered=filtered)
        with self._lock:
            if not filtered:
                return self._raw_data[channel]
            cached = self._filtered_cache.get(channel)
            if cached is not None:
                return cached
            return self._raw_data[channel]

    def has_filtered_channel(self, channel):
        with self._lock:
            return channel in self._filtered_cache

    def get_signal(self, channel, filtered=False):
        with self._lock:
            if self._storage_mode == "edf_lazy":
                raise RuntimeError("Full EDF channel loading is disabled for large lazy datasets")
            version = self._version
            raw = self._raw_data[channel]
            if not filtered:
                return raw
            if self._storage_mode == "csv_memmap":
                return self._filter_segment(np.asarray(raw, dtype=np.float64))
            cached = self._filtered_cache.get(channel)
            if cached is not None:
                return cached
            bp_coeff = self._bp_coeff
            notch_coeff = self._notch_coeff

        signal = raw.astype(np.float64, copy=False)
        signal = self._apply_filter_coefficients(signal, bp_coeff, notch_coeff)
        signal = signal.astype(np.float32, copy=False)

        with self._lock:
            if version == self._version:
                self._filtered_cache[channel] = signal
            return signal

    def get_signal_segment(self, channel, start_idx, end_idx, filtered=False):
        with self._lock:
            storage_mode = self._storage_mode
            start_idx = max(0, int(start_idx))
            end_idx = max(start_idx, int(end_idx))
            end_idx = min(end_idx, self._sample_count or len(self.time_array))

        if not filtered:
            return self._read_raw_segment(channel, start_idx, end_idx)

        pad = max(int(round(self.fs * 2.0)), 256)
        padded_start = max(0, start_idx - pad)
        padded_end = min(self._sample_count or len(self.time_array), end_idx + pad)
        padded = self._read_raw_segment(channel, padded_start, padded_end).astype(np.float64, copy=False)
        filtered_padded = self._filter_segment(padded)
        rel_start = start_idx - padded_start
        rel_end = rel_start + (end_idx - start_idx)
        result = filtered_padded[rel_start:rel_end]
        return result.astype(np.float32, copy=False)

    def _read_raw_segment(self, channel, start_idx, end_idx):
        with self._lock:
            storage_mode = self._storage_mode
            if storage_mode in {"memory", "csv_memmap"}:
                return np.asarray(self._raw_data[channel][start_idx:end_idx], dtype=np.float32)
            if storage_mode != "edf_lazy":
                raise RuntimeError(f"Unsupported storage mode: {storage_mode}")
            channel_index = self._edf_channel_indices[channel]
            channel_samples = self._edf_channel_samples.get(channel, self._sample_count)
            end_idx = min(end_idx, channel_samples)

        return self._read_edf_signal(channel_index, start_idx, max(0, end_idx - start_idx))

    def _read_edf_signal(self, channel_index, start_idx, n_samples):
        if n_samples <= 0:
            return np.array([], dtype=np.float32)
        try:
            import pyedflib
        except Exception:
            raise ImportError("pyedflib is required to read EDF files. Install with: pip install pyedflib")

        with self._edf_io_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Data model is closed")
            if self._edf_reader is None:
                self._edf_reader = pyedflib.EdfReader(str(self._edf_file))
            signal = self._edf_reader.readSignal(channel_index, int(start_idx), int(n_samples))
            return np.asarray(signal, dtype=np.float32)

    def _close_edf_reader(self):
        with self._edf_io_lock:
            reader = self._edf_reader
            self._edf_reader = None
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    def _filter_segment(self, signal):
        with self._lock:
            bp_coeff = self._bp_coeff
            notch_coeff = self._notch_coeff
        return self._apply_filter_coefficients(signal, bp_coeff, notch_coeff).astype(np.float32, copy=False)

    @staticmethod
    def _apply_filter_coefficients(signal, bp_coeff, notch_coeff):
        if len(signal) < 32:
            return signal
        b_bp, a_bp = bp_coeff
        try:
            filtered = filtfilt(b_bp, a_bp, signal)
            b_notch, a_notch = notch_coeff
            if b_notch is not None and a_notch is not None:
                filtered = filtfilt(b_notch, a_notch, filtered)
            return filtered
        except ValueError:
            return signal

    def get_overview(self, channel, filtered=False, max_points=30000):
        with self._lock:
            version = self._version
            key = (version, channel, bool(filtered), int(max_points))
            cached = self._overview_cache.get(key)
            if cached is not None:
                return cached
            time_array = self.time_array
            storage_mode = self._storage_mode

        if storage_mode == "edf_lazy":
            result = self._get_edf_overview(channel, max_points=max_points)
        else:
            signal = self.get_signal(channel, filtered=filtered and storage_mode == "memory")
            stride = max(1, len(signal) // max_points)
            x = time_array[::stride].astype(np.float32, copy=False)
            y = signal[::stride].astype(np.float32, copy=True)
            result = self._normalize_overview(x, y)

        with self._lock:
            if version == self._version:
                self._overview_cache[key] = result
            return result

    def get_cached_overview(self, channel, filtered=False, max_points=30000):
        with self._lock:
            key = (self._version, channel, bool(filtered), int(max_points))
            return self._overview_cache.get(key)

    def _get_edf_overview(self, channel, max_points=30000):
        with self._lock:
            n_samples = self._sample_count
            fs = self.fs
            channel_index = self._edf_channel_indices[channel]

        stride = max(1, n_samples // max_points)
        chunk_samples = max(stride, int(fs * 30))
        xs = []
        ys = []

        for start in range(0, n_samples, chunk_samples):
            end = min(n_samples, start + chunk_samples)
            data = self._read_edf_signal(channel_index, start, max(0, end - start))
            if len(data) == 0:
                continue

            first = (stride - (start % stride)) % stride
            if first >= len(data):
                continue
            idx = np.arange(first, len(data), stride, dtype=np.int64)
            xs.append(((start + idx).astype(np.float64) / fs).astype(np.float32))
            ys.append(data[idx].astype(np.float32, copy=True))

        if not xs:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        return self._normalize_overview(np.concatenate(xs), np.concatenate(ys))

    @staticmethod
    def _normalize_overview(x, y):
        y = y.astype(np.float32, copy=True)
        finite = np.isfinite(y)
        if not np.any(finite):
            return x, y
        y[finite] -= float(np.mean(y[finite]))
        std = float(np.std(y[finite]))
        if std > 1e-12:
            y[finite] /= std
        y[finite] = np.clip(y[finite], -6.0, 6.0)
        return x, y

    def get_spectrum(self, channel, start_idx, end_idx, filtered=False, mode="Spectrogram"):
        with self._lock:
            version = self._version
            key = (version, channel, int(start_idx), int(end_idx), bool(filtered), mode)
            cached = self._spectrum_cache.get(key)
            if cached is not None:
                return cached

        segment = self.get_signal_segment(channel, start_idx, end_idx, filtered=filtered).astype(np.float64, copy=False)
        if len(segment) < 8:
            return None

        if mode == "PSD":
            nperseg = min(len(segment), int(self.fs * 4))
            if nperseg < 8:
                return None
            freq, pxx = welch(segment, fs=self.fs, nperseg=nperseg)
            result = {
                "kind": "PSD",
                "freq": freq.astype(np.float32, copy=False),
                "power": np.maximum(pxx, 1e-12).astype(np.float32, copy=False),
            }
        else:
            nperseg = min(len(segment), max(8, int(self.fs)))
            if nperseg < 8:
                return None
            noverlap = min(int(nperseg * 0.90), nperseg - 1)
            freq, t_spec, sxx = spectrogram(
                segment,
                fs=self.fs,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
            )
            result = {
                "kind": "Spectrogram",
                "freq": freq.astype(np.float32, copy=False),
                "time": t_spec.astype(np.float32, copy=False),
                "power_log": (10 * np.log10(np.maximum(sxx, 1e-10))).astype(np.float32, copy=False),
            }

        with self._lock:
            if version == self._version:
                self._spectrum_cache.set(key, result)
            return result

    def get_sleep_bands(self, channel, start_idx, end_idx, filtered=False, epoch_sec=DEFAULT_SLEEP_EPOCH_SEC):
        with self._lock:
            version = self._version
            key = (version, channel, int(start_idx), int(end_idx), bool(filtered), "SleepBands", float(epoch_sec))
            cached = self._spectrum_cache.get(key)
            if cached is not None:
                return cached

        segment = self.get_signal_segment(channel, start_idx, end_idx, filtered=filtered)
        result = compute_sleep_band_summary(segment, self.fs, epoch_sec=epoch_sec)

        with self._lock:
            if version == self._version and result is not None:
                self._spectrum_cache.set(key, result)
            return result

import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import EEGDataModel
from .plotting import configure_plotting, pg
from .qt import QT_BINDING, QtCore, QtWidgets
from .sleep_analysis import DEFAULT_SLEEP_EPOCH_SEC


configure_plotting()

@dataclass
class ChannelRow:
    channel: str
    container: QtWidgets.QWidget
    time_plot: pg.PlotWidget
    time_curve: object
    dead_text: pg.TextItem
    spec_plot: pg.PlotWidget
    spec_placeholder: pg.TextItem


class EEGViewerWindow(QtWidgets.QMainWindow):
    MAX_VISIBLE_CHANNELS = 8
    TOP_BOTTOM_RATIO = (2, 8)
    TIME_SPEC_RATIO = (13, 9)
    MIN_CHANNEL_ROW_HEIGHT = 78

    def __init__(self, data_file=None, fs=250, epoch_sec=4.0, bp_band=(0.5, 100.0), notch_freq=50.0, notch_q=30.0):
        super().__init__()
        self.model = EEGDataModel(fs=fs, epoch_sec=epoch_sec, bp_band=bp_band, notch_freq=notch_freq, notch_q=notch_q)

        self.current_start_sec = 0.0
        self.current_epoch = 0
        self.apply_filter = False
        self.spec_mode = "Spectrogram"
        self.sleep_epoch_sec = DEFAULT_SLEEP_EPOCH_SEC
        self.auto_y_axis = True
        self.selected_y_channel = None
        self.channel_y_ranges = {}

        self.channel_states = {}
        self.channel_rows = []
        self.row_channels_key = tuple()

        self._ignore_slider = False
        self._ignore_channel_signal = False
        self._ignore_y_signal = False
        self._hidden_channel_count = 0

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="EEGHeavyWorker")
        self._load_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="EEGLoadWorker")
        self._overview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="EEGOverviewWorker")
        self._worker_queue = queue.Queue()
        self._load_future = None
        self._load_token = 0
        self._is_loading = False
        self._overview_future = None
        self._overview_pending_snapshot = None
        self._overview_token = 0
        self._heavy_future = None
        self._heavy_pending = False
        self._render_token = 0
        self._last_applied_token = -1
        self._closed = False

        self._cmap_lut = pg.colormap.get("viridis").getLookupTable(0.0, 1.0, 256)

        self._build_ui()
        self._setup_worker_poll()

        if data_file:
            self.load_data(data_file)
        else:
            self._render_empty("Open a data file to start")

    def _build_ui(self):
        self.setWindowTitle(f"EEG Data Viewer ({QT_BINDING} + PyQtGraph)")
        self.resize(1680, 960)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root_layout.addWidget(splitter)

        left_panel = QtWidgets.QWidget()
        left_panel.setMinimumWidth(320)
        left_panel.setMaximumWidth(420)
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        top_btn_row = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Open File")
        self.btn_refresh = QtWidgets.QPushButton("Refresh")
        top_btn_row.addWidget(self.btn_open)
        top_btn_row.addWidget(self.btn_refresh)
        left_layout.addLayout(top_btn_row)

        # Sampling rate control
        sr_row = QtWidgets.QHBoxLayout()
        sr_label = QtWidgets.QLabel("Sampling rate (Hz)")
        self.fs_spin = QtWidgets.QSpinBox()
        self.fs_spin.setRange(1, 20000)
        self.fs_spin.setValue(int(self.model.fs))
        self.fs_spin.setSingleStep(1)
        sr_row.addWidget(sr_label)
        sr_row.addWidget(self.fs_spin, 1)
        left_layout.addLayout(sr_row)

        self.filter_checkbox = QtWidgets.QCheckBox("Filter (BP + Notch)")
        left_layout.addWidget(self.filter_checkbox)

        filter_params_layout = QtWidgets.QGridLayout()
        filter_params_layout.addWidget(QtWidgets.QLabel("BP Low (Hz):"), 0, 0)
        self.bp_low_spin = QtWidgets.QDoubleSpinBox()
        self.bp_low_spin.setRange(0.01, 1000.0)
        self.bp_low_spin.setValue(self.model.bp_band[0])
        self.bp_low_spin.setDecimals(2)
        filter_params_layout.addWidget(self.bp_low_spin, 0, 1)

        filter_params_layout.addWidget(QtWidgets.QLabel("BP High (Hz):"), 1, 0)
        self.bp_high_spin = QtWidgets.QDoubleSpinBox()
        self.bp_high_spin.setRange(0.1, 5000.0)
        self.bp_high_spin.setValue(self.model.bp_band[1])
        self.bp_high_spin.setDecimals(1)
        filter_params_layout.addWidget(self.bp_high_spin, 1, 1)

        filter_params_layout.addWidget(QtWidgets.QLabel("Notch (Hz):"), 2, 0)
        self.notch_spin = QtWidgets.QDoubleSpinBox()
        self.notch_spin.setRange(0.0, 1000.0)
        self.notch_spin.setValue(self.model.notch_freq)
        self.notch_spin.setDecimals(1)
        filter_params_layout.addWidget(self.notch_spin, 2, 1)

        left_layout.addLayout(filter_params_layout)

        mode_row = QtWidgets.QHBoxLayout()
        mode_label = QtWidgets.QLabel("Spectrum Mode")
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Spectrogram", "PSD", "Sleep Bands"])
        mode_row.addWidget(mode_label)
        mode_row.addWidget(self.mode_combo, 1)
        left_layout.addLayout(mode_row)

        ov_ch_row = QtWidgets.QHBoxLayout()
        ov_ch_label = QtWidgets.QLabel("Overview Ch")
        self.ov_ch_combo = QtWidgets.QComboBox()
        ov_ch_row.addWidget(ov_ch_label)
        ov_ch_row.addWidget(self.ov_ch_combo, 1)
        left_layout.addLayout(ov_ch_row)

        yaxis_row = QtWidgets.QHBoxLayout()
        self.auto_y_checkbox = QtWidgets.QCheckBox("Auto Y-Axis")
        self.auto_y_checkbox.setChecked(True)
        yaxis_row.addWidget(self.auto_y_checkbox)
        left_layout.addLayout(yaxis_row)

        manual_y_row = QtWidgets.QHBoxLayout()
        manual_y_label_min = QtWidgets.QLabel("Selected Ch Y Min:")
        self.y_min_spin = QtWidgets.QDoubleSpinBox()
        self.y_min_spin.setRange(-1000000, 1000000)
        self.y_min_spin.setValue(-100.0)
        self.y_min_spin.setEnabled(False)

        manual_y_label_max = QtWidgets.QLabel("Y Max:")
        self.y_max_spin = QtWidgets.QDoubleSpinBox()
        self.y_max_spin.setRange(-1000000, 1000000)
        self.y_max_spin.setValue(100.0)
        self.y_max_spin.setEnabled(False)

        manual_y_row.addWidget(manual_y_label_min)
        manual_y_row.addWidget(self.y_min_spin)
        manual_y_row.addWidget(manual_y_label_max)
        manual_y_row.addWidget(self.y_max_spin)
        left_layout.addLayout(manual_y_row)

        ch_title = QtWidgets.QLabel("Channels")
        ch_title.setStyleSheet("font-weight: 600;")
        left_layout.addWidget(ch_title)

        self.channel_list = QtWidgets.QListWidget()
        self.channel_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.channel_list.setAlternatingRowColors(True)
        left_layout.addWidget(self.channel_list, 1)

        nav_row = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton("<< Prev")
        self.btn_next = QtWidgets.QPushButton("Next >>")
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        left_layout.addLayout(nav_row)

        self.status_label = QtWidgets.QLabel("Ready")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #334155;")
        left_layout.addWidget(self.status_label)

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(8)

        self.header_label = QtWidgets.QLabel("EEG Data Viewer")
        self.header_label.setStyleSheet("font-weight: 600; color: #0f172a;")
        right_layout.addWidget(self.header_label)

        self.right_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setHandleWidth(6)

        overview_panel = QtWidgets.QWidget()
        overview_layout = QtWidgets.QVBoxLayout(overview_panel)
        overview_layout.setContentsMargins(0, 0, 0, 0)
        overview_layout.setSpacing(0)

        self.overview_plot = pg.PlotWidget()
        self._style_plot(self.overview_plot)
        self.overview_plot.setMinimumHeight(90)
        self.overview_plot.setMaximumHeight(260)
        self.overview_plot.setLabel("left", "Norm Amp (z)")
        self.overview_plot.setLabel("bottom", "Time (s)")
        self.overview_curve = self.overview_plot.plot([], [], pen=pg.mkPen("#475569", width=1.0))
        self.overview_region = pg.LinearRegionItem(values=(0.0, 1.0), brush=pg.mkBrush(167, 243, 208, 85), movable=False)
        self.overview_plot.addItem(self.overview_region)
        overview_layout.addWidget(self.overview_plot)

        channels_panel = QtWidgets.QWidget()
        channels_panel_layout = QtWidgets.QVBoxLayout(channels_panel)
        channels_panel_layout.setContentsMargins(0, 0, 0, 0)
        channels_panel_layout.setSpacing(0)

        self.channels_container = QtWidgets.QWidget()
        self.channels_layout = QtWidgets.QVBoxLayout(self.channels_container)
        self.channels_layout.setContentsMargins(0, 0, 0, 0)
        self.channels_layout.setSpacing(6)
        channels_panel_layout.addWidget(self.channels_container)

        self.right_splitter.addWidget(overview_panel)
        self.right_splitter.addWidget(channels_panel)
        self.right_splitter.setStretchFactor(0, self.TOP_BOTTOM_RATIO[0])
        self.right_splitter.setStretchFactor(1, self.TOP_BOTTOM_RATIO[1])
        self.right_splitter.setSizes([200, 800])
        right_layout.addWidget(self.right_splitter, 1)

        slider_area = QtWidgets.QWidget()
        slider_layout = QtWidgets.QVBoxLayout(slider_area)
        slider_layout.setContentsMargins(0, 0, 0, 0)
        slider_layout.setSpacing(3)

        self.slider_info_label = QtWidgets.QLabel("Start: 0.00 s")
        self.time_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(0)
        self.time_slider.setSingleStep(1)

        slider_layout.addWidget(self.slider_info_label)
        slider_layout.addWidget(self.time_slider)
        right_layout.addWidget(slider_area)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([320, 1320])

        self.btn_open.clicked.connect(self._on_open)
        self.btn_refresh.clicked.connect(self._on_refresh)
        self.btn_prev.clicked.connect(self._on_prev)
        self.btn_next.clicked.connect(self._on_next)
        self.filter_checkbox.toggled.connect(self._on_filter_toggled)
        self.bp_low_spin.valueChanged.connect(self._on_filter_params_changed)
        self.bp_high_spin.valueChanged.connect(self._on_filter_params_changed)
        self.notch_spin.valueChanged.connect(self._on_filter_params_changed)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.ov_ch_combo.currentIndexChanged.connect(self._on_ov_ch_changed)
        self.auto_y_checkbox.toggled.connect(self._on_auto_y_toggled)
        self.y_min_spin.valueChanged.connect(self._on_manual_y_changed)
        self.y_max_spin.valueChanged.connect(self._on_manual_y_changed)
        self.fs_spin.valueChanged.connect(self._on_fs_changed)
        self.channel_list.itemChanged.connect(self._on_channel_item_changed)
        self.channel_list.currentItemChanged.connect(self._on_channel_selection_changed)
        self.time_slider.valueChanged.connect(self._on_slider_value_changed)
        self.time_slider.sliderReleased.connect(self._on_slider_released)

        self.overview_plot.scene().sigMouseClicked.connect(self._on_overview_clicked)

    def _setup_worker_poll(self):
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(40)
        self._poll_timer.timeout.connect(self._drain_worker_queue)
        self._poll_timer.start()

    def _style_plot(self, plot_widget):
        plot_widget.setBackground("#FCFDFE")
        plot_widget.showGrid(x=True, y=True, alpha=0.18)
        plot_widget.setMouseEnabled(x=False, y=False)
        plot_widget.setMenuEnabled(False)
        item = plot_widget.getPlotItem()
        item.hideButtons()
        item.getAxis("left").setPen(pg.mkPen("#94A3B8"))
        item.getAxis("bottom").setPen(pg.mkPen("#94A3B8"))

    def _set_status(self, text):
        self.status_label.setText(text)

    def _set_header(self, text):
        self.header_label.setText(text)

    def _set_loading_state(self, is_loading):
        self._is_loading = bool(is_loading)
        controls = [
            self.btn_open,
            self.btn_refresh,
            self.btn_prev,
            self.btn_next,
            self.filter_checkbox,
            self.bp_low_spin,
            self.bp_high_spin,
            self.notch_spin,
            self.mode_combo,
            self.ov_ch_combo,
            self.auto_y_checkbox,
            self.y_min_spin,
            self.y_max_spin,
            self.fs_spin,
            self.channel_list,
            self.time_slider,
        ]
        for control in controls:
            control.setEnabled(not self._is_loading)
        if not self._is_loading:
            self.y_min_spin.setEnabled(not self.auto_y_axis)
            self.y_max_spin.setEnabled(not self.auto_y_axis)

    def _selected_y_channel(self):
        item = self.channel_list.currentItem()
        if item is not None:
            return item.data(QtCore.Qt.UserRole) or item.text()
        if self.selected_y_channel in self.model.channels:
            return self.selected_y_channel
        active = self._active_channels()
        if active:
            return active[0]
        if self.model.channels:
            return self.model.channels[0]
        return None

    def _channel_y_range(self, channel):
        return self.channel_y_ranges.get(channel, (-100.0, 100.0))

    def _sync_y_controls_from_selected_channel(self):
        channel = self._selected_y_channel()
        self.selected_y_channel = channel
        self._ignore_y_signal = True
        if channel is None:
            self.y_min_spin.setValue(-100.0)
            self.y_max_spin.setValue(100.0)
        else:
            y_min, y_max = self._channel_y_range(channel)
            self.y_min_spin.setValue(float(y_min))
            self.y_max_spin.setValue(float(y_max))
        self._ignore_y_signal = False

    def _time_axis_label(self, channel):
        unit = self.model.get_channel_unit(channel)
        if unit == "unknown":
            return channel
        return f"{channel} ({unit})"

    def _psd_axis_label(self, channel):
        unit = self.model.get_channel_unit(channel)
        if unit == "unknown":
            return "PSD"
        return f"PSD ({unit}²/Hz)"

    def _set_default_bottom_ticks(self, plot_widget):
        try:
            plot_widget.getPlotItem().getAxis("bottom").setTicks(None)
        except Exception:
            pass

    def _format_ratio(self, value):
        value = float(value)
        if not np.isfinite(value):
            return "n/a"
        if value > 99.0:
            return ">99"
        return f"{value:.2f}"

    def _render_empty(self, message):
        self._set_header(f"EEG Data Viewer | {message}")
        self._set_status(message)
        self.overview_curve.setData([], [])
        self.overview_region.setRegion((0.0, 1.0))
        self._ensure_channel_rows([])

    def _active_channels(self):
        channels = [ch for ch in self.model.channels if self.channel_states.get(ch, False)]
        self._hidden_channel_count = max(0, len(channels) - self.MAX_VISIBLE_CHANNELS)
        return channels[: self.MAX_VISIBLE_CHANNELS]

    def _ensure_channel_rows(self, channels):
        key = tuple(channels)
        if key == self.row_channels_key:
            return

        while self.channels_layout.count() > 0:
            item = self.channels_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.channel_rows = []
        self.row_channels_key = key

        for ch in channels:
            row_widget = QtWidgets.QWidget()
            row_widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            row_layout = QtWidgets.QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)

            time_plot = pg.PlotWidget()
            spec_plot = pg.PlotWidget()
            self._style_plot(time_plot)
            self._style_plot(spec_plot)
            time_plot.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            spec_plot.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
            time_plot.setMinimumHeight(self.MIN_CHANNEL_ROW_HEIGHT)
            spec_plot.setMinimumHeight(self.MIN_CHANNEL_ROW_HEIGHT)

            time_curve = time_plot.plot([], [], pen=pg.mkPen("#0F172A", width=1.0))
            dead_text = pg.TextItem("NO DYNAMIC SIGNAL", color=(220, 38, 38), anchor=(0.5, 0.5))
            dead_text.setVisible(False)
            time_plot.addItem(dead_text)

            placeholder = pg.TextItem("Waiting...", color=(100, 116, 139), anchor=(0.5, 0.5))
            spec_plot.addItem(placeholder)
            spec_plot.setXRange(0.0, 1.0)
            spec_plot.setYRange(0.0, 1.0)
            placeholder.setPos(0.5, 0.5)

            row_layout.addWidget(time_plot, self.TIME_SPEC_RATIO[0])
            row_layout.addWidget(spec_plot, self.TIME_SPEC_RATIO[1])

            row = ChannelRow(
                channel=ch,
                container=row_widget,
                time_plot=time_plot,
                time_curve=time_curve,
                dead_text=dead_text,
                spec_plot=spec_plot,
                spec_placeholder=placeholder,
            )
            self.channel_rows.append(row)
            self.channels_layout.addWidget(row_widget, 1)

    def _populate_channel_list(self):
        self._ignore_channel_signal = True
        self.channel_list.clear()
        self.ov_ch_combo.clear()
        
        for ch in self.model.channels:
            unit = self.model.get_channel_unit(ch)
            label = ch if unit == "unknown" else f"{ch} ({unit})"
            item = QtWidgets.QListWidgetItem(label)
            item.setData(QtCore.Qt.UserRole, ch)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            checked = self.channel_states.get(ch, False)
            item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
            self.channel_list.addItem(item)
            self.ov_ch_combo.addItem(label, ch)
            
        self._ignore_channel_signal = False
        if self.channel_list.count() > 0:
            selected_index = 0
            if self.selected_y_channel in self.model.channels:
                selected_index = self.model.channels.index(self.selected_y_channel)
            self.channel_list.setCurrentRow(selected_index)
        self._sync_y_controls_from_selected_channel()

    def _configure_slider(self, reset_to_start=False):
        if not self.model.has_data:
            self._ignore_slider = True
            self.time_slider.setMinimum(0)
            self.time_slider.setMaximum(0)
            self.time_slider.setValue(0)
            self._ignore_slider = False
            self.slider_info_label.setText("Start: 0.00 s")
            return

        max_start_idx = max(0, len(self.model.time_array) - self.model.samples_per_epoch)
        step = max(1, int(round(self.model.fs * 0.05)))

        self._ignore_slider = True
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(max_start_idx)
        self.time_slider.setSingleStep(step)
        self.time_slider.setPageStep(max(step, self.model.samples_per_epoch // 4))
        if reset_to_start:
            self.time_slider.setValue(0)
        self._ignore_slider = False

    def _slider_value_to_start_sec(self, slider_value):
        if not self.model.has_data:
            return 0.0
        idx = int(np.clip(slider_value, 0, max(0, len(self.model.time_array) - 1)))
        return float(self.model.time_array[idx])

    def _set_slider_from_start_sec(self, start_sec):
        if not self.model.has_data:
            return
        idx = int((start_sec - self.model.time_start) * self.model.fs)
        idx = int(np.clip(idx, self.time_slider.minimum(), self.time_slider.maximum()))
        self._ignore_slider = True
        self.time_slider.setValue(idx)
        self._ignore_slider = False

    def load_data(self, data_file):
        if self._is_loading:
            self._set_status("Already loading a file")
            return

        data_file = str(data_file)
        self._load_token += 1
        token = self._load_token
        self._render_token += 1
        self._heavy_pending = False
        self._set_loading_state(True)
        self._set_header(f"EEG Data Viewer | Loading {Path(data_file).name}")
        self._set_status("Loading data in background...")
        self._mark_spectrum_stale("Loading...")

        fs = self.model.fs
        epoch_sec = self.model.epoch_sec
        bp_band = self.model.bp_band
        notch_freq = self.model.notch_freq
        notch_q = self.model.notch_q

        self._load_future = self._load_executor.submit(
            self._load_model_in_worker,
            data_file,
            fs,
            epoch_sec,
            bp_band,
            notch_freq,
            notch_q,
        )

        def _done_callback(fut, load_token=token):
            try:
                model = fut.result()
                self._worker_queue.put(("load_ok", load_token, model))
            except Exception as exc:
                self._worker_queue.put(("load_error", load_token, exc))

        self._load_future.add_done_callback(_done_callback)

    def _load_model_in_worker(self, data_file, fs, epoch_sec, bp_band, notch_freq, notch_q):
        model = EEGDataModel(fs=fs, epoch_sec=epoch_sec, bp_band=bp_band, notch_freq=notch_freq, notch_q=notch_q)
        suffix = Path(str(data_file)).suffix.lower()
        if suffix == ".edf":
            model.load_edf(data_file)
        else:
            model.load_csv(data_file)
        return model

    def _apply_loaded_model(self, token, model):
        if token != self._load_token:
            return

        old_model = self.model
        self.model = model
        try:
            old_model.close()
        except Exception:
            pass
        self.fs_spin.blockSignals(True)
        self.fs_spin.setValue(int(round(self.model.fs)))
        self.fs_spin.blockSignals(False)
        self.current_start_sec = self.model.time_start
        self.current_epoch = 0

        self.channel_states = {ch: (i < 2) for i, ch in enumerate(self.model.channels)}
        if self.model.channels and not any(self.channel_states.values()):
            self.channel_states[self.model.channels[0]] = True
        self.channel_y_ranges = {ch: self.channel_y_ranges.get(ch, (-100.0, 100.0)) for ch in self.model.channels}
        self.selected_y_channel = self.model.channels[0] if self.model.channels else None

        self._populate_channel_list()
        self._configure_slider(reset_to_start=True)
        self._set_loading_state(False)
        self._request_render(heavy=True)

    def _request_render(self, heavy=True):
        if self._is_loading:
            return
        self._render_light()
        if heavy:
            self._render_token += 1
            self._heavy_pending = True
            self._mark_spectrum_stale("Rendering...")
            self._try_start_heavy_job()

    def _render_light(self):
        if self._is_loading:
            self._set_status("Loading data in background...")
            return
        if not self.model.has_data:
            self._render_empty("Open a data file to start")
            return

        channels = self._active_channels()
        if not channels:
            self._ensure_channel_rows([])
            self._set_header("EEG Data Viewer | Select at least one channel")
            self._set_status("Select at least one channel")
            return

        self._ensure_channel_rows(channels)

        start_idx, end_idx, self.current_start_sec, self.current_epoch = self.model.get_epoch_indices(self.current_start_sec)
        if end_idx <= start_idx:
            self._set_status("Empty window")
            return

        epoch_time = self.model.time_array[start_idx:end_idx]
        self._set_slider_from_start_sec(self.current_start_sec)
        self.slider_info_label.setText(f"Start: {self.current_start_sec:.2f} s")

        ov_channel = self.ov_ch_combo.currentData()
        if not ov_channel and self.model.channels:
            ov_channel = self.model.channels[0]
            
        if ov_channel:
            use_filtered_overview = self.apply_filter and self.model.has_filtered_channel(ov_channel)
            overview = self.model.get_cached_overview(ov_channel, filtered=use_filtered_overview)
            if overview is not None:
                ov_x, ov_y = overview
                self.overview_curve.setData(ov_x, ov_y, connect="finite")
                self.overview_plot.setTitle(f"Overview: {ov_channel} (normalized z-score)")
            else:
                self.overview_curve.setData([], [])
                self.overview_plot.setTitle(f"Overview: {ov_channel} (building full overview...)")
                self._request_overview(ov_channel, use_filtered_overview)
            self.overview_plot.setXRange(self.model.time_start, self.model.time_end, padding=0.0)
            self.overview_plot.setYRange(-4.5, 4.5, padding=0.0)

            start_t = float(self.model.time_array[start_idx])
            end_t = float(self.model.time_array[end_idx - 1])
            self.overview_region.setRegion((start_t, end_t))

        for row in self.channel_rows:
            try:
                signal = self.model.get_signal_segment(row.channel, start_idx, end_idx, filtered=self.apply_filter)
            except Exception as exc:
                self._set_status(f"Failed to read signal window: {exc}")
                return
            row.time_curve.setData(epoch_time, signal)
            row.time_plot.setLabel("left", self._time_axis_label(row.channel))
            row.time_plot.setLabel("bottom", "Time (s)")

            y_min = float(np.min(signal))
            y_max = float(np.max(signal))
            pad = max(1e-6, (y_max - y_min) * 0.08)
            if y_min == y_max:
                pad = max(1.0, abs(y_min) * 0.1)
                
            if self.auto_y_axis:
                plot_y_min = y_min - pad
                plot_y_max = y_max + pad
            else:
                plot_y_min, plot_y_max = self._channel_y_range(row.channel)
                if plot_y_max <= plot_y_min:
                    plot_y_min = y_min - pad
                    plot_y_max = y_max + pad

            row.time_plot.setXRange(float(epoch_time[0]), float(epoch_time[-1]), padding=0.0)
            row.time_plot.setYRange(plot_y_min, plot_y_max, padding=0.0)

            is_dead = np.allclose(signal, signal[0], atol=1e-5)
            row.dead_text.setVisible(bool(is_dead))
            row.dead_text.setPos((float(epoch_time[0]) + float(epoch_time[-1])) * 0.5, (plot_y_min + plot_y_max) * 0.5)

        file_name = Path(self.model.data_file).name if self.model.data_file else "(none)"
        hidden = f" | Hidden channels: {self._hidden_channel_count}" if self._hidden_channel_count else ""
        filter_flag = "ON" if self.apply_filter else "OFF"
        mode = self.spec_mode
        analysis = f" | Sleep window: {self.sleep_epoch_sec:.0f}s" if mode == "Sleep Bands" else ""
        self._set_header(
            f"File: {file_name} | Epoch: {self.current_epoch + 1}/{self.model.total_epochs} | "
            f"Window: {start_t:.2f}-{end_t:.2f}s | Filter: {filter_flag} | Mode: {mode}{analysis}{hidden}"
        )

        if self._heavy_future is None and not self._heavy_pending:
            self._set_status("Ready")
        else:
            status = "Rendering sleep bands in background..." if self.spec_mode == "Sleep Bands" else "Rendering spectrum in background..."
            self._set_status(status)

    def _mark_spectrum_stale(self, text):
        for row in self.channel_rows:
            row.spec_plot.clear()
            row.spec_plot.setXRange(0.0, 1.0)
            row.spec_plot.setYRange(0.0, 1.0)
            row.spec_placeholder = pg.TextItem(text, color=(100, 116, 139), anchor=(0.5, 0.5))
            row.spec_plot.addItem(row.spec_placeholder)
            row.spec_placeholder.setPos(0.5, 0.5)

    def _collect_snapshot(self):
        if self._is_loading:
            return None
        if not self.model.has_data:
            return None

        channels = self._active_channels()
        if not channels:
            return None

        if self.spec_mode == "Sleep Bands":
            start_idx, end_idx, _ = self.model.get_window_indices(self.current_start_sec, self.sleep_epoch_sec)
        else:
            start_idx, end_idx, _, _ = self.model.get_epoch_indices(self.current_start_sec)
        if end_idx <= start_idx:
            return None

        return {
            "token": self._render_token,
            "model": self.model,
            "model_version": self.model.version,
            "channels": channels,
            "start_idx": int(start_idx),
            "end_idx": int(end_idx),
            "mode": self.spec_mode,
            "filtered": bool(self.apply_filter),
            "sleep_epoch_sec": float(self.sleep_epoch_sec),
        }

    def _try_start_heavy_job(self):
        if self._closed:
            return
        if self._heavy_future is not None:
            return
        if not self._heavy_pending:
            return

        snapshot = self._collect_snapshot()
        if snapshot is None:
            self._heavy_pending = False
            return

        self._heavy_pending = False
        self._heavy_future = self._executor.submit(self._compute_heavy_payload, snapshot)

        def _done_callback(fut, token=snapshot["token"]):
            try:
                payload = fut.result()
                self._worker_queue.put(("ok", token, payload))
            except Exception as exc:
                self._worker_queue.put(("error", token, exc))

        self._heavy_future.add_done_callback(_done_callback)

    def _request_overview(self, channel, filtered):
        self._overview_token += 1
        snapshot = {
            "token": self._overview_token,
            "model": self.model,
            "model_version": self.model.version,
            "channel": channel,
            "filtered": bool(filtered),
            "max_points": 30000,
        }
        self._overview_pending_snapshot = snapshot
        self._try_start_overview_job()

    def _try_start_overview_job(self):
        if self._closed or self._is_loading:
            return
        if self._overview_future is not None:
            return
        snapshot = self._overview_pending_snapshot
        if snapshot is None:
            return
        self._overview_pending_snapshot = None
        self._overview_future = self._overview_executor.submit(self._compute_overview_payload, snapshot)

        def _done_callback(fut, token=snapshot["token"]):
            try:
                payload = fut.result()
                self._worker_queue.put(("overview_ok", token, payload))
            except Exception as exc:
                self._worker_queue.put(("overview_error", token, exc))

        self._overview_future.add_done_callback(_done_callback)

    def _compute_overview_payload(self, snapshot):
        model = snapshot["model"]
        overview = model.get_overview(
            snapshot["channel"],
            filtered=snapshot["filtered"],
            max_points=snapshot["max_points"],
        )
        return {
            "token": snapshot["token"],
            "model_version": snapshot["model_version"],
            "channel": snapshot["channel"],
            "filtered": snapshot["filtered"],
            "overview": overview,
        }

    def _compute_heavy_payload(self, snapshot):
        model = snapshot["model"]
        payload = {
            "token": snapshot["token"],
            "model_version": snapshot["model_version"],
            "channels": list(snapshot["channels"]),
            "start_idx": snapshot["start_idx"],
            "end_idx": snapshot["end_idx"],
            "mode": snapshot["mode"],
            "filtered": snapshot["filtered"],
            "sleep_epoch_sec": snapshot["sleep_epoch_sec"],
            "spectra": {},
        }

        for ch in snapshot["channels"]:
            segment = model.get_signal_segment(
                ch,
                snapshot["start_idx"],
                snapshot["end_idx"],
                filtered=snapshot["filtered"],
            )
            if len(segment) < 8 or np.allclose(segment, segment[0], atol=1e-5):
                payload["spectra"][ch] = None
                continue
            if snapshot["mode"] == "Sleep Bands":
                payload["spectra"][ch] = model.get_sleep_bands(
                    ch,
                    snapshot["start_idx"],
                    snapshot["end_idx"],
                    filtered=snapshot["filtered"],
                    epoch_sec=snapshot["sleep_epoch_sec"],
                )
            else:
                payload["spectra"][ch] = model.get_spectrum(
                    ch,
                    snapshot["start_idx"],
                    snapshot["end_idx"],
                    filtered=snapshot["filtered"],
                    mode=snapshot["mode"],
                )
        return payload

    def _drain_worker_queue(self):
        while True:
            try:
                tag, token, payload = self._worker_queue.get_nowait()
            except queue.Empty:
                break

            if tag == "ok":
                self._apply_heavy_payload(token, payload)
            elif tag == "load_ok":
                self._load_future = None
                self._apply_loaded_model(token, payload)
            elif tag == "load_error":
                self._load_future = None
                if token == self._load_token:
                    self._set_loading_state(False)
                    if self.model.has_data:
                        self._request_render(heavy=True)
                        self._set_status(f"Failed to load: {payload}")
                    else:
                        self._render_empty(f"Failed to load: {payload}")
            elif tag == "overview_ok":
                self._apply_overview_payload(token, payload)
            elif tag == "overview_error":
                self._set_status(f"Overview render failed: {payload}")
            else:
                self._set_status(f"Background render failed: {payload}")

        if self._heavy_future is not None and self._heavy_future.done():
            self._heavy_future = None

        if self._overview_future is not None and self._overview_future.done():
            self._overview_future = None

        if self._heavy_future is None and self._heavy_pending:
            self._try_start_heavy_job()

        if self._overview_future is None and self._overview_pending_snapshot is not None:
            self._try_start_overview_job()

    def _apply_overview_payload(self, token, payload):
        if self._closed or self._is_loading:
            return
        if payload["model_version"] != self.model.version:
            return
        ov_channel = self.ov_ch_combo.currentData()
        if payload["channel"] != ov_channel:
            return
        expected_filtered = bool(self.apply_filter and self.model.has_filtered_channel(ov_channel))
        if bool(payload["filtered"]) != expected_filtered:
            return

        ov_x, ov_y = payload["overview"]
        self.overview_curve.setData(ov_x, ov_y, connect="finite")
        self.overview_plot.setTitle(f"Overview: {ov_channel} (normalized z-score)")
        self.overview_plot.setXRange(self.model.time_start, self.model.time_end, padding=0.0)
        self.overview_plot.setYRange(-4.5, 4.5, padding=0.0)

    def _apply_heavy_payload(self, token, payload):
        if self._closed:
            return
        if token != self._render_token:
            return
        if payload["model_version"] != self.model.version:
            return

        if payload["mode"] != self.spec_mode:
            return

        if self.spec_mode == "Sleep Bands":
            start_idx, end_idx, _ = self.model.get_window_indices(self.current_start_sec, self.sleep_epoch_sec)
        else:
            start_idx, end_idx, _, _ = self.model.get_epoch_indices(self.current_start_sec)
        if start_idx != payload["start_idx"] or end_idx != payload["end_idx"]:
            return

        expected_channels = self._active_channels()
        if payload["channels"] != expected_channels:
            return

        start_t = float(self.model.time_array[start_idx])
        end_t = float(self.model.time_array[end_idx - 1])

        for row in self.channel_rows:
            row.spec_plot.clear()
            self._set_default_bottom_ticks(row.spec_plot)
            row.spec_plot.setLabel("bottom", "Time (s)" if self.spec_mode == "Spectrogram" else "Frequency (Hz)")
            spectrum = payload["spectra"].get(row.channel)

            if spectrum is None:
                row.spec_plot.getPlotItem().setLogMode(False, False)
                placeholder = pg.TextItem("No spectrum", color=(100, 116, 139), anchor=(0.5, 0.5))
                row.spec_plot.addItem(placeholder)
                row.spec_plot.setXRange(0.0, 1.0)
                row.spec_plot.setYRange(0.0, 1.0)
                placeholder.setPos(0.5, 0.5)
                row.spec_placeholder = placeholder
                continue

            if spectrum["kind"] == "PSD":
                row.spec_plot.getPlotItem().setLogMode(False, True)
                row.spec_plot.setLabel("left", self._psd_axis_label(row.channel))
                freq = spectrum["freq"]
                power = spectrum["power"]
                row.spec_plot.plot(freq, power, pen=pg.mkPen("#2563EB", width=1.0))
                max_f = float(freq[-1]) if len(freq) else 120.0
                row.spec_plot.setXRange(0.0, min(120.0, max_f if max_f > 0 else 120.0), padding=0.0)
            elif spectrum["kind"] == "SleepBands":
                row.spec_plot.getPlotItem().setLogMode(False, False)
                row.spec_plot.setLabel("left", "Relative Power (%)")
                row.spec_plot.setLabel("bottom", "Band")

                bands = spectrum["bands"]
                relative = np.asarray(spectrum["relative_power"], dtype=float) * 100.0
                x_pos = np.arange(len(bands), dtype=float)
                colors = ["#2563EB", "#0D9488", "#F59E0B", "#7C3AED", "#64748B"]
                ticks = [(float(i), bands[i]) for i in range(len(bands))]
                row.spec_plot.getPlotItem().getAxis("bottom").setTicks([ticks])

                for i, value in enumerate(relative):
                    bar = pg.BarGraphItem(
                        x=[float(x_pos[i])],
                        height=[float(value)],
                        width=0.68,
                        brush=pg.mkBrush(colors[i % len(colors)]),
                        pen=pg.mkPen("#FFFFFF", width=0.8),
                    )
                    row.spec_plot.addItem(bar)
                    label = pg.TextItem(f"{value:.0f}%", color=(15, 23, 42), anchor=(0.5, 1.0))
                    label.setPos(float(x_pos[i]), min(98.0, float(value) + 5.0))
                    row.spec_plot.addItem(label)

                info = (
                    f"Dominant: {spectrum['dominant_band']} | "
                    f"Theta/Alpha: {self._format_ratio(spectrum['theta_alpha_ratio'])}"
                )
                summary = pg.TextItem(info, color=(51, 65, 85), anchor=(0.0, 0.0))
                summary.setPos(-0.45, 95.0)
                row.spec_plot.addItem(summary)
                row.spec_plot.setXRange(-0.6, max(4.6, len(bands) - 0.4), padding=0.0)
                row.spec_plot.setYRange(0.0, 100.0, padding=0.0)
            else:
                row.spec_plot.getPlotItem().setLogMode(False, False)
                row.spec_plot.setLabel("left", "Freq (Hz)")
                freq = spectrum["freq"]
                t_spec = spectrum["time"]
                p_log = spectrum["power_log"]
                if len(freq) and len(t_spec):
                    image = pg.ImageItem(p_log)
                    image.setLookupTable(self._cmap_lut)
                    low = float(np.percentile(p_log, 8))
                    high = float(np.percentile(p_log, 98))
                    if high <= low:
                        high = low + 1.0
                    image.setLevels((low, high))
                    x0 = start_t
                    x1 = end_t
                    y0 = float(freq[0])
                    y1 = float(freq[-1])
                    width = max(1e-6, x1 - x0)
                    height = max(1e-6, y1 - y0)
                    image.setRect(QtCore.QRectF(x0, y0, width, height))
                    row.spec_plot.addItem(image)
                    row.spec_plot.setXRange(start_t, end_t, padding=0.0)
                    row.spec_plot.setYRange(0.0, min(120.0, y1), padding=0.0)
                else:
                    placeholder = pg.TextItem("No spectrum", color=(100, 116, 139), anchor=(0.5, 0.5))
                    row.spec_plot.addItem(placeholder)
                    row.spec_plot.setXRange(0.0, 1.0)
                    row.spec_plot.setYRange(0.0, 1.0)
                    placeholder.setPos(0.5, 0.5)
                    row.spec_placeholder = placeholder

        self._last_applied_token = token
        if self.spec_mode == "Sleep Bands":
            self._set_status(f"Ready | Sleep band window: {start_t:.2f}-{end_t:.2f}s")
        else:
            self._set_status("Ready")

    def _on_overview_clicked(self, event):
        if not self.model.has_data:
            return
        if event.button() != QtCore.Qt.LeftButton:
            return

        scene_pos = event.scenePos()
        vb = self.overview_plot.getPlotItem().vb
        mouse_point = vb.mapSceneToView(scene_pos)
        target = float(mouse_point.x())
        self.current_start_sec = self.model.clamp_start_sec(target)
        self._request_render(heavy=True)

    def _on_fs_changed(self, value):
        try:
            self.model.set_fs(float(value))
        except Exception as exc:
            self._set_status(f"Failed to set sampling rate: {exc}")
            return
        # update UI components dependent on fs
        self._configure_slider(reset_to_start=False)
        # re-render with new sampling rate
        self._request_render(heavy=True)

    def _on_open(self):
        if self._is_loading:
            return
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select EEG file",
            "",
            "EEG Files (*.csv *.edf);;CSV Files (*.csv);;EDF Files (*.edf);;All Files (*.*)",
        )
        if not file_path:
            return
        self.load_data(file_path)

    def _on_refresh(self):
        if self._is_loading:
            return
        if not self.model.data_file:
            return
        self.load_data(self.model.data_file)

    def _on_prev(self):
        if not self.model.has_data or self.model.total_epochs <= 1:
            return
        self.current_epoch = max(0, self.current_epoch - 1)
        self.current_start_sec = self.model.time_start + self.current_epoch * self.model.epoch_sec
        self._request_render(heavy=True)

    def _on_next(self):
        if not self.model.has_data or self.model.total_epochs <= 1:
            return
        self.current_epoch = min(self.model.total_epochs - 1, self.current_epoch + 1)
        self.current_start_sec = self.model.time_start + self.current_epoch * self.model.epoch_sec
        self._request_render(heavy=True)

    def _on_filter_toggled(self, checked):
        self.apply_filter = bool(checked)
        self._request_render(heavy=True)

    def _on_filter_params_changed(self, _):
        bp_low = self.bp_low_spin.value()
        bp_high = self.bp_high_spin.value()
        notch_freq = self.notch_spin.value()
        try:
            self.model.set_filter_params(bp_low, bp_high, notch_freq)
        except Exception as exc:
            self._set_status(f"Invalid filter params: {exc}")
            return
        if self.apply_filter:
            self._request_render(heavy=True)

    def _on_mode_changed(self, text):
        self.spec_mode = str(text)
        self._request_render(heavy=True)

    def _on_ov_ch_changed(self, index):
        if self._ignore_channel_signal:
            return
        # A light render is enough since overview doesn't require spectrum thread
        self._request_render(heavy=False)

    def _on_auto_y_toggled(self, checked):
        self.auto_y_axis = bool(checked)
        self.y_min_spin.setEnabled(not checked)
        self.y_max_spin.setEnabled(not checked)
        self._request_render(heavy=False)

    def _on_manual_y_changed(self, value):
        if self._ignore_y_signal:
            return
        channel = self._selected_y_channel()
        if channel is None:
            return
        self.selected_y_channel = channel
        self.channel_y_ranges[channel] = (self.y_min_spin.value(), self.y_max_spin.value())
        if not self.auto_y_axis:
            self._request_render(heavy=False)

    def _on_channel_item_changed(self, item):
        if self._ignore_channel_signal:
            return
        ch = item.data(QtCore.Qt.UserRole) or item.text()
        self.channel_states[ch] = item.checkState() == QtCore.Qt.Checked
        if item.checkState() == QtCore.Qt.Checked:
            self.channel_list.setCurrentItem(item)
        self._request_render(heavy=True)

    def _on_channel_selection_changed(self, current, previous):
        if self._ignore_channel_signal:
            return
        self._sync_y_controls_from_selected_channel()

    def _on_slider_value_changed(self, value):
        if self._ignore_slider or not self.model.has_data:
            return
        self.current_start_sec = self._slider_value_to_start_sec(value)
        self._render_light()

    def _on_slider_released(self):
        if not self.model.has_data:
            return
        self._request_render(heavy=True)

    def closeEvent(self, event):
        self._closed = True
        if self._poll_timer is not None:
            self._poll_timer.stop()
        try:
            self.model.close()
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._load_executor.shutdown(wait=False, cancel_futures=True)
        self._overview_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

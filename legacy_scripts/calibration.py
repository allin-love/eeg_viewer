import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch

# ==========================================
# 0. 更克制的论文风格设置
# ==========================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.linewidth': 0.9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'axes.labelweight': 'regular',
    'axes.titleweight': 'semibold',
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'legend.frameon': False,
    'figure.dpi': 300,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    'mathtext.default': 'regular'
})

# ==========================================
# 1. 参数与滤波函数
# ==========================================
DATA_FILE = r"Z:\zrk\EEG\JH_blanktest0331\gd20260331_165252\eeg_filtered.csv"
FS = 250
BANDPASS = (0.5, 100)
START_SEC = 100
END_SEC = 600

def calibrate_filter(data, fs):
    nyq = 0.5 * fs
    b, a = butter(4, [BANDPASS[0] / nyq, BANDPASS[1] / nyq], btype='band')
    y = filtfilt(b, a, data)
    b_notch, a_notch = iirnotch(50.0, 30.0, fs)
    return filtfilt(b_notch, a_notch, y)

# ==========================================
# 2. 数据处理与通道分类
# ==========================================
print(f"正在加载并评估 EEG 通道数据 (CH2-CH7), 时间段: {START_SEC}-{END_SEC} s...")
df = pd.read_csv(DATA_FILE)

# eeg_channels = ['ch1','ch2', 'ch3', 'ch4', 'ch5', 'ch6', 'ch7','ch8']
# eeg_channels = ['ch1', 'ch2', 'ch3', 'ch4', 'ch5', 'ch6', 'ch8']
eeg_channels = ['ch1', 'ch2', 'ch3', 'ch4', 'ch5', 'ch6']
psd_results = {}
rms_results = {}

nperseg = FS * 4

def process_channel(ch_name):
    if ch_name not in df.columns:
        return None, None, False

    raw_sig = df[ch_name].values
    start_idx = int(max(START_SEC, 0) * FS)
    end_idx = int(min(END_SEC * FS, raw_sig.size))
    if end_idx <= start_idx:
        print(f"⚠️ 警告: {ch_name} 时间段无效，使用全段数据。")
        seg_sig = raw_sig
    else:
        seg_sig = raw_sig[start_idx:end_idx]

    # 判断是否为饱和/死通道
    if np.allclose(seg_sig, seg_sig[0], atol=1e-5):
        print(f"⚠️ 警告: {ch_name} 呈现饱和/纯直流状态！")
        return None, 0.0, False

    clean_sig = calibrate_filter(seg_sig, FS)
    f, Pxx = welch(clean_sig, fs=FS, nperseg=nperseg)
    rms = np.std(clean_sig)
    return (f, Pxx), rms, True

valid_eeg_psd = []
valid_channels = []

for ch in eeg_channels:
    psd, rms, is_valid = process_channel(ch)
    if is_valid:
        psd_results[ch] = psd
        rms_results[ch] = rms
        valid_eeg_psd.append(psd[1])
        valid_channels.append(ch)
        print(f"✅ {ch.upper()} 实测 RMS: {rms:.2f} uV_rms")

# ==========================================
# 3. 绘制优化后的 EEG PSD 图
# ==========================================
fig, ax = plt.subplots(figsize=(6.8, 3.8), constrained_layout=True)
ax.set_facecolor('white')

# 柔和但有区分度的配色
line_colors = ['#355C7D', '#C06C84', '#F0A202', '#4C78A8', '#8E6BBE', '#5AB4AC']

# ---------- 先画频段高亮，不遮挡曲线 ----------
band_specs = [
    (0.5, 4.0, '#D6DEE8', 'Delta'),
    (6.0, 9.0, '#F3DFC1', 'Theta')
]

for x0, x1, color, label in band_specs:
    ax.axvspan(
        x0, x1,
        color=color,
        alpha=0.35,
        lw=0,
        zorder=0
    )
    ax.text(
        (x0 + x1) / 2, 0.988, label,
        transform=ax.get_xaxis_transform(),
        ha='center', va='bottom',
        fontsize=8,
        color='#4B5563'
    )

# ---------- 再画各通道曲线 ----------
if valid_eeg_psd:
    f_axis = psd_results[valid_channels[0]][0]

    for idx, ch in enumerate(valid_channels):
        ax.semilogy(
            f_axis,
            psd_results[ch][1],
            color=line_colors[idx % len(line_colors)],
            alpha=0.85,
            linewidth=1.1,
            label=ch.upper(),
            zorder=2
        )

    # 平均曲线突出，但不要过粗
    mean_eeg_psd = np.mean(np.vstack(valid_eeg_psd), axis=0)
    ax.semilogy(
        f_axis,
        mean_eeg_psd,
        color='#0B3C78',
        linewidth=2.0,
        label='Mean',
        zorder=3
    )

    # ---------- 关键：手动限制 y 轴，避免 50 Hz notch 拉爆纵轴 ----------
    all_psd = np.vstack(valid_eeg_psd)
    positive_vals = all_psd[all_psd > 0]

    ymin = max(np.percentile(positive_vals, 5) * 0.9, 1e-4)
    ymax = np.percentile(positive_vals, 100)
    ax.set_ylim(ymin, ymax)

# ==========================================
# 4. 坐标轴与外观
# ==========================================
ax.set_xlim(0, 80)
ax.set_xticks(np.arange(0, 81, 10))

# 标题尽量短；如果是论文正文，建议直接删掉标题，放到 figure caption
ax.set_title('EEG PSD (CH2–CH7)', pad=6)

# 轴标题简化
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel(r'PSD ($\mu V^2$/Hz)')

# 更轻的边框与网格
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#4B5563')
ax.spines['bottom'].set_color('#4B5563')
ax.spines['left'].set_linewidth(0.9)
ax.spines['bottom'].set_linewidth(0.9)

ax.tick_params(axis='both', colors='#374151', width=0.8, length=4)

# 只保留主要网格，避免背景太花
ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.22)
ax.grid(True, axis='x', which='major', linestyle=':', linewidth=0.5, alpha=0.12)
ax.grid(False, which='minor')

# 图例放图外，不压住数据
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(
    by_label.values(),
    by_label.keys(),
    loc='upper left',
    bbox_to_anchor=(1.02, 1.00),
    borderaxespad=0.0,
    handlelength=2.8,
    ncol=1
)

plt.savefig('MultiChannel_Validation_Optimized.png', dpi=300, bbox_inches='tight')
print("\n✅ 优化图已生成: MultiChannel_Validation_Optimized.png")
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns # 使用 seaborn 画图更符合正刊审美
from scipy.signal import butter, filtfilt, iirnotch

# --- 配置 ---
DATA_FILE = r"Z:\zrk\EEG\JH_blanktest0331\gd20260331_165252\eeg_raw.csv"
# DATA_FILE = r"Z:\zrk\EEG\JH_blanktest0331\gd20260331_165252\eeg_filtered.csv"
FS = 250
CHANNELS = ['ch1','ch2', 'ch3', 'ch4', 'ch5', 'ch6' ]
DO_FILTER = False
HP_CUTOFF_HZ = 1.0
NOTCH_FREQ_HZ = 50.0
NOTCH_Q = 10.0

# --- 设置分析时间段 (在这里修改！) ---
# 建议跑两次：一次选安静睡觉的时间，一次选小鼠活动的时间
START_SEC = 10
END_SEC = 200   

def get_segmented_corr(df, start_s, end_s, fs, do_filter=True):
    start_idx = int(start_s * fs)
    end_idx = int(end_s * fs)
    
    # 切片
    segment = df.iloc[start_idx:end_idx][CHANNELS].copy()
    
    if do_filter:
        # 1Hz 高通 + 50Hz 陷波，抑制漂移和工频干扰
        nyq = 0.5 * fs
        b_hp, a_hp = butter(4, HP_CUTOFF_HZ / nyq, btype='high')
        b_notch, a_notch = iirnotch(NOTCH_FREQ_HZ / nyq, NOTCH_Q)
        for ch in CHANNELS:
            filtered = filtfilt(b_hp, a_hp, segment[ch])
            segment[ch] = filtfilt(b_notch, a_notch, filtered)
    
    return segment.corr()

# 加载并计算
df = pd.read_csv(DATA_FILE)
matrix = get_segmented_corr(df, START_SEC, END_SEC, FS, DO_FILTER)

# --- 绘图 ---
plt.figure(figsize=(8, 6.5))
sns.heatmap(matrix, annot=True, fmt=".2f", cmap='RdBu_r', vmin=0, vmax=1, 
            linewidths=.5, cbar_kws={"shrink": .8})
plt.title(f'Correlation Matrix ({START_SEC}s - {END_SEC}s)', weight='bold', pad=20)
plt.savefig(f'corr_{START_SEC}_{END_SEC}.png', dpi=300)
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch

# =========================
# 配置
# =========================
DATA_FILE = r"Z:\zrk\EEG\JH_blanktest0331\gd20260331_165252\eeg_raw.csv"   # 改成你的csv路径
FS = 250
CHANNELS = ['ch1', 'ch2', 'ch3', 'ch4', 'ch5', 'ch6']

START_SEC = 10
END_SEC = 200

# 是否做滤波
DO_FILTER = True

# 滤波参数
HP_CUTOFF = 1.0       # 1 Hz 高通
NOTCH_FREQ = 50.0     # 50 Hz 陷波
NOTCH_Q = 30.0

# 是否做标准化后再 PCA
# True: 每个通道减均值并除以标准差，适合看“结构”
# False: 只减均值，保留各通道相对幅值
STANDARDIZE_FOR_PCA = True


# =========================
# 工具函数
# =========================
def load_segment(csv_file, channels, fs, start_sec, end_sec):
    df = pd.read_csv(csv_file)
    start_idx = int(start_sec * fs)
    end_idx = int(end_sec * fs)
    seg = df.iloc[start_idx:end_idx][channels].copy()
    return seg


def preprocess_filter(df_seg, fs, hp_cutoff=1.0, notch_freq=50.0, notch_q=30.0):
    out = df_seg.copy()
    nyq = fs / 2.0

    # 高通
    b_hp, a_hp = butter(4, hp_cutoff / nyq, btype='high')

    # 陷波
    b_notch, a_notch = iirnotch(notch_freq, notch_q, fs)

    for ch in out.columns:
        x = out[ch].values.astype(float)
        x = filtfilt(b_hp, a_hp, x)
        x = filtfilt(b_notch, a_notch, x)
        out[ch] = x

    return out


def do_pca(df_seg, standardize=True):
    """
    输入:
        df_seg: DataFrame, 行=时间点, 列=通道
    输出:
        X_proc: PCA输入矩阵
        explained_variance_ratio: 每个主成分解释方差比例
        loadings: shape [n_channels, n_components]
        scores: shape [n_samples, n_components]
    """
    X = df_seg.values.astype(float)

    # 去均值
    X = X - X.mean(axis=0, keepdims=True)

    # 可选标准化
    if standardize:
        std = X.std(axis=0, ddof=1, keepdims=True)
        std[std == 0] = 1.0
        X = X / std

    # SVD
    # X = U S Vt
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    # explained variance ratio
    explained_variance = (S ** 2) / (X.shape[0] - 1)
    explained_variance_ratio = explained_variance / explained_variance.sum()

    # loadings: 每列是一个PC在各通道上的权重
    loadings = Vt.T

    # scores: 每个时间点在各PC上的投影
    scores = U * S

    return X, explained_variance_ratio, loadings, scores


def print_corr_matrix(df_seg, title="Correlation Matrix"):
    corr = df_seg.corr()
    print(f"\n{title}")
    print(corr.round(4))
    return corr


def print_pca_results(channels, explained_variance_ratio, loadings):
    print("\n=========================")
    print("PCA Explained Variance Ratio")
    print("=========================")
    for i, r in enumerate(explained_variance_ratio, start=1):
        print(f"PC{i}: {r:.4f}")

    print("\n=========================")
    print("PCA Loadings")
    print("=========================")
    for pc_idx in range(loadings.shape[1]):
        print(f"\nPC{pc_idx + 1}:")
        for ch, val in zip(channels, loadings[:, pc_idx]):
            print(f"  {ch}: {val:.4f}")


def plot_corr_matrix(corr, title):
    plt.figure(figsize=(7, 6))
    im = plt.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im, shrink=0.8)
    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title(title, weight='bold')

    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            plt.text(j, i, f"{corr.values[i, j]:.2f}",
                     ha='center', va='center', color='black', fontsize=10)

    plt.tight_layout()
    plt.show()


def plot_explained_variance(explained_variance_ratio):
    plt.figure(figsize=(7, 4))
    pcs = np.arange(1, len(explained_variance_ratio) + 1)
    plt.bar(pcs, explained_variance_ratio)
    plt.xticks(pcs)
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")
    plt.title("PCA Explained Variance")
    plt.tight_layout()
    plt.show()


def plot_loadings(channels, loadings, pcs_to_plot=[1, 2, 3]):
    for pc in pcs_to_plot:
        idx = pc - 1
        if idx >= loadings.shape[1]:
            continue
        plt.figure(figsize=(7, 4))
        plt.bar(channels, loadings[:, idx])
        plt.axhline(0, color='k', linewidth=1)
        plt.ylabel("Loading")
        plt.title(f"PC{pc} Loadings")
        plt.tight_layout()
        plt.show()


def plot_scores(scores, fs, start_sec, pcs_to_plot=[1, 2, 3], max_seconds_to_show=20):
    n_samples = scores.shape[0]
    max_n = min(n_samples, int(max_seconds_to_show * fs))
    t = np.arange(max_n) / fs + start_sec

    for pc in pcs_to_plot:
        idx = pc - 1
        if idx >= scores.shape[1]:
            continue
        plt.figure(figsize=(10, 3.5))
        plt.plot(t, scores[:max_n, idx], linewidth=1)
        plt.xlabel("Time (s)")
        plt.ylabel("Score")
        plt.title(f"PC{pc} Time Course (first {max_seconds_to_show}s)")
        plt.tight_layout()
        plt.show()


def plot_overlay(df_seg, channels, fs, start_sec, seconds_to_show=10, normalize=True, title="Channel Overlay"):
    n = min(len(df_seg), int(seconds_to_show * fs))
    t = np.arange(n) / fs + start_sec

    plt.figure(figsize=(12, 5))
    for ch in channels:
        x = df_seg[ch].values[:n].astype(float)
        if normalize:
            x = x - np.mean(x)
            s = np.std(x)
            if s > 0:
                x = x / s
        plt.plot(t, x, label=ch, linewidth=1)

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# =========================
# 主流程
# =========================
def main():
    print("Loading segment...")
    seg_raw = load_segment(DATA_FILE, CHANNELS, FS, START_SEC, END_SEC)

    print(f"Segment shape: {seg_raw.shape}")
    print(f"Time range: {START_SEC}s - {END_SEC}s")

    # 原始相关矩阵
    corr_raw = print_corr_matrix(seg_raw, title="Raw Correlation Matrix")
    plot_corr_matrix(corr_raw, title=f"Raw Correlation ({START_SEC}s - {END_SEC}s)")

    # 原始叠加图
    plot_overlay(
        seg_raw,
        CHANNELS,
        FS,
        START_SEC,
        seconds_to_show=10,
        normalize=True,
        title="Raw Channel Overlay (normalized)"
    )

    # 滤波
    if DO_FILTER:
        print("\nApplying 1 Hz high-pass + 50 Hz notch...")
        seg_proc = preprocess_filter(
            seg_raw,
            FS,
            hp_cutoff=HP_CUTOFF,
            notch_freq=NOTCH_FREQ,
            notch_q=NOTCH_Q
        )
    else:
        seg_proc = seg_raw.copy()

    # 滤波后相关矩阵
    corr_proc = print_corr_matrix(seg_proc, title="Processed Correlation Matrix")
    plot_corr_matrix(corr_proc, title=f"Processed Correlation ({START_SEC}s - {END_SEC}s)")

    # 滤波后叠加图
    plot_overlay(
        seg_proc,
        CHANNELS,
        FS,
        START_SEC,
        seconds_to_show=10,
        normalize=True,
        title="Processed Channel Overlay (normalized)"
    )

    # PCA
    print("\nRunning PCA...")
    X_proc, explained_variance_ratio, loadings, scores = do_pca(
        seg_proc,
        standardize=STANDARDIZE_FOR_PCA
    )

    print_pca_results(CHANNELS, explained_variance_ratio, loadings)

    # 作图
    plot_explained_variance(explained_variance_ratio)
    plot_loadings(CHANNELS, loadings, pcs_to_plot=[1, 2, 3])
    plot_scores(scores, FS, START_SEC, pcs_to_plot=[1, 2, 3], max_seconds_to_show=20)


if __name__ == "__main__":
    main()
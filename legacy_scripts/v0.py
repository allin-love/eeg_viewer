import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons
from scipy.signal import spectrogram

class ProcessedEEGBrowser:
    def __init__(self, data_file, fs=250, epoch_sec=4):
        print(f"正在加载已预处理数据: {data_file} ...")
        self.df = pd.read_csv(data_file)
        self.fs = fs
        self.epoch_sec = epoch_sec
        self.samples_per_epoch = int(self.fs * self.epoch_sec)
        self.total_epochs = len(self.df) // self.samples_per_epoch
        self.current_epoch = 0
        
        # 获取通道 (默认只勾选前两个防卡顿)
        self.channels = [col for col in self.df.columns if 'ch' in col.lower()]
        self.ch_status = {ch: (True if i < 2 else False) for i, ch in enumerate(self.channels)}
        
        # 核心改动：不再进行任何滤波，直接使用输入数据！
        self.plot_data = {}
        for ch in self.channels:
            self.plot_data[ch] = self.df[ch].values
                
        self.time_array = self.df['time_s'].values
        
        self.setup_gui()
        self.update_plot()

    def setup_gui(self):
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title('已预处理数据浏览器 (无二次滤波)')
        
        self.ax_plot_area = self.fig.add_axes([0.2, 0.05, 0.75, 0.85])
        self.ax_plot_area.axis('off') 
        
        # 控件区
        ax_check = plt.axes([0.02, 0.4, 0.12, 0.4])
        init_states = [self.ch_status[ch] for ch in self.channels]
        self.check_btn = CheckButtons(ax_check, self.channels, init_states)
        self.check_btn.on_clicked(self.toggle_channel)
        
        ax_prev = plt.axes([0.02, 0.2, 0.12, 0.05])
        ax_next = plt.axes([0.02, 0.1, 0.12, 0.05])
        self.btn_prev = Button(ax_prev, '<< Prev Epoch')
        self.btn_next = Button(ax_next, 'Next Epoch >>')
        self.btn_prev.on_clicked(self.prev_epoch)
        self.btn_next.on_clicked(self.next_epoch)
        
        self.time_axes = []
        self.spec_axes = []

    def toggle_channel(self, label):
        self.ch_status[label] = not self.ch_status[label]
        self.update_plot()

    def prev_epoch(self, event):
        if self.current_epoch > 0:
            self.current_epoch -= 1
            self.update_plot()

    def next_epoch(self, event):
        if self.current_epoch < self.total_epochs - 1:
            self.current_epoch += 1
            self.update_plot()

    def update_plot(self):
        for ax in self.time_axes + self.spec_axes:
            ax.remove()
        self.time_axes.clear()
        self.spec_axes.clear()
        
        active_channels = [ch for ch, is_active in self.ch_status.items() if is_active]
        num_active = len(active_channels)
        
        if num_active == 0:
            self.fig.suptitle("请勾选通道", fontsize=16)
            plt.draw()
            return
            
        self.fig.suptitle(f'Epoch: {self.current_epoch + 1} / {self.total_epochs} (Length: {self.epoch_sec}s)', fontsize=16, weight='bold')
        
        start_idx = self.current_epoch * self.samples_per_epoch
        end_idx = start_idx + self.samples_per_epoch
        epoch_time = self.time_array[start_idx:end_idx]
        
        row_height = 0.8 / num_active
        
        for i, ch in enumerate(active_channels):
            signal = self.plot_data[ch][start_idx:end_idx]
            is_dead = np.allclose(signal, signal[0], atol=1e-5) # 检查是否为死通道
            
            bottom_pos = 0.9 - (i + 1) * row_height
            
            # --- 时域图 ---
            ax_time = self.fig.add_axes([0.2, bottom_pos + 0.02, 0.35, row_height - 0.04])
            ax_time.plot(epoch_time, signal, color='black', linewidth=0.8)
            ax_time.set_ylabel(ch, weight='bold', fontsize=12, labelpad=10)
            
            if is_dead:
                ax_time.text(0.5, 0.5, "NO DYNAMIC SIGNAL", transform=ax_time.transAxes, ha='center', color='red', weight='bold')
            
            if i < num_active - 1:
                ax_time.set_xticks([]) 
            else:
                ax_time.set_xlabel("Time (s)")
            self.time_axes.append(ax_time)
            
            # --- 频域图 (时频分析) ---
            ax_spec = self.fig.add_axes([0.6, bottom_pos + 0.02, 0.35, row_height - 0.04])
            if not is_dead:
                nperseg = self.fs * 1 
                noverlap = int(nperseg * 0.9)
                f, t, Sxx = spectrogram(signal, fs=self.fs, window='hann', nperseg=nperseg, noverlap=noverlap)
                
                # 范围扩大到 60Hz，为了让你检查 50Hz 陷波器的效果
                freq_mask = f <= 60
                Sxx_log = 10 * np.log10(Sxx[freq_mask, :] + 1e-10) 
                
                ax_spec.pcolormesh(epoch_time[0] + t, f[freq_mask], Sxx_log, shading='gouraud', cmap='jet')
                
                # 画一条 50Hz 的辅助线，看能量是否被掏空
                ax_spec.axhline(y=50, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
            
            if i < num_active - 1:
                ax_spec.set_xticks([])
            else:
                ax_spec.set_xlabel("Time (s)")
            ax_spec.set_ylabel("Freq (Hz)")
            self.spec_axes.append(ax_spec)
            
        plt.draw()

if __name__ == '__main__':
    # 替换为你刚经过 GUI 处理的数据
    viewer = ProcessedEEGBrowser(data_file=r"Z:\zrk\EEG\data\20260410_134209\eeg_filtered.csv", fs=250, epoch_sec=4)
    plt.show()
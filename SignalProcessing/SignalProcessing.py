import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, fft

if not os.path.exists('./figures'):
    os.makedirs('./figures')

n = 500  # Довжина сигналу у відліках
Fs = 1000  # Частота дискретизації, (Гц)
F_max = 3  # Максимальна частота сигналу, F_max, (Гц). Варіант 1

random_sequence = np.random.normal(0, 10, n)

t = np.arange(n) / Fs

w = F_max / (Fs / 2)

parameters_filter = signal.butter(3, w, 'low', output='sos')

filtered_signal = signal.sosfiltfilt(parameters_filter, random_sequence)

def plot_and_save(x, y, title, xlabel, ylabel, filename):
    # Розміри: ширина 21 см, висота 14 см
    fig, ax = plt.subplots(figsize=(21 / 2.54, 14 / 2.54))

    # Побудова графіка з товщиною лінії 1 px
    ax.plot(x, y, linewidth=1)

    # Підписи осей та заголовок (розмір шрифту 14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=14)

    plt.grid(True)

    fig.savefig('./figures/' + filename + '.png', dpi=600)
    plt.close(fig)

plot_and_save(
    x=t,
    y=filtered_signal,
    title=f'Сигнал з максимальною частотою F_max = {F_max} Гц',
    xlabel='Час (секунди)',
    ylabel='Амплітуда сигналу',
    filename='Signal'
)

spectrum = fft.fft(filtered_signal)

centered_spectrum = np.abs(fft.fftshift(spectrum))

freqs = fft.fftfreq(n, 1 / n)

centered_freqs = fft.fftshift(freqs)

plot_and_save(
    x=centered_freqs,
    y=centered_spectrum,
    title=f'Спектр сигналу з максимальною частотою F_max = {F_max} Гц',
    xlabel='Частота (Гц)',
    ylabel='Амплітуда спектру',
    filename='Spectrum'
)
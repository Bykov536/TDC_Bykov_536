import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, fft

if not os.path.exists('./figures'):
    os.makedirs('./figures')

n = 500  # Довжина сигналу у відліках
Fs = 1000  # Частота дискретизації, (Гц)
F_max = 3  # Максимальна частота сигналу, (Гц) — Варіант 1
F_filter = 10  # Полоса пропуску фільтру відновлення, (Гц) — Варіант 1

random_sequence = np.random.normal(0, 10, n)

t = np.arange(n) / Fs

w = F_max / (Fs / 2)
parameters_filter = signal.butter(3, w, 'low', output='sos')

filtered_signal = signal.sosfiltfilt(parameters_filter, random_sequence)

def plot_and_save(x, y, title, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(21 / 2.54, 14 / 2.54))  # Розміри 21х14 см
    ax.plot(x, y, linewidth=1)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=14)
    plt.grid(True)
    fig.savefig('./figures/' + filename + '.png', dpi=600)
    plt.close(fig)

plot_and_save(t, filtered_signal, f'Сигнал з максимальною частотою F_max = {F_max} Гц', 'Час (секунди)',
              'Амплітуда сигналу', 'Signal')

spectrum = fft.fft(filtered_signal)
centered_spectrum = np.abs(fft.fftshift(spectrum))
freqs = fft.fftfreq(n, 1 / n)
centered_freqs = fft.fftshift(freqs)

plot_and_save(centered_freqs, centered_spectrum, f'Спектр сигналу з максимальною частотою F_max = {F_max} Гц',
              'Частота (Гц)', 'Амплітуда спектру', 'Spectrum')

discrete_signals = []
discrete_spectrums = []
recovered_signals = []
variance_errors = []
snr_values = []

for Dt in [2, 4, 8, 16]:

    discrete_signal = np.zeros(n)
    for i in range(0, int(n / Dt)):
        discrete_signal[i * Dt] = filtered_signal[i * Dt]
    discrete_signals += [list(discrete_signal)]

    spec_discrete = fft.fft(discrete_signal)
    centered_spec_discrete = np.abs(fft.fftshift(spec_discrete))
    discrete_spectrums += [list(centered_spec_discrete)]

    w_rec = F_filter / (Fs / 2)
    parameters_filter_rec = signal.butter(3, w_rec, 'low', output='sos')
    recovered_signal = signal.sosfiltfilt(parameters_filter_rec, discrete_signal)
    recovered_signals += [list(recovered_signal)]

    E1 = recovered_signal - filtered_signal  # Різниця між відновленим та початковим
    var_initial = np.var(filtered_signal)  # Дисперсія початкового сигналу
    var_error = np.var(E1)  # Дисперсія різниці (похибки)
    snr = var_initial / var_error  # Співвідношення сигнал-шум

    variance_errors.append(var_error)  # Збереження дисперсії
    snr_values.append(snr)  # Збереження ССШ

def plot_2x2_and_save(x, y_data, title, xlabel, ylabel, filename):
    fig, ax = plt.subplots(2, 2, figsize=(21 / 2.54, 14 / 2.54))  # 21х14 см
    s = 0
    for i in range(2):
        for j in range(2):
            ax[i, j].plot(x, y_data[s], linewidth=1)  # Товщина лінії 1 px
            ax[i, j].grid(True)  # Сітка для наочності
            s += 1

    fig.text(0.5, 0.04, xlabel, ha='center', fontsize=14)
    fig.text(0.04, 0.5, ylabel, va='center', rotation='vertical', fontsize=14)
    plt.suptitle(title, fontsize=14)

    fig.savefig('./figures/' + filename + '.png', dpi=600)
    plt.close(fig)

plot_2x2_and_save(t, discrete_signals, 'Сигнал з кроком дискретизації Dt = (2, 4, 8, 16)', 'Час (секунди)',
                  'Амплітуда сигналу', 'Discrete_Signals')
plot_2x2_and_save(centered_freqs, discrete_spectrums, 'Спектри сигналів з кроком дискретизації Dt = (2, 4, 8, 16)',
                  'Частота (Гц)', 'Амплітуда спектру', 'Discrete_Spectrums')
plot_2x2_and_save(t, recovered_signals, 'Відновлені аналогові сигнали з кроком дискретизації Dt = (2, 4, 8, 16)',
                  'Час (секунди)', 'Амплітуда сигналу', 'Recovered_Signals')

plot_and_save([2, 4, 8, 16], variance_errors, 'Залежність дисперсії від кроку дискретизації', 'Крок дискретизації',
              'Дисперсія', 'Variance_Dependency')
plot_and_save([2, 4, 8, 16], snr_values, 'Залежність співвідношення сигнал-шум від кроку дискретизації',
              'Крок дискретизації', 'ССШ', 'SNR_Dependency')

print("Усі 7 графіків успішно згенеровані та збережені у папку './figures/'!")
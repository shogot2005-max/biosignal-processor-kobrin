"""Воспроизводимый синтетический сигнал: 12 сокращений, fs=250 Гц."""
from pathlib import Path
import numpy as np


def generate():
    fs = 250
    t = np.arange(3000)/fs
    x = 0.1 + 0.025*t + 0.002*t*t + 0.025*np.sin(2*np.pi*50*t)
    for r in np.arange(0.6, 12, 1.0):
        for offset, amplitude, width in [(-0.18, 0.12, 0.035), (-0.044, -0.22, 0.010),
                                          (0, 1, 0.012), (0.052, -0.30, 0.012), (0.28, 0.22, 0.06)]:
            x += amplitude*np.exp(-0.5*((t-r-offset)/width)**2)
    x += np.random.default_rng(8).normal(0, 0.004, t.size)
    return x

if __name__ == '__main__':
    np.savetxt(Path(__file__).with_name('raw_signal.txt'), generate(), fmt='%.10f')

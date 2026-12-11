"""Запуск: python test_data/test_client.py [--url http://127.0.0.1:8000]."""
import argparse
import json
from pathlib import Path
import requests
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--fs', type=float, default=250)
    parser.add_argument('--file', type=Path, default=Path(__file__).with_name('raw_signal.txt'))
    parser.add_argument('--column', type=int, default=0)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    with args.file.open('rb') as stream:
        response = requests.post(args.url.rstrip('/')+'/analyze',
                                 params={'fs': args.fs, 'column': args.column},
                                 files={'file': (args.file.name, stream)}, timeout=60)
    response.raise_for_status()
    result = response.json()
    assert result['status'] == 'success'
    assert len(result['raw_signal']) == len(result['filtered_signal'])
    out = Path(__file__).parent
    (out/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    t = [i/args.fs for i in range(len(result['raw_signal']))]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, result['raw_signal'], linewidth=0.8)
    axes[0].set_title('Исходная ЭКГ')
    axes[1].plot(t, result['filtered_signal'], linewidth=0.8)
    for key, color in [('q_index', 'green'), ('r_index', 'red'), ('s_index', 'purple')]:
        ids = [c[key] for c in result['qrs_complexes']]
        axes[1].scatter([t[i] for i in ids], [result['filtered_signal'][i] for i in ids],
                        s=20, color=color, label=key[0].upper())
    axes[1].set_title('Обработанная ЭКГ и точки Q R S')
    axes[1].set_xlabel('Время, с')
    for ax in axes:
        ax.set_ylabel('Амплитуда, единицы исходного сигнала')
        ax.grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out/'result.png', dpi=160)
    print(json.dumps(result['calculated_features'], ensure_ascii=False, indent=2))
    if args.show:
        plt.show()

if __name__ == '__main__':
    main()

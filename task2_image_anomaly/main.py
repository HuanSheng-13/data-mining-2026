"""任务二：冻结 ResNet-18 的局部正常特征记忆库。"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/image_anomaly')
    parser.add_argument('--output-dir', default='results/task2/reproduced')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--calibration-fraction', type=float, default=0.1)
    parser.add_argument('--threshold-quantile', type=float, default=0.99)
    parser.add_argument('--weights-path')
    parser.add_argument('--save-heatmaps', action='store_true')
    args = parser.parse_args()
    out = Path(args.output_dir)
    command = [sys.executable, '-X', 'utf8', str(ROOT / 'scripts/run_patchcore.py'),
               '--data_root', args.data_dir, '--all', '--out_dir', str(out / 'patchcore'),
               '--batch_size', str(args.batch_size), '--seed', str(args.seed),
               '--calibration_fraction', str(args.calibration_fraction),
               '--threshold_quantile', str(args.threshold_quantile)]
    if args.device != 'auto':
        command += ['--device', args.device]
    if args.weights_path:
        command += ['--weights_path', args.weights_path]
    if args.save_heatmaps:
        command += ['--save_heatmaps']
    subprocess.run(command, check=True)
    (out / 'run.json').write_text(json.dumps(
        {'arguments': vars(args), 'python': platform.python_version(),
         'platform': platform.platform()}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
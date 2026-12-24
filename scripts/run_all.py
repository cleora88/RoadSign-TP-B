"""Reproducible, finite workflow. Completed experiments and test results are reused."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from roadsign.common import load


def run(*args):
    print('RUN:', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives', type=Path)
    args = parser.parse_args()
    if not (ROOT/'data/manifests/audit.json').exists() or not (ROOT/'data/raw/FullIJCNN2013/00000.ppm').exists():
        if not args.archives:
            parser.error('--archives is required to prepare the original dataset ZIPs')
        preparation = ['scripts/prepare_data.py', '--archives', args.archives]
        if (ROOT/'results/evaluation/frozen.json').exists():
            preparation.append('--extract-only')
        run(*preparation)
        run('scripts/summarize_data.py')
    run('-m', 'unittest', 'discover', '-s', 'tests', '-v')
    if not (ROOT/'results/evaluation/frozen.json').exists():
        run('scripts/train_classifiers.py', '--epochs', 30)
        run('scripts/train_detectors.py', '--family', 'yolo', '--epochs', 40)
        run('scripts/train_detectors.py', '--family', 'faster', '--epochs', 40)
        run('scripts/evaluate.py', 'tune')
    if not (ROOT/'results/evaluation/benchmark.json').exists():
        run('scripts/evaluate.py', 'benchmark')
    run('scripts/evaluate.py', 'final')
    validation = [r for r in load(ROOT/'data/manifests/gtsdb.json') if r['split'] == 'validation']
    run('scripts/demo.py', '--image', ROOT/validation[0]['path'])
    run('scripts/build_evidence.py')
    run('scripts/build_reports.py')
    run('scripts/package_project.py')
    print('Workflow complete. No server was started. See deliverables/.', flush=True)

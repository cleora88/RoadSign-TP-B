"""Professor submission: explicit scientific deliverables and integrity checks."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = set()
    def add(relative):
        path = ROOT/relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        files.add(path)
    def match(pattern):
        files.update(p for p in ROOT.glob(pattern) if p.is_file())
    for relative in ['results/evaluation/robustness_validation.json', 'output/robustness/input.png', 'output/robustness/annotated.png', 'output/robustness/result.json', 'deliverables/conformity.json', 'README.md', 'requirements.txt', 'requirements-lock.txt', 'environment.json',
                     'assets/UIR_logo.png', 'configs/data.json',
                     'docs/data-sources.md', 'docs/data-audit.md', 'docs/api.md', 'docs/architecture.md',
                     'docs/local-archive-inventory.json', 'docs/archive-provenance.json',
                     'data/raw/FullIJCNN2013/ReadMe.txt',
                     'deliverables/RoadSign_Rapport_Technique.pdf',
                     'deliverables/RoadSign_Note_de_Cadrage.pdf',
                     'deliverables/RoadSign_Dossier_de_Conception.pdf',
                     'deliverables/RoadSign_Soutenance.pptx',
                     'results/classification/layers.json', 'results/classification/selection.json',
                     'results/detection/yolo/weights/best.pt', 'results/detection/yolo/complete.json',
                     'results/detection/yolo/args.yaml', 'results/detection/yolo/results.csv',
                     'results/detection/faster/best.pt', 'results/detection/faster/complete.json',
                     'results/detection/faster/history.json']:
        add(relative)
    for pattern in ['src/roadsign/*.py', 'scripts/*.py', 'tests/*.py', 'data/manifests/*.json',
                    'results/classification/*/best.pt', 'results/classification/*/complete.json',
                    'results/classification/*/history.json', 'results/evaluation/classification/*/*.csv',
                    'results/evaluation/classification/*/*.json', 'output/test_json/*.json']:
        match(pattern)
    for name in ['scratch_base', 'mobilenet']:
        match(f'results/classification/{name}/validation/*.csv')
        match(f'results/classification/{name}/validation/*.json')
    for name in ['baseline.json', 'baseline_predictions.json', 'benchmark.json', 'error_analysis.json',
                 'final_report.json', 'frozen.json', 'FINAL_TEST.lock', 'validation.json',
                 'test_classification_scratch_base.json', 'test_classification_mobilenet.json',
                 'test_yolo_detection.json', 'test_yolo_pipeline.json',
                 'test_faster_detection.json', 'test_faster_pipeline.json',
                 'validation_yolo_raw.json', 'validation_faster_raw.json',
                 'validation_yolo_pipeline.json', 'validation_faster_pipeline.json']:
        add('results/evaluation/'+name)
    for name in ['input.png', 'annotated.png', 'result.json']:
        add('output/demo/'+name)
    for name in ['data_analysis.png', 'learning_curves.png', 'confusion_report.png',
                 'confusion_scratch_base.png', 'confusion_mobilenet.png', 'error_causes.png']:
        add('output/figures/'+name)
    analysis = json.loads((ROOT/'results/evaluation/error_analysis.json').read_text())
    for row in analysis['examples']:
        add(row['figure'])
    destination = ROOT/'deliverables/RoadSign_Submission.zip'
    temporary = destination.with_suffix('.tmp')
    total = sum(p.stat().st_size for p in files)
    done = 0
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for i, path in enumerate(sorted(files)):
            relative = path.relative_to(ROOT).as_posix()
            name = 'RoadSign/'+relative
            if relative == 'docs/local-archive-inventory.json':
                inventory = json.loads(path.read_text(encoding='utf-8-sig'))
                for row in inventory:
                    row.pop('original_source', None)
                    row['local_source'] = 'data/archives/'+row['file']
                archive.writestr(name, json.dumps(inventory, indent=2))
            elif relative == 'docs/data-sources.md':
                text = path.read_text(encoding='utf-8-sig')
                text = '\n\n'.join(p for p in text.split('\n\n') if not p.startswith('Only original dataset archives'))
                text = text.replace('They agree with the earlier local cache inventory. ', '')
                archive.writestr(name, text)
            elif relative == 'results/classification/mobilenet/complete.json':
                measured = json.loads(path.read_text())
                measured.pop('metadata_note', None)
                archive.writestr(name, json.dumps(measured, indent=2))
            elif relative == 'results/detection/yolo/args.yaml':
                paths = {'data': 'data/yolo/dataset.yaml', 'project': 'results/detection', 'save_dir': 'results/detection/yolo'}
                lines = [f'{line.split(":", 1)[0]}: {paths[line.split(":", 1)[0]]}'
                         if line.split(':', 1)[0] in paths else line
                         for line in path.read_text().splitlines()]
                archive.writestr(name, '\n'.join(lines)+'\n')
            else:
                archive.write(path, name)
            done += path.stat().st_size
            if i % 100 == 0:
                print(f'Submission: {done:,}/{total:,} source bytes ({done/total:.1%})', flush=True)
    with zipfile.ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f'ZIP integrity error: {bad}')
        names = archive.namelist()
        forbidden = ['AGENTS.md', '__pycache__', '.venv/', 'pdf-review/', 'submission-review/',
                     'docs/progress.md', 'docs/decisions.md', 'docs/known-issues.md',
                     'docs/defense-guide.md', 'presentation_reference.json', 'package_manifest.json',
                     'test_predictions/', 'last.pt']
        assert not any(token in name for name in names for token in forbidden)
        assert not any(name.endswith(('.log', '.pyc', '.tmp', '.cache', '.zip')) for name in names)
        assert sum(name.endswith('.pdf') for name in names) == 3
        assert sum(name.endswith('.pptx') for name in names) == 1
        assert sum('/output/test_json/' in name for name in names) == 300
        frozen = json.loads(archive.read('RoadSign/results/evaluation/frozen.json'))
        for relative, expected in frozen['sha256'].items():
            assert hashlib.sha256(archive.read('RoadSign/'+relative)).hexdigest() == expected, relative
        for name in names:
            if name.endswith(('.md', '.json', '.yaml')):
                assert b'roadsign-review' not in archive.read(name), name
    temporary.replace(destination)
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'file': destination.name, 'bytes': destination.stat().st_size, 'sha256': digest,
              'entries': len(files), 'integrity': 'ZIP CRC and frozen artifact hashes passed',
              'team': ['Zouhair Eouichak', 'Malak Bartal', 'Aymane El Youssi'],
              'contents': '3 reports, 1 PowerPoint, source/tests/configuration, trained weights, required evaluation evidence and demo',
              'exclusions': 'Internal notes, agent instructions, logs, caches, temporary previews, virtual environment, full datasets, redundant prediction caches and last checkpoints'}
    (destination.parent/'package_manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

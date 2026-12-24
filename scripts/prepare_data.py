"""Prepare official archives without opening official test labels for analysis."""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT/'configs/data.json').read_text())
sys.path.insert(0, str(ROOT / 'src'))
from roadsign.boxes import to_yolo


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def partition(rows, seed):
    """Assign whole groups, stratifying classification groups by class."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    buckets = defaultdict(list)
    for group, members in groups.items():
        classes = {r.get('class_id', -1) for r in members}
        buckets[tuple(sorted(classes))].append(group)
    validation = set()
    rng = random.Random(seed)
    for key in sorted(buckets):
        candidates = sorted(buckets[key])
        rng.shuffle(candidates)
        count = min(len(candidates)-1, max(1, round(len(candidates)*SETTINGS['validation_group_fraction'])))
        validation.update(candidates[:count])
    for row in rows:
        row['split'] = 'validation' if row['group'] in validation else 'train'
    return rows


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def extract(archives):
    destination = ROOT / 'data/raw'
    destination.mkdir(parents=True, exist_ok=True)
    inventory_path = ROOT/'docs/local-archive-inventory.json'
    records = json.loads(inventory_path.read_text(encoding='utf-8-sig'))
    inventory = {r['file']: r for r in records}
    missing = [name for name in inventory if not (archives/name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing original archives: {missing}')
    for archive in sorted(archives.glob('*.zip')):
        if archive.name not in inventory:
            continue
        with archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != inventory[archive.name]['sha256']:
            raise ValueError(f'Archive checksum mismatch: {archive.name}')
        record = inventory[archive.name]
        record.setdefault('original_source', record['local_source'])
        record['local_source'] = str(archive.resolve())
        print(f'{archive.name}: local inventory SHA-256 confirmed', flush=True)
        with zipfile.ZipFile(archive) as z:
            members = z.infolist()
            total = sum(m.file_size for m in members)
            done = 0
            for i, member in enumerate(members):
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe archive path')
                if not member.is_dir():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists() or target.stat().st_size != member.file_size:
                        target.write_bytes(z.read(member))
                done += member.file_size
                if i % 3000 == 0 or i == len(members)-1:
                    print(f'{archive.name}: {done:,}/{total:,} extracted bytes ({done/total:.1%})', flush=True)
    dump(inventory_path, records)


def image_info(path):
    with Image.open(path) as image:
        image = image.convert('RGB')
        digest = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
        small = np.asarray(image.convert('L').resize((9, 8)), dtype=np.int16)
        dhash = int(''.join('1' if v else '0' for v in (small[:, 1:] > small[:, :-1]).flat), 2)
        return image.size, digest, dhash, float(small.mean())


def prepare(seed):
    raw = ROOT/'data/raw'
    anomalies = []
    detection = []
    g = Groups()
    digests = {}
    signatures = []
    annotations = defaultdict(list)
    # Only official training rows enter annotation audit and experiments.
    for line_no, line in enumerate((raw/'FullIJCNN2013/gt.txt').read_text().splitlines(), 1):
        parts = line.split(';')
        if int(Path(parts[0]).stem) >= 600:
            continue
        name, *values = parts
        x1, y1, x2, y2, label = map(int, values)
        # Adopt an explicit inclusive-to-exclusive endpoint conversion.
        annotations[name].append({'box': [x1, y1, x2+1, y2+1], 'class_id': label, 'line': line_no})
    for i in range(600):
        path = raw/f'FullIJCNN2013/{i:05}.ppm'
        (width, height), digest, dhash, brightness = image_info(path)
        group = f'block-{i//SETTINGS["gtsdb_block_size"]:02}'
        g.find(group)
        if digest in digests:
            g.join(group, digests[digest])
        digests[digest] = group
        # Conservative scene similarity heuristic, not proof of no leakage.
        for old_group, old_hash, old_brightness in signatures:
            if ((dhash ^ old_hash).bit_count() <= SETTINGS['near_duplicate_dhash_max_distance']
                    and abs(brightness-old_brightness) <= SETTINGS['near_duplicate_max_luminance_difference']):
                g.join(group, old_group)
        signatures.append((group, dhash, brightness))
        clean, seen = [], set()
        for a in annotations[path.name]:
            key = (*a['box'], a['class_id'])
            reason = None
            try:
                to_yolo(a['box'], width, height)
            except ValueError:
                reason = 'invalid_box'
            if not 0 <= a['class_id'] < 43:
                reason = 'invalid_class'
            if key in seen:
                reason = 'duplicate_annotation'
            if reason:
                anomalies.append({'dataset': 'gtsdb', 'image': path.name, 'reason': reason, 'annotation': a})
            else:
                clean.append(a)
                seen.add(key)
        detection.append({'path': path.relative_to(ROOT).as_posix(), 'group': group,
                          'width': width, 'height': height, 'sha256_pixels': digest,
                          'annotations': clean})
    for row in detection:
        row['group'] = g.find(row['group'])
    partition(detection, seed)
    print('GTSDB training annotations audited and groups assigned', flush=True)
    classification = []
    cg = Groups()
    digests = {}
    for csv_path in sorted((raw/'GTSRB/Final_Training/Images').glob('*/*.csv')):
        for r in csv.DictReader(io.StringIO(csv_path.read_text()), delimiter=';'):
            path = csv_path.parent/r['Filename']
            (w, h), digest, _, _ = image_info(path)
            label = int(r['ClassId'])
            track = f'{label:02}-{Path(r["Filename"]).stem.split("_")[0]}'
            cg.find(track)
            if digest in digests:
                cg.join(track, digests[digest])
            digests[digest] = track
            if (w, h) != (int(r['Width']), int(r['Height'])):
                anomalies.append({'dataset': 'gtsrb', 'image': str(path), 'reason': 'dimension_mismatch'})
            box = [int(r['Roi.X1']), int(r['Roi.Y1']), int(r['Roi.X2'])+1, int(r['Roi.Y2'])+1]
            try:
                to_yolo(box, w, h)
                if not 0 <= label < 43:
                    raise ValueError('Invalid class')
            except ValueError:
                anomalies.append({'dataset': 'gtsrb', 'image': str(path), 'reason': 'invalid_roi_or_class'})
                continue
            classification.append({'path': path.relative_to(ROOT).as_posix(), 'class_id': label,
                                   'group': track, 'width': w, 'height': h,
                                   'roi': box, 'sha256_pixels': digest})
        print(f'GTSRB class {csv_path.parent.name}: {len(classification):,} images checked', flush=True)
    for row in classification:
        row['group'] = cg.find(row['group'])
    partition(classification, seed)
    report = {'seed': seed, 'anomalies': anomalies, 'datasets': {}}
    for name, rows in [('gtsdb', detection), ('gtsrb', classification)]:
        sets = {s: [r for r in rows if r['split'] == s] for s in ['train', 'validation']}
        assert not ({r['group'] for r in sets['train']} & {r['group'] for r in sets['validation']})
        assert not ({r['sha256_pixels'] for r in sets['train']} & {r['sha256_pixels'] for r in sets['validation']})
        dump(ROOT/f'data/manifests/{name}.json', rows)
        report['datasets'][name] = {s: {'images': len(items), 'groups': len({r['group'] for r in items}),
                                      'classes': dict(sorted(Counter(r['class_id'] for r in items).items())) if name == 'gtsrb' else dict(sorted(Counter(a['class_id'] for r in items for a in r['annotations']).items())),
                                      'empty_images': sum(not r.get('annotations', [1]) for r in items)}
                                    for s, items in sets.items()}
    report['test_policy'] = 'Official test files extracted but test labels not audited or evaluated. No test metrics computed.'
    dump(ROOT/'data/manifests/audit.json', report)
    dump(ROOT/'data/manifests/official_test_inventory.json', {
        'gtsdb': [f'data/raw/FullIJCNN2013/{i:05}.ppm' for i in range(600, 900)],
        'gtsrb': sorted(p.relative_to(ROOT).as_posix() for p in (raw/'GTSRB/Final_Test/Images').glob('*.ppm'))})
    print(json.dumps(report['datasets'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'])
    parser.add_argument('--skip-extract', action='store_true', help='Reuse already extracted raw files')
    parser.add_argument('--extract-only', action='store_true', help='Restore raw files without replacing frozen split manifests')
    args = parser.parse_args()
    if not args.skip_extract:
        extract(args.archives)
    if not args.extract_only:
        prepare(args.seed)

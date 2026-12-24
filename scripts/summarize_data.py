"""Validate saved training manifests and write concise measured EDA."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from prepare_data import partition

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT/'data/manifests'
    audit = json.loads((base/'audit.json').read_text())
    inventory = json.loads((base/'official_test_inventory.json').read_text())
    assert len(inventory['gtsdb']) == 300
    assert len(inventory['gtsrb']) == 12630
    text = ['# Training data audit and split summary', '',
            'Official test labels were not analyzed. All figures below concern official training data.', '',
            '| Dataset | Train images | Validation images | Train groups | Validation groups |',
            '|---|---:|---:|---:|---:|']
    manifest_hashes = {}
    for name in ['gtsdb', 'gtsrb']:
        path = base/f'{name}.json'
        rows = json.loads(path.read_text())
        replay = partition([dict(r) for r in rows], audit['seed'])
        assert [r['split'] for r in replay] == [r['split'] for r in rows], 'Split replay differs'
        if name == 'gtsrb':
            assert all(int(Path(r['path']).parent.name) == r['class_id'] for r in rows), 'Folder/class mismatch'
        sets = {s: [r for r in rows if r['split'] == s] for s in ['train', 'validation']}
        assert all(sets.values()), f'{name} has an empty split'
        assert not ({r['group'] for r in sets['train']} & {r['group'] for r in sets['validation']})
        assert not ({r['sha256_pixels'] for r in sets['train']} & {r['sha256_pixels'] for r in sets['validation']})
        assert all((ROOT/r['path']).is_file() for r in rows)
        stats = audit['datasets'][name]
        text.append(f'| {name.upper()} | {len(sets["train"])} | {len(sets["validation"])} | {stats["train"]["groups"]} | {stats["validation"]["groups"]} |')
        manifest_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == 'gtsdb':
            scene_rows = rows
    text += ['', '## Annotation findings', '']
    findings = Counter((a['dataset'], a['reason']) for a in audit['anomalies'])
    text += [f'- {dataset}: {count} {reason}.' for (dataset, reason), count in findings.items()]
    if not findings:
        text += ['- No annotation anomalies detected by the implemented checks.']
    sizes = sorted(min(a['box'][2]-a['box'][0], a['box'][3]-a['box'][1])
                   for row in scene_rows for a in row['annotations'])
    text += ['', f'- GTSDB valid training boxes: {len(sizes)}; shortest side range: {min(sizes)}–{max(sizes)} pixels.',
             f'- GTSDB boxes with shortest side <32 pixels: {sum(s < 32 for s in sizes)}.',
             f'- GTSDB empty scenes preserved: {sum(not r["annotations"] for r in scene_rows)}.',
             '- Group and exact pixel-hash overlap between train and validation: zero for both datasets (asserted).',
             '', '## Limitations', '',
             '- Scene grouping uses an image-similarity heuristic. Visual inspection reduces risk but cannot establish absence of every near duplicate.',
             '- Approximately 20% of groups are held out; image counts need not be exactly 80/20.',
             '- Invalid annotations are excluded with audit entries; raw source annotations are preserved.',
             '- Manifest hashes record the current split; do not tune splits after looking at final-test performance.']
    text += ['', '## Per-class coverage', '']
    for name in ['gtsdb', 'gtsrb']:
        stats = audit['datasets'][name]
        for split in ['train', 'validation']:
            missing = sorted(set(range(43)) - {int(k) for k in stats[split]['classes']})
            text.append(f'- {name.upper()} {split}: {len(stats[split]["classes"])} classes; absent class IDs: {missing}.')
    text += ['', '## Class counts', '', '| Dataset | Class | Train | Validation |', '|---|---:|---:|---:|']
    for name in ['gtsdb', 'gtsrb']:
        stats = audit['datasets'][name]
        for label in range(43):
            text.append(f'| {name.upper()} | {label} | {stats["train"]["classes"].get(str(label), 0)} | {stats["validation"]["classes"].get(str(label), 0)} |')
    (ROOT/'docs/data-audit.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    (base/'manifest_hashes.json').write_text(json.dumps(manifest_hashes, indent=2))
    # Every original consecutive block is represented in a training-only review sheet.
    sheet = Image.new('RGB', (1000, 6*145), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(scene_rows[::20]):
        x, y = (index % 5)*200, (index//5)*145
        with Image.open(ROOT/row['path']) as im:
            thumb = ImageOps.contain(im.convert('RGB'), (196, 112))
            sheet.paste(thumb, (x, y))
        draw.text((x+2, y+114), f'{Path(row["path"]).stem} {row["split"]}', fill='black')
        draw.text((x+2, y+128), row['group'], fill='black')
    out = ROOT/'output'
    out.mkdir(exist_ok=True)
    sheet.save(out/'training-scene-review.png')
    print('\n'.join(text))


if __name__ == '__main__':
    main()

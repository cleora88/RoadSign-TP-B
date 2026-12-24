"""Build plots and error examples from recorded evidence, without test inference."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, load, save
from roadsign.boxes import iou
from roadsign.system import annotate, class_names
from evaluate import official_detection, open_image, targets, business_pipeline

FIG = ROOT/'output/figures'


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    frozen = load(ROOT/'results/evaluation/frozen.json')
    classifier = frozen['recommended_classifier']
    histories = {p.parent.name: load(p) for p in (ROOT/'results/classification').glob('*/history.json')}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for name, history in sorted(histories.items()):
        axes[0].plot([r['epoch'] for r in history], [r['validation_macro_f1'] for r in history], label=name)
    axes[0].set(xlabel='Epoch', ylabel='Validation macro F1', ylim=(0, 1), title='Equal 30-epoch experiments')
    axes[0].legend(fontsize=7)
    history = histories[classifier]
    for key, label in [('train_loss', 'Training'), ('validation_loss', 'Validation')]:
        axes[1].plot([r['epoch'] for r in history], [r[key] for r in history], label=label)
    axes[1].set(xlabel='Epoch', ylabel='Cross-entropy', title=f'Selected classifier: {classifier}')
    axes[1].legend()
    fig.savefig(FIG/'learning_curves.png', dpi=180)
    plt.close(fig)
    report = load(ROOT/'results/evaluation/final_report.json')
    for name in report['classification']:
        cm = np.loadtxt(ROOT/f'results/evaluation/classification/{name}/confusion.csv', delimiter=',')
        normalized = cm/np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        im = ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
        ax.set(xticks=range(43), yticks=range(43), xlabel='Predicted class', ylabel='True class', title=f'Official test confusion matrix: {name}')
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, label='Fraction of true class')
        fig.savefig(FIG/f'confusion_{name}.png', dpi=180)
        plt.close(fig)
        if name == classifier:
            fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
            im = ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
            ax.set(xticks=[0, 10, 20, 30, 40], yticks=[0, 10, 20, 30, 40])
            ax.set_xlabel('Prédit', fontsize=20)
            ax.set_ylabel('Réel', fontsize=20)
            ax.tick_params(labelsize=20)
            colorbar = fig.colorbar(im, ax=ax, ticks=[0, .5, 1])
            colorbar.ax.tick_params(labelsize=18)
            fig.savefig(FIG/'confusion_report.png', dpi=180)
            plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for split in ['train', 'validation']:
        data = load(ROOT/'data/manifests/audit.json')['datasets']['gtsrb'][split]['classes']
        axes[0].plot(range(43), [data.get(str(i), 0) for i in range(43)], label=split)
    axes[0].set(xlabel='Class ID', ylabel='Crops', title='GTSRB class imbalance')
    axes[0].legend()
    data = load(ROOT/'data/manifests/gtsdb.json')
    sides = [min(a['box'][2]-a['box'][0], a['box'][3]-a['box'][1]) for r in data for a in r['annotations']]
    axes[1].hist(sides, bins=[0, 16, 32, 48, 64, 96, 128], color='#247A91')
    axes[1].set(xlabel='Shortest box side (pixels)', ylabel='Annotations', title='GTSDB training object sizes')
    fig.savefig(FIG/'data_analysis.png', dpi=180)
    plt.close(fig)
    data = official_detection()
    family = frozen['recommended_detector']
    config = frozen['detectors'][family]
    raw = load(ROOT/f'results/evaluation/test_{family}_pipeline.json')
    prediction = [business_pipeline(p, config['confidence']) for p in raw]
    truth = targets(data, True)
    causes = Counter()
    examples = []
    for index, (p, t) in enumerate(zip(prediction, truth)):
        active = [i for i, score in enumerate(p['scores']) if score >= config['pipeline_confidence']]
        matched = set()
        image_causes = []
        for j, box in enumerate(t['boxes']):
            matching = [(iou(box, p['boxes'][k]), k) for k in active if k not in matched and p['labels'][k] == t['labels'][j]]
            overlap, best = max(matching, default=(0, -1))
            if overlap >= .5:
                matched.add(best)
                continue
            same_location = [k for k in active if iou(box, p['boxes'][k]) >= .5]
            low_conf = [k for k, b in enumerate(raw[index]['boxes']) if iou(box, b) >= .5 and raw[index]['labels'][k] == t['labels'][j]]
            max_overlap = max((iou(box, b) for b in p['boxes']), default=0)
            reason = ('wrong_type' if same_location else 'below_threshold' if low_conf else
                      'inaccurate_localization' if max_overlap >= .1 else 'missed_sign')
            causes['FN_'+reason] += 1
            image_causes.append(reason)
        for k in active:
            if k in matched:
                continue
            max_overlap = max((iou(p['boxes'][k], b) for b in t['boxes']), default=0)
            reason = 'wrong_type_or_duplicate' if max_overlap >= .5 else 'inaccurate_localization' if max_overlap >= .1 else 'background'
            causes['FP_'+reason] += 1
            image_causes.append(reason)
        if image_causes:
            examples.append({'index': index, 'image': Path(data[index]['path']).name,
                             'causes': sorted(set(image_causes)), 'errors': len(image_causes)})
    examples.sort(key=lambda r: (-r['errors'], r['index']))
    chosen = []
    represented = set()
    for row in examples:
        if len(chosen) < 2 or set(row['causes']) - represented:
            chosen.append(row)
            represented.update(row['causes'])
        if len(chosen) >= 6:
            break
    names = class_names()
    for row in chosen:
        i = row['index']
        signs = [{'box_xyxy': pbox, 'class_id': label, 'class_name': names.get(label, str(label)), 'score': score}
                 for pbox, label, score in zip(prediction[i]['boxes'], prediction[i]['labels'], prediction[i]['scores'])
                 if score >= config['pipeline_confidence']]
        image = annotate(open_image(data[i]), {'signs': signs})
        draw = ImageDraw.Draw(image)
        for box, label in zip(truth[i]['boxes'], truth[i]['labels']):
            draw.rectangle(box, outline='cyan', width=2)
            draw.text((box[0], box[3]+2), f'GT {label}', fill='cyan', stroke_width=1, stroke_fill='black')
        path = FIG/f'error_{Path(row["image"]).stem}.png'
        image.save(path)
        row['figure'] = path.relative_to(ROOT).as_posix()
    save(ROOT/'results/evaluation/error_analysis.json', {'causes': dict(causes), 'examples': chosen,
                                                        'method': 'Post-evaluation descriptive taxonomy at frozen business thresholds; cyan=ground truth, green=prediction. No model changes.'})
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    names, values = list(causes), list(causes.values())
    ax.barh(names, values, color='#247A91')
    ax.set(xlabel='Events (FN and FP counted separately)', title='Error taxonomy on the reserved test')
    fig.savefig(FIG/'error_causes.png', dpi=180)
    plt.close(fig)
    print('Evidence figures and error taxonomy generated from saved predictions.')


if __name__ == '__main__':
    main()

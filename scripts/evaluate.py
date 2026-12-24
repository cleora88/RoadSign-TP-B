"""Validation selection, immutable freeze, and resumable single final evaluation."""
import argparse
import csv
import hashlib
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, rows, save, load, seed_all
from roadsign.system import Classifier, Detector, suppress, recognize, class_names, annotate
from roadsign.metrics import coco_metrics, fixed_metrics
from roadsign.baseline import classical_signs
from train_classifiers import class_metrics

OUT = ROOT/'results/evaluation'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def targets(data, typed=False):
    return [{'boxes': [a['box'] for a in r['annotations']],
             'labels': [a['class_id'] if typed else 0 for a in r['annotations']]} for r in data]


def open_image(row):
    with Image.open(ROOT/row['path']) as image:
        return image.convert('RGB')


def business_pipeline(prediction, detector_confidence):
    ids = [i for i, score in enumerate(prediction['detection_scores']) if score >= detector_confidence]
    return {key: [values[i] for i in ids] for key, values in prediction.items()}


def baseline():
    if (OUT/'baseline.json').exists():
        return
    data = rows('gtsdb', 'validation')
    predictions, latency = [], []
    for row in data:
        image = open_image(row)
        started = time.perf_counter()
        predictions.append(classical_signs(image))
        latency.append((time.perf_counter()-started)*1000)
    save(OUT/'baseline_predictions.json', predictions)
    save(OUT/'baseline.json', {'method': 'fixed HSV segmentation + morphology + contour geometry + custom NMS',
                              'split': 'validation', 'learning': False, 'images': len(data),
                              'ap': coco_metrics(predictions, targets(data)),
                              'fixed': fixed_metrics(predictions, targets(data), .25),
                              'mean_cpu_ms': float(np.mean(latency)), 'thresholds_source': 'src/roadsign/baseline.py'})


def tune():
    if (OUT/'frozen.json').exists():
        raise RuntimeError('Models already frozen. Validation retuning is disabled.')
    seed_all()
    baseline()
    chosen = load(ROOT/'results/classification/selection.json')['name']
    classifier = Classifier(chosen)
    data = rows('gtsdb', 'validation')
    truth, typed_truth = targets(data), targets(data, True)
    choices, validation = {}, {}
    for family in ['yolo', 'faster']:
        detector = Detector(family)
        raw = []
        for i, row in enumerate(data):
            raw.append(detector.predict(open_image(row)))
            if i % 25 == 0:
                print(f'Validation predictions {family}: {i}/{len(data)}', flush=True)
        save(OUT/f'validation_{family}_raw.json', raw)
        sweep = []
        for nms_threshold in [.3, .5, .7]:
            predictions = [suppress(p, nms_threshold) for p in raw]
            ap = coco_metrics(predictions, truth)
            for confidence in [.1, .25, .4, .6, .75]:
                sweep.append({'nms': nms_threshold, 'confidence': confidence,
                              **fixed_metrics(predictions, truth, confidence), 'ap50': ap['map_50'], 'map': ap['map']})
        best = max(sweep, key=lambda r: (r['f1'], r['recall'], r['map']))
        localization = [suppress(p, best['nms']) for p in raw]
        pipeline = [recognize(open_image(row), prediction, classifier) for row, prediction in zip(data, localization)]
        business = [business_pipeline(p, best['confidence']) for p in pipeline]
        pipeline_sweep = [fixed_metrics(business, typed_truth, c) for c in [.05, .1, .25, .4, .6]]
        best_pipeline = max(pipeline_sweep, key=lambda r: (r['f1'], r['recall']))
        choices[family] = {'nms': best['nms'], 'confidence': best['confidence'],
                           'pipeline_confidence': best_pipeline['confidence']}
        validation[family] = {'localization_sweep': sweep, 'pipeline_sweep': pipeline_sweep,
                               'selected_localization': best,
                               'pipeline_ap': coco_metrics(pipeline, typed_truth),
                               'pipeline_fixed': best_pipeline}
        save(OUT/f'validation_{family}_pipeline.json', pipeline)
        save(OUT/'validation.json', validation)
        del detector
        torch.cuda.empty_cache()
    recommended = max(validation, key=lambda k: validation[k]['pipeline_ap']['map_50'])
    scratch = sorted((load(p)['best_validation_macro_f1'], p.parent.name)
                     for p in (ROOT/'results/classification').glob('scratch_*/complete.json'))[-1][1]
    files = [ROOT/'data/manifests/gtsdb.json', ROOT/'data/manifests/gtsrb.json',
             ROOT/f'results/classification/{scratch}/best.pt', ROOT/'results/classification/mobilenet/best.pt',
             ROOT/'results/detection/yolo/weights/best.pt', ROOT/'results/detection/faster/best.pt']
    files += list((ROOT/'src/roadsign').glob('*.py')) + [Path(__file__), ROOT/'configs/data.json', ROOT/'requirements-lock.txt']
    if chosen not in [scratch, 'mobilenet']:
        raise RuntimeError('Unexpected classifier selection')
    frozen = {'recommended_classifier': chosen, 'recommended_detector': recommended, 'scratch_comparison': scratch,
              'detectors': choices, 'seed': 2026, 'classifier_size': 64, 'detector_max_side': 640,
              'selection': 'Classifier: maximum validation macro F1; detector: maximum validation 43-class pipeline AP50. Thresholds: validation F1.',
              'targets': {'classification_macro_f1': .90, 'localization_ap50': .80, 'localization_recall': .80,
                          'pipeline_latency_ms': 50, 'combined_weights_mb': 50},
              'sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in files}}
    save(OUT/'frozen.json', frozen)
    print('FROZEN:', recommended, chosen, choices, flush=True)


def benchmark():
    seed_all()
    frozen = load(OUT/'frozen.json')
    data = rows('gtsdb', 'validation')
    images = [open_image(row) for row in data]
    classifier = Classifier(frozen['recommended_classifier'])
    measured = {}
    for family in ['yolo', 'faster']:
        detector = Detector(family)
        config = frozen['detectors'][family]
        for image in images[:10]:
            recognize(image, suppress(detector.predict(image), config['nms']), classifier)
        det_times, pipeline_times = [], []
        for image in images:
            torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = suppress(detector.predict(image), config['nms'], config['confidence'])
            torch.cuda.synchronize()
            middle = time.perf_counter()
            recognize(image, prediction, classifier)
            torch.cuda.synchronize()
            end = time.perf_counter()
            det_times.append((middle-start)*1000)
            pipeline_times.append((end-start)*1000)
        measured[family] = {'detector_mean_ms': float(np.mean(det_times)),
                            'pipeline_mean_ms': float(np.mean(pipeline_times)),
                            'pipeline_p95_ms': float(np.percentile(pipeline_times, 95)),
                            'pipeline_fps': float(1000/np.mean(pipeline_times)), 'images': len(images)}
        del detector
        torch.cuda.empty_cache()
    save(OUT/'benchmark.json', {'results': measured, 'hardware': load(ROOT/'environment.json'),
                               'protocol': '10 warmup images, then all 100 validation scenes, batch 1, CUDA synchronization. Excludes disk IO/model loading; includes CPU resize, device transfer, inference, custom NMS and crop classification. FP32 detectors; classifier AMP FP16.'})


def official_detection():
    annotations = {}
    for line in (ROOT/'data/raw/FullIJCNN2013/gt.txt').read_text().splitlines():
        name, *rest = line.split(';')
        if int(Path(name).stem) < 600:
            continue
        x1, y1, x2, y2, label = map(int, rest)
        annotations.setdefault(name, []).append({'box': [x1, y1, x2+1, y2+1], 'class_id': label})
    return [{'path': f'data/raw/FullIJCNN2013/{i:05}.ppm', 'annotations': annotations.get(f'{i:05}.ppm', [])} for i in range(600, 900)]


def robust_metrics(predictions, truth, images, confidence):
    subsets = {
        'small_object_scenes': [i for i, t in enumerate(truth) if t['boxes'] and min(min(b[2]-b[0], b[3]-b[1]) for b in t['boxes']) < 32],
        'larger_object_scenes': [i for i, t in enumerate(truth) if t['boxes'] and min(min(b[2]-b[0], b[3]-b[1]) for b in t['boxes']) >= 32],
        'empty_scenes': [i for i, t in enumerate(truth) if not t['boxes']],
        'dark_scenes': [i for i, image in enumerate(images) if np.asarray(image).mean() < 75],
        'other_lighting': [i for i, image in enumerate(images) if np.asarray(image).mean() >= 75],
    }
    output = {}
    for name, ids in subsets.items():
        if ids:
            p, t = [predictions[i] for i in ids], [truth[i] for i in ids]
            output[name] = {'images': len(ids), 'targets': sum(len(v['boxes']) for v in t),
                            'fixed': fixed_metrics(p, t, confidence)}
    return output


def final():
    frozen = load(OUT/'frozen.json')
    for relative, expected in frozen['sha256'].items():
        if sha(ROOT/relative) != expected:
            raise RuntimeError(f'Frozen artifact changed: {relative}')
    if (OUT/'final_report.json').exists():
        print('Final evaluation already recorded. Reusing the saved report; no new test inference.')
        return
    # Validate model loading before committing to the final evaluation.
    for family in ['yolo', 'faster']:
        model = Detector(family)
        del model
    torch.cuda.empty_cache()
    lock = OUT/'FINAL_TEST.lock'
    if not lock.exists():
        with lock.open('x') as stream:
            stream.write(sha(OUT/'frozen.json'))
    elif lock.read_text() != sha(OUT/'frozen.json'):
        raise RuntimeError('Final evaluation lock belongs to another frozen configuration')
    seed_all()
    report = {'frozen_sha256': sha(OUT/'frozen.json'), 'classification': {}, 'detection': {}, 'pipeline': {},
              'policy': 'One final run after validation freeze. Per-image predictions cached for recovery; never retune from these results.'}
    classifier_names = [frozen['scratch_comparison'], 'mobilenet']
    gt = list(csv.DictReader(io.StringIO((ROOT/'data/raw/GT-final_test.csv').read_text()), delimiter=';'))
    inventory = load(ROOT/'docs/local-archive-inventory.json')
    archive = next(r['local_source'] for r in inventory if r['file'] == 'GTSRB_Final_Test_Images.zip')
    for name in classifier_names:
        prediction_path = OUT/f'test_classification_{name}.json'
        if not prediction_path.exists():
            classifier = Classifier(name)
            prediction, probabilities = [], []
            with zipfile.ZipFile(archive) as z:
                for offset in range(0, len(gt), 256):
                    images = [Image.open(io.BytesIO(z.read('GTSRB/Final_Test/Images/'+r['Filename']))).convert('RGB') for r in gt[offset:offset+256]]
                    label, probability = classifier.predict(images)
                    prediction.extend(label)
                    probabilities.extend(probability)
            save(prediction_path, {'truth': [int(r['ClassId']) for r in gt], 'predictions': prediction, 'probabilities': probabilities})
            del classifier
        recorded = load(prediction_path)
        metrics = class_metrics(recorded['truth'], recorded['predictions'], OUT/'classification'/name)
        report['classification'][name] = {'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro avg']['f1-score'],
                                          'weighted_f1': metrics['weighted avg']['f1-score']}
        print('Final classifier:', name, report['classification'][name], flush=True)
    classifier = Classifier(frozen['recommended_classifier'])
    data = official_detection()
    images = [open_image(r) for r in data]
    truth, typed_truth = targets(data), targets(data, True)
    for family in ['yolo', 'faster']:
        detector = Detector(family)
        config = frozen['detectors'][family]
        detections, pipelines, errors = [], [], []
        for i, (row, image) in enumerate(zip(data, images)):
            cache = OUT/'test_predictions'/family/(Path(row['path']).stem+'.json')
            if cache.exists():
                recorded = load(cache)
            else:
                localization = suppress(detector.predict(image), config['nms'])
                pipeline = recognize(image, localization, classifier)
                recorded = {'detection': localization, 'pipeline': pipeline}
                save(cache, recorded)
            detections.append(recorded['detection'])
            pipelines.append(recorded['pipeline'])
            business = business_pipeline(recorded['pipeline'], config['confidence'])
            fixed = fixed_metrics([business], [typed_truth[i]], config['pipeline_confidence'])
            errors.append({'image': Path(row['path']).name, **fixed,
                           'causes': [k for k, active in [('missed_or_wrong_type', fixed['fn'] > 0), ('false_or_duplicate_or_wrong_type', fixed['fp'] > 0)] if active]})
            if family == frozen['recommended_detector']:
                names = class_names()
                signs = [{'box_xyxy': box, 'class_id': label, 'class_name': names.get(label, str(label)), 'score': score}
                         for box, label, score in zip(business['boxes'], business['labels'], business['scores'])
                         if score >= config['pipeline_confidence']]
                save(ROOT/'output/test_json'/f'{Path(row["path"]).stem}.json', {'image': Path(row['path']).name, 'signs': signs, 'sign_count': len(signs)})
            if i % 50 == 0:
                print(f'Final {family}: {i}/{len(data)}', flush=True)
        report['detection'][family] = {'ap': coco_metrics(detections, truth),
                                       'fixed': fixed_metrics(detections, truth, config['confidence']),
                                       'robustness': robust_metrics(detections, truth, images, config['confidence'])}
        business_predictions = [business_pipeline(p, config['confidence']) for p in pipelines]
        report['pipeline'][family] = {'ap': coco_metrics(pipelines, typed_truth),
                                      'fixed': fixed_metrics(business_predictions, typed_truth, config['pipeline_confidence']),
                                      'robustness': robust_metrics(business_predictions, typed_truth, images, config['pipeline_confidence'])}
        save(OUT/f'errors_{family}.json', errors)
        save(OUT/f'test_{family}_detection.json', detections)
        save(OUT/f'test_{family}_pipeline.json', pipelines)
        del detector
        torch.cuda.empty_cache()
    # Save the complete report only when every required component succeeded.
    save(OUT/'final_report.json', report)
    print('Final evaluation complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['baseline', 'tune', 'benchmark', 'final'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'baseline': baseline, 'tune': tune, 'benchmark': benchmark, 'final': final}[args.stage]()

"""Two detector families trained on identical saved sign-localization splits."""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, rows, save, seed_all, load
from roadsign.boxes import to_yolo, nms
from roadsign.detectors import faster_model, DetectionData, collate_detection
from roadsign.metrics import coco_metrics

os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.ultralytics'))


def export_yolo():
    root = ROOT/'data/yolo'
    for split in ['train', 'validation']:
        (root/'images'/split).mkdir(parents=True, exist_ok=True)
        (root/'labels'/split).mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows('gtsdb', split)):
            name = Path(row['path']).stem
            output = root/'images'/split/f'{name}.png'
            if not output.exists():
                with Image.open(ROOT/row['path']) as im:
                    # Store an exact source RGB conversion; YOLO performs resizing itself.
                    im.convert('RGB').save(output)
            label = '\n'.join('0 '+' '.join(f'{v:.9f}' for v in to_yolo(a['box'], row['width'], row['height'])) for a in row['annotations'])
            (root/'labels'/split/f'{name}.txt').write_text(label)
            if i % 100 == 0:
                print(f'YOLO export {split}: {i}/{len(rows("gtsdb", split))}', flush=True)
    (root/'dataset.yaml').write_text(f'path: {root.as_posix()}\ntrain: images/train\nval: images/validation\nnames:\n  0: traffic_sign\n')
    return root/'dataset.yaml'


def train_yolo(epochs):
    from ultralytics import YOLO, settings
    integrations = {'sync', 'tensorboard', 'wandb', 'mlflow', 'clearml', 'comet', 'dvc', 'neptune'}
    settings.update({key: False for key in integrations if key in settings})
    out = ROOT/'results/detection/yolo'
    if (out/'complete.json').exists():
        return
    seed_all()
    dataset = export_yolo()
    # Download only the upstream COCO initialization; no prior project weights.
    model = YOLO('yolov8n.pt')
    start = time.perf_counter()
    model.train(data=str(dataset), epochs=epochs, imgsz=640, batch=16, device=0, workers=0,
                seed=2026, deterministic=True, project=str(ROOT/'results/detection'), name='yolo',
                exist_ok=True, patience=epochs, plots=True, val=True, cache='ram', amp=True,
                fliplr=0., flipud=0., degrees=5., translate=.05, scale=.2, mosaic=.5,
                optimizer='SGD', lr0=.01, save=True, pretrained=True)
    trained = YOLO(str(out/'weights/best.pt'))
    save(out/'complete.json', {'family': 'one-stage', 'architecture': 'YOLOv8n', 'epochs': epochs,
                             'seconds': time.perf_counter()-start, 'seed': 2026,
                             'selection': 'Ultralytics best validation fitness checkpoint',
                             'parameters': sum(p.numel() for p in trained.model.parameters()),
                             'checkpoint_bytes': (out/'weights/best.pt').stat().st_size})


def train_faster(epochs):
    out = ROOT/'results/detection/faster'
    if (out/'complete.json').exists():
        return
    seed_all()
    train_data = DetectionData(rows('gtsdb', 'train'), True)
    val_data = DetectionData(rows('gtsdb', 'validation'))
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=4, shuffle=True, num_workers=0,
                                               collate_fn=collate_detection)
    model = faster_model(True).cuda()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.005, momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(epochs*.6), int(epochs*.85)], gamma=.1)
    scaler = torch.amp.GradScaler('cuda')
    best, history = -1., []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.
        for images, targets in train_loader:
            images = [x.cuda() for x in images]
            targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss_parts = model(images, targets)
                loss = sum(loss_parts.values())
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite detection loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()*len(images)
        model.eval()
        predictions, targets = [], []
        with torch.inference_mode():
            for i in range(len(val_data)):
                image, target = val_data[i]
                result = model([image.cuda()])[0]
                boxes, scores = result['boxes'].cpu().tolist(), result['scores'].cpu().tolist()
                keep = nms(boxes, scores, .5)
                predictions.append({'boxes': [boxes[j] for j in keep], 'scores': [scores[j] for j in keep], 'labels': [0]*len(keep)})
                targets.append({'boxes': target['boxes'].tolist(), 'labels': [0]*len(target['boxes'])})
        metrics = coco_metrics(predictions, targets)
        row = {'epoch': epoch+1, 'train_loss': total_loss/len(train_data), 'validation_map': metrics['map'], 'validation_ap50': metrics['map_50']}
        history.append(row)
        save(out/'history.json', history)
        if metrics['map'] > best:
            best = metrics['map']
            torch.save({'state': model.state_dict(), 'epoch': epoch+1}, out/'best.pt')
        scheduler.step()
        print(f'Faster R-CNN {epoch+1}/{epochs}: loss={row["train_loss"]:.4f} AP50={metrics["map_50"]:.4f} mAP={metrics["map"]:.4f}', flush=True)
    save(out/'complete.json', {'family': 'two-stage', 'architecture': 'Faster R-CNN MobileNetV3 Large FPN',
                             'epochs': epochs, 'seconds': time.perf_counter()-start, 'seed': 2026,
                             'selection': 'maximum validation mAP50:95 with NMS 0.5',
                             'parameters': sum(p.numel() for p in model.parameters()),
                             'checkpoint_bytes': (out/'best.pt').stat().st_size})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=['yolo', 'faster'], required=True)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    (train_yolo if args.family == 'yolo' else train_faster)(args.epochs)

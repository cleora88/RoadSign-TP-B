"""Equal-epoch, one-factor classifier experiments; official test inaccessible."""
import argparse
import csv
import sys
import time
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, load, save, seed_all
from roadsign.classifiers import make_classifier, preprocess, manual_layers

EXPERIMENTS = [
    {'name': 'scratch_base', 'kind': 'scratch', 'optimizer': 'adamw', 'lr': .001, 'dropout': .3},
    {'name': 'scratch_sgd', 'kind': 'scratch', 'optimizer': 'sgd', 'lr': .001, 'dropout': .3},
    {'name': 'scratch_lr', 'kind': 'scratch', 'optimizer': 'adamw', 'lr': .0003, 'dropout': .3},
    {'name': 'scratch_dropout', 'kind': 'scratch', 'optimizer': 'adamw', 'lr': .001, 'dropout': 0.},
    {'name': 'mobilenet', 'kind': 'mobilenet', 'optimizer': 'adamw', 'lr': .001, 'dropout': .2},
]


def cache_images():
    folder = ROOT/'data/cache'
    folder.mkdir(exist_ok=True)
    manifest = load(ROOT/'data/manifests/gtsrb.json')
    import hashlib
    digest = hashlib.sha256((ROOT/'data/manifests/gtsrb.json').read_bytes()).hexdigest()
    target = folder/f'gtsrb64-{digest[:12]}.npy'
    if not target.exists():
        array = np.lib.format.open_memmap(target, mode='w+', dtype='uint8', shape=(len(manifest), 3, 64, 64))
        inventory = load(ROOT/'docs/local-archive-inventory.json')
        source = next(r['local_source'] for r in inventory if r['file'] == 'GTSRB_Final_Training_Images.zip')
        with zipfile.ZipFile(source) as archive:
            for i, row in enumerate(manifest):
                with Image.open(io.BytesIO(archive.read(row['path'].removeprefix('data/raw/')))) as im:
                    array[i] = np.asarray(im.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
                if i % 3000 == 0:
                    print(f'Classifier cache: {i}/{len(manifest)} images ({i/len(manifest):.1%})', flush=True)
        array.flush()
        del array
    images = torch.from_numpy(np.load(target).copy())
    labels = torch.tensor([r['class_id'] for r in manifest])
    splits = {s: torch.tensor([i for i, r in enumerate(manifest) if r['split'] == s]) for s in ['train', 'validation']}
    return images, labels, splits


def class_metrics(truth, prediction, folder):
    folder.mkdir(parents=True, exist_ok=True)
    report = classification_report(truth, prediction, labels=list(range(43)), output_dict=True, zero_division=0)
    save(folder/'metrics.json', report)
    np.savetxt(folder/'confusion.csv', confusion_matrix(truth, prediction, labels=list(range(43))), fmt='%d', delimiter=',')
    with (folder/'per_class.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class_id', 'precision', 'recall', 'f1', 'support'])
        for c in range(43):
            r = report[str(c)]
            writer.writerow([c, r['precision'], r['recall'], r['f1-score'], r['support']])
    return report


def run(epochs=30, batch=256):
    images, labels, split = cache_images()
    # The 0.48 GB uint8 cache fits in the declared ~8 GB device alongside these classifiers.
    images, labels = images.cuda(), labels.cuda()
    for config in EXPERIMENTS:
        out = ROOT/'results/classification'/config['name']
        if (out/'complete.json').exists():
            previous = load(out/'complete.json')
            if previous['epochs'] != epochs:
                raise ValueError('Existing experiment budget differs')
            continue
        seed_all()
        model = make_classifier(config['kind'], config['dropout'], pretrained=config['kind'] == 'mobilenet').cuda()
        optimizer = (torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)
                     if config['optimizer'] == 'adamw' else torch.optim.SGD(model.parameters(), lr=config['lr'], momentum=.9, weight_decay=1e-4))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler('cuda')
        history, best = [], -1.
        start = time.perf_counter()
        for epoch in range(epochs):
            model.train()
            order = split['train'][torch.randperm(len(split['train']))]
            loss_sum, correct = 0., 0
            for ids in order.split(batch):
                x, y = preprocess(images[ids], True), labels[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()*len(ids)
                correct += (logits.argmax(1) == y).sum().item()
            model.eval()
            vl, pred = 0., []
            with torch.inference_mode():
                for ids in split['validation'].split(batch):
                    with torch.autocast('cuda', dtype=torch.float16):
                        logits = model(preprocess(images[ids]))
                        loss = torch.nn.functional.cross_entropy(logits, labels[ids])
                    vl += loss.item()*len(ids)
                    pred.extend(logits.argmax(1).tolist())
            truth = labels[split['validation']].tolist()
            from sklearn.metrics import f1_score
            macro = f1_score(truth, pred, labels=list(range(43)), average='macro', zero_division=0)
            row = {'epoch': epoch+1, 'train_loss': loss_sum/len(order), 'train_accuracy': correct/len(order),
                   'validation_loss': vl/len(truth), 'validation_accuracy': float(np.mean(np.array(truth) == pred)),
                   'validation_macro_f1': float(macro), 'lr': optimizer.param_groups[0]['lr']}
            history.append(row)
            save(out/'history.json', history)
            if macro > best:
                best = macro
                out.mkdir(parents=True, exist_ok=True)
                torch.save({'state': model.state_dict(), 'config': config, 'epoch': epoch+1}, out/'best.pt')
                class_metrics(truth, pred, out/'validation')
            scheduler.step()
            print(f'{config["name"]} {epoch+1}/{epochs}: train={row["train_accuracy"]:.3f} val={row["validation_accuracy"]:.3f} F1={macro:.3f}', flush=True)
        save(out/'complete.json', {**config, 'epochs': epochs, 'seconds': time.perf_counter()-start,
                                  'best_validation_macro_f1': best, 'parameters': sum(p.numel() for p in model.parameters()),
                                  'checkpoint_bytes': (out/'best.pt').stat().st_size, 'seed': 2026})
        del model, optimizer
        torch.cuda.empty_cache()
    candidates = [(load(ROOT/'results/classification'/c['name']/'complete.json')['best_validation_macro_f1'], c['name']) for c in EXPERIMENTS]
    best = max(candidates)
    layer_rows = manual_layers()
    assert sum(r['parameters'] for r in layer_rows) == sum(p.numel() for p in make_classifier().parameters())
    save(ROOT/'results/classification/layers.json', layer_rows)
    save(ROOT/'results/classification/selection.json', {'name': best[1], 'validation_macro_f1': best[0], 'criterion': 'maximum validation macro F1', 'epochs': epochs})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=256)
    args = parser.parse_args()
    run(args.epochs, args.batch)

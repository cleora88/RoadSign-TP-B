"""Paired robustness audit, strictly validation only. No model or threshold fitting."""
import sys
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, rows, save
from roadsign.system import RoadSignSystem, annotate
from roadsign.metrics import fixed_metrics

def main():
    data = rows('gtsdb','validation')
    assert len(data)==100
    model = RoadSignSystem()
    conf = model.config['detectors'][model.family]['pipeline_confidence']
    conditions = {
        'original': lambda im: im,
        'brightness_065': lambda im: ImageEnhance.Brightness(im).enhance(.65),
        'brightness_035': lambda im: ImageEnhance.Brightness(im).enhance(.35),
        'contrast_050': lambda im: ImageEnhance.Contrast(im).enhance(.5),
        'blur_2px': lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    }
    predictions = {c:[] for c in conditions}
    truth, files = [], []
    out = ROOT/'results/evaluation/robustness_validation.json'
    example = ROOT/'output/robustness'
    example.mkdir(parents=True,exist_ok=True)
    saved = False
    for row in data:
        files.append(row['path'])
        truth.append({'boxes':[a['box'] for a in row['annotations']],
                      'labels':[a['class_id'] for a in row['annotations']]})
        with Image.open(ROOT/row['path']) as source:
            im=source.convert('RGB')
        views={}
        for key,transform in conditions.items():
            view=transform(im)
            result=model.predict(view)
            signs=result['signs']
            predictions[key].append({'boxes':[s['box_xyxy'] for s in signs],
                                     'labels':[s['class_id'] for s in signs],
                                     'scores':[s['score'] for s in signs]})
            views[key]=(view,result)
        if not saved and len(views['original'][1]['signs'])>=2 and truth[-1]['boxes'] and fixed_metrics([predictions['original'][-1]],truth[-1:],conf)['f1']==1:
            im.save(example/'input.png')
            annotate(im,views['original'][1]).save(example/'annotated.png')
            save(example/'result.json',dict(views['original'][1],image=row['path']))
            saved=True
        if len(files)%25==0: print(len(files),'of 100 scenes',flush=True)
    metrics={k:fixed_metrics(v,truth,conf) for k,v in predictions.items()}
    save(out,dict(split='validation',files=files,metrics=metrics,predictions=predictions))
    print(metrics)

if __name__=='__main__':
    main()

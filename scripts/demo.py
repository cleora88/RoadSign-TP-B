"""One-command input/annotation/JSON demonstrator; starts no server."""
import argparse
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import save
from roadsign.system import RoadSignSystem, annotate

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--image', required=True, type=Path)
    p.add_argument('--output', type=Path, default=Path('output/demo'))
    args = p.parse_args()
    system = RoadSignSystem()
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    result = system.predict(image)
    result['image'] = args.image.name
    args.output.mkdir(parents=True, exist_ok=True)
    image.save(args.output/'input.png')
    annotate(image, result).save(args.output/'annotated.png')
    save(args.output/'result.json', result)
    print(f'{result["sign_count"]} signs; {result["inference_ms"]:.1f} ms. Results: {args.output.resolve()}')

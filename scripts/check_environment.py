"""Exercise CUDA training and torchvision kernels; save actual environment."""
import json
import platform
import sys
from pathlib import Path

import numpy
import PIL
import torch
import torchvision


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment')
    torch.manual_seed(2026)
    device = torch.device('cuda')
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                torch.nn.Linear(8, 43)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    x = torch.randn(4, 3, 64, 64, device=device)
    y = torch.tensor([0, 1, 2, 3], device=device)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    kept = torchvision.ops.nms(torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device=device),
                               torch.tensor([.9, .8], device=device), .5)
    assert kept.tolist() == [0]
    torch.cuda.synchronize()
    result = {'python': sys.version, 'platform': platform.platform(),
              'cpu': platform.processor(), 'torch_cpu_threads': torch.get_num_threads(),
              'torch': torch.__version__, 'torchvision': torchvision.__version__,
              'numpy': numpy.__version__, 'pillow': PIL.__version__,
              'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
              'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
              'smoke_test': 'CUDA forward/backward/optimizer step and torchvision CUDA NMS passed',
              'smoke_loss': loss.item(), 'seed': 2026}
    root = Path(__file__).resolve().parents[1]
    (root/'environment.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

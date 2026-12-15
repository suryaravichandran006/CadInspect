"""Train a foreground/interior network for coloured parts on neutral fixtures."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn

ROOT = Path(__file__).parent / 'models'
SIZE = 160


def scene(rng, size):
    h = w = size
    ids = np.zeros((h, w), np.uint8)
    rgb = np.full((h, w, 3), rng.uniform(35, 165), np.float32)
    for i in range(1, int(rng.integers(2, 7))):
        x, y = rng.integers(0, size, 2)
        a, b = rng.integers(7, min(32, size//2), 2)
        mask = np.zeros_like(ids)
        if rng.random() < .5:
            cv2.ellipse(mask, (int(x), int(y)), (int(a), int(b)), float(rng.uniform(0, 180)), 0, 360, 1, -1)
        else:
            cv2.rectangle(mask, (int(x-a), int(y-b)), (int(x+a), int(y+b)), 1, -1)
        colour = rng.permutation([1., rng.uniform(.38, .8), rng.uniform(.05, .36)])
        rgb[mask > 0] = colour * rng.uniform(90, 250)
        ids[mask > 0] = i
    rgb *= rng.uniform(.65, 1.25, (h, w, 1)).astype('f')
    rgb += rng.normal(0, 4, rgb.shape).astype('f')
    rgb = np.uint8(np.clip(rgb, 0, 255))
    if rng.random() < .5:
        rgb = cv2.GaussianBlur(rgb, (3, 3), .8)
    return rgb, ids


def sample(rng, photos):
    if photos and rng.random() < .75:
        rgb, ids = photos[int(rng.integers(len(photos)))]
        y, x = [int(rng.integers(n-63)) for n in ids.shape]
        rgb, ids = rgb[y:y+64, x:x+64], ids[y:y+64, x:x+64]
    else:
        rgb, ids = scene(rng, 64)
    kernel = np.ones((3, 3), np.uint8)
    inner = (ids > 0) & (cv2.erode(ids, kernel) == cv2.dilate(ids, kernel))
    return rgb.transpose(2, 0, 1), np.stack([ids > 0, inner])


def export(net, path, quant):
    nodes, tensors = [], []
    prev = 'rgb'
    for i, layer in enumerate(net):
        out = 'masks' if i == len(net)-1 else f'x{i}'
        if isinstance(layer, nn.Conv2d):
            w, b = [p.detach().numpy() for p in layer.parameters()]
            key = f'w{i}'
            if quant:
                scale = np.maximum(abs(w).max((1, 2, 3))/127, 1e-8).astype('f')
                q = np.rint(w/scale[:, None, None, None]).astype('int8')
                for suffix, arr in [('q', q), ('s', scale), ('z', np.zeros_like(scale, 'int8'))]:
                    tensors.append(numpy_helper.from_array(arr, key+suffix))
                nodes.append(helper.make_node('DequantizeLinear', [key+s for s in 'qsz'], [key], axis=0))
            else:
                tensors.append(numpy_helper.from_array(w, key))
            tensors.append(numpy_helper.from_array(b, f'b{i}'))
            node = helper.make_node('Conv', [prev, key, f'b{i}'], [out], pads=[layer.padding[0]]*4,
                                    kernel_shape=list(layer.kernel_size))
        else:
            node = helper.make_node('Relu' if isinstance(layer, nn.ReLU) else 'Sigmoid', [prev], [out])
        nodes.append(node)
        prev = out
    def tensor(name, channels):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, channels, SIZE, SIZE])
    graph = helper.make_graph(nodes, 'fixture', [tensor('rgb', 3)], [tensor('masks', 2)], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def train(output, pairs, steps):
    torch.manual_seed(314)
    torch.set_num_threads(2)
    rng = np.random.default_rng(314)
    photos = []
    for image, mask in pairs:
        rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        ids = cv2.imread(mask, 0)
        if ids is None or ids.shape != rgb.shape[:2] or min(ids.shape) < 64:
            raise ValueError('Expected aligned 8-bit ID mask, at least 64x64')
        photos.append((rgb, ids))
    net = nn.Sequential(nn.Conv2d(3, 12, 1), nn.ReLU(), nn.Conv2d(12, 12, 3, padding=1),
                        nn.ReLU(), nn.Conv2d(12, 8, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(8, 2, 1), nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(), lr=.007)
    for step in range(steps):
        data, labels = zip(*(sample(rng, photos) for _ in range(12)))
        x = torch.from_numpy(np.array(data)).float()/255
        y = torch.from_numpy(np.array(labels)).float()
        pred = net(x)
        loss = nn.functional.binary_cross_entropy(pred, y, weight=1+3*(y[:, :1]-y[:, 1:]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(step, float(loss.detach()), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    net.eval()
    for q in [False, True]:
        export(net, output/('fixture-w8.onnx' if q else 'fixture.onnx'), q)
    rgb, _ = scene(rng, SIZE)
    with torch.no_grad():
        expected = net(torch.from_numpy(rgb.transpose(2, 0, 1)[None]).float()/255).numpy()
    import onnxruntime as ort
    actual = ort.InferenceSession(str(output/'fixture.onnx'), providers=['CPUExecutionProvider']).run(
        None, {'rgb': rgb.transpose(2, 0, 1)[None].astype('f')/255})[0]
    np.testing.assert_allclose(expected, actual, atol=2e-5)
    print('ONNX matches PyTorch', np.max(abs(expected-actual)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT)
    p.add_argument('--steps', type=int, default=650)
    p.add_argument('--pair', action='append', nargs=2, default=[])
    args = p.parse_args()
    train(args.output, args.pair, args.steps)

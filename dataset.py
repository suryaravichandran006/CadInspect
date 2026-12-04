"""Discover paired CAD assets and decode integer or RGB component stencils."""
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

WIDTH = 1600


@dataclass(frozen=True)
class Sample:
    key: str
    case: str
    cad: str
    real: str
    mask: str
    mapping: str
    reference: str | None


class Dataset:
    def __init__(self, source):
        self.path = Path(source)
        if self.path.is_dir():
            self.names = sorted(p.relative_to(self.path).as_posix()
                                for p in self.path.rglob('*') if p.is_file())
        else:
            with ZipFile(self.path) as archive:
                self.names = sorted(n for n in archive.namelist() if not n.endswith('/'))
        self.samples = self.discover()

    def discover(self):
        names = {name.lower(): name for name in self.names}
        if len(names) != len(self.names):
            raise ValueError('Ambiguous case-insensitive asset names')
        samples = []
        packs = [n for n in self.names if PurePosixPath(n).name.lower() == 'fg_00.png']
        for index, cad in enumerate(sorted(packs, key=lambda n: (n.count('/'), n)), 1):
            folder = cad[:-len('FG_00.png')]
            mask, mapping = (names.get((folder + name).lower())
                             for name in ('Mask_00_00.bmp', '0000.json'))
            reference = names.get((folder + 'BG_00.png').lower())
            photos = [n for n in self.names if n.startswith(folder)
                      and re.fullmatch(r'BG_.*\.(?:png|jpe?g)', n[len(folder):], re.I)]
            if not mask or not mapping or not photos:
                raise ValueError(f'Incomplete asset set in {folder or "."}')
            samples.extend(Sample(f'case{index}_{PurePosixPath(n).stem}', f'Case {index}',
                                  cad, n, mask, mapping, reference) for n in sorted(photos))
        for photo in self.names:
            match = re.fullmatch(r'(.+)_real\.(?:png|jpe?g)', photo, re.I)
            if match:
                prefix = match[1]
                assets = [names.get((prefix + suffix).lower()) for suffix in
                          ('_CAD.png', '_Mask.png', '_PartNamesToPixelMap.json')]
                if not all(assets):
                    raise ValueError(f'Missing CAD, mask or mapping for {photo}')
                key = re.sub(r'[^a-zA-Z0-9_-]', '_', PurePosixPath(prefix).name)
                samples.append(Sample(key, key, assets[0], photo, assets[1], assets[2], None))
        if not samples or len({s.key for s in samples}) != len(samples):
            raise ValueError('No unambiguous CAD/photograph pairs found')
        return samples

    def read(self, member):
        if self.path.is_dir():
            return (self.path / member).read_bytes()
        with ZipFile(self.path) as archive:
            return archive.read(member)

    def image(self, member):
        with Image.open(BytesIO(self.read(member))) as image:
            return np.array(image.convert('RGB'))

    def load(self, sample):
        cad = self.image(sample.cad)
        real = self.image(sample.real)
        raw_mask = self.image(sample.mask)
        if raw_mask.shape != cad.shape:
            raise ValueError('CAD and stencil must share the same dimensions')
        if abs((cad.shape[1] / cad.shape[0]) / (real.shape[1] / real.shape[0]) - 1) > .02:
            raise ValueError('Real and CAD aspect ratios are incompatible with this 2D view')
        parts = parse_mapping(json.loads(self.read(sample.mapping)), PurePosixPath(sample.mask).name)
        mask, diagnostics = decode(raw_mask, parts)
        parts = [dict(p, source_pixels=int((mask == p['id']).sum())) for p in parts]
        size = (min(WIDTH, cad.shape[1]), round(min(WIDTH, cad.shape[1]) * cad.shape[0] / cad.shape[1]))
        return (cv2.resize(cad, size, interpolation=cv2.INTER_AREA),
                cv2.resize(real, size, interpolation=cv2.INTER_AREA),
                cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST), parts, diagnostics)


def parse_mapping(data, mask_name):
    if isinstance(data, dict) and mask_name in data:
        data = data[mask_name]
    elif isinstance(data, dict) and len(data) == 1:
        key, wrapped = next(iter(data.items()))
        if key.lower().endswith(('.bmp', '.png')) and isinstance(wrapped, list):
            # Some exports preserve the original stencil name after the file is renamed.
            data = wrapped
    if isinstance(data, dict):
        data = [{'Name': name, 'StencilValue': value} for name, value in data.items()]
    if not isinstance(data, list) or not data:
        raise ValueError('Expected a nonempty component mapping')
    parts = []
    seen_ids, seen_colors = set(), set()
    for index, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise ValueError('Each component mapping must be an object')
        name, value = item.get('Name'), item.get('StencilValue')
        color = isinstance(value, list) and len(value) == 3 and all(type(v) is int and 0 <= v <= 255 for v in value)
        scalar = type(value) is int and 0 < value <= 255
        if not isinstance(name, str) or not name.strip() or not (scalar or color):
            raise ValueError('Invalid component name or stencil value')
        component_id = item.get('ID', value if scalar else index)
        key = tuple(value) if color else (value, 0, 0)
        if (type(component_id) is not int or not 0 < component_id <= 65535 or component_id in seen_ids
                or key == (0, 0, 0) or key in seen_colors):
            raise ValueError('Duplicate or invalid component ID or stencil color')
        seen_ids.add(component_id)
        seen_colors.add(key)
        parts.append({'id': component_id, 'name': name, 'pixel_value': value})
    return parts


def decode(rgb, parts):
    scalar = all(type(p['pixel_value']) is int for p in parts)
    gray = scalar and all(np.array_equal(rgb[:, :, 0], rgb[:, :, c]) for c in (1, 2))
    red = scalar and not rgb[:, :, 1:].any()
    if gray or red:
        packed = rgb[:, :, 0]
    else:
        source = rgb.astype(np.uint32)
        packed = (source[:, :, 0] << 16) | (source[:, :, 1] << 8) | source[:, :, 2]
    mask = np.zeros(rgb.shape[:2], np.uint16)
    if gray or red:
        palette = np.zeros(256, np.uint16)
        for part in parts:
            palette[part['pixel_value']] = part['id']
        mask = palette[packed]
    else:
        for part in parts:
            value = part['pixel_value']
            key = (value[0] << 16) | (value[1] << 8) | value[2] if isinstance(value, list) else value << 16
            mask[packed == key] = part['id']
    unknown = (packed != 0) & (mask == 0)
    ignored = int(unknown.sum())
    if ignored:
        # Only isolated transition pixels next to two distinct exact labels are tolerated.
        if ignored > max(24, packed.size * .004):
            raise ValueError(f'Stencil contains {ignored} unmapped pixels outside permitted transitions')
        y, x = np.where(unknown)
        pixels = rgb[y, x].astype(np.float32)
        neighbors = [(np.clip(y+dy, 0, rgb.shape[0]-1), np.clip(x+dx, 0, rgb.shape[1]-1))
                     for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))]
        nearby = np.stack([packed[indices] for indices in neighbors], axis=1)
        exact = np.stack([~unknown[indices] for indices in neighbors], axis=1)
        if gray:
            colors = np.repeat(nearby[..., None], 3, axis=2).astype(np.float32)
        elif red:
            colors = np.stack([nearby, np.zeros_like(nearby), np.zeros_like(nearby)], axis=2).astype(np.float32)
        else:
            colors = np.stack([(nearby >> 16) & 255, (nearby >> 8) & 255, nearby & 255], axis=2).astype(np.float32)
        transition = np.zeros(ignored, bool)
        for a, b in combinations(range(8), 2):
            lo, hi = colors[:, a], colors[:, b]
            direction = hi-lo
            fraction = ((pixels-lo)*direction).sum(axis=1)/np.maximum(1, (direction**2).sum(axis=1))
            residual = np.linalg.norm(pixels-lo-fraction[:, None]*direction, axis=1)
            transition |= exact[:, a] & exact[:, b] & (fraction > 0) & (fraction < 1) & (residual <= 2)
        if not np.all(transition):
            raise ValueError(f'Stencil contains {ignored} unmapped pixels outside permitted transitions')
    if not mask.any():
        raise ValueError('Stencil contains no mapped component pixels')
    return mask, {'ignored_boundary_pixels': ignored,
                  'encoding': 'grayscale' if gray else 'red-channel' if red else 'RGB'}


def short_name(name):
    stem = name.split('_BRep_')[0]
    if stem.lower().startswith('hex nut style'):
        return 'Hex nut'
    return stem.replace('_', ' ').strip().capitalize()

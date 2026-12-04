"""Generate a synthetic inspection dataset for a local smoke test."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def make_demo(output):
    output.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((270, 360), np.uint8)
    cv2.rectangle(mask, (65, 39), (291, 228), 1, cv2.FILLED)
    cv2.rectangle(mask, (103, 72), (252, 194), 2, cv2.FILLED)
    cv2.circle(mask, (172, 126), 15, 3, cv2.FILLED)

    cad = np.full((270, 360, 3), 30, dtype=np.uint8)
    cad[mask == 1] = [130, 145, 141]
    cad[mask == 2] = [87, 92, 105]
    cad[mask == 3] = [211, 210, 210]
    mapping = {'Box': 1, 'Plate': 2, 'Bolt': 3, 'Hidden washer': 4}

    for name in ('bolt_present', 'bolt_removed'):
        photo = cad.copy()
        if name == 'bolt_removed':
            photo[mask == 3] = [87, 92, 105]
        Image.fromarray(cad).save(output/f'{name}_CAD.png')
        Image.fromarray(photo).save(output/f'{name}_Real.jpeg', quality=97, subsampling=0)
        Image.fromarray(mask).save(output/f'{name}_Mask.png')
        (output/f'{name}_PartNamesToPixelMap.json').write_text(json.dumps(mapping, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path, default=Path('data/demo'))
    make_demo(parser.parse_args().output)

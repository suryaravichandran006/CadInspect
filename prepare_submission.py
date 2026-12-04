"""Generate actual CAD-only report, panel and evidence media from the supplied data."""
import argparse
from pathlib import Path

from PIL import Image

from dataset import Dataset
from inspect_parts import run
from render import evidence_crop, panels, write_report


def prepare(source, results, media, comparison_part=None, comparison_samples=()):
    media.mkdir(exist_ok=True, parents=True)
    results.mkdir(exist_ok=True, parents=True)
    dataset = Dataset(source)
    for sample in dataset.samples:
        report, cad, real, visuals = run(dataset, sample)
        write_report(results, report, cad, real, visuals)
        for view, picture in zip(('cad', 'real'), panels(report, cad, real, visuals)):
            picture.thumbnail((835, 705), Image.Resampling.LANCZOS)
            picture.save(media/f'{sample.key}_{view}.jpg', quality=80, optimize=True)
        for p in report['parts']:
            is_finding = p['status'] in ('ABSENT', 'REVIEW_REQUIRED')
            is_comparison = sample.key in comparison_samples and p['id'] == comparison_part
            if not is_finding and not is_comparison:
                continue
            for view, frame, box in (('cad', cad, p['cad_bbox']), ('real', real, p['expected_bbox'])):
                crop = evidence_crop(frame, box, 235)
                if crop:
                    crop.save(media/f"{sample.key}_{p['id']}_{view}.jpg", quality=82, optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--media', type=Path, required=True)
    parser.add_argument('--comparison-part', type=int)
    parser.add_argument('--comparison-samples', nargs='+', default=[])
    args = parser.parse_args()
    if bool(args.comparison_part) != bool(args.comparison_samples):
        parser.error('supply both --comparison-part and --comparison-samples')
    prepare(args.dataset, args.results, args.media, args.comparison_part, args.comparison_samples)

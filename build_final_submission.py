from io import BytesIO
from pathlib import Path
import json
import re

from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

import argparse

parser = argparse.ArgumentParser(description='Build the final four-page submission from authorized inspection outputs')
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--output', type=Path, default=Path('CADInspect_VizExperts_Submission_Final.pdf'))
args = parser.parse_args()
ROOT = args.run
OUTPUT = args.output
MEDIA = ROOT / 'media'
GITHUB = 'https://github.com/suryaravichandran006/CadInspect'
CASES = [
    ('case1_BG_00', 'BG_00.png'),
    ('case1_BG_00_TestImage', 'BG_00_TestImage.png'),
    ('case1_BG_00_TestImage2', 'BG_00_TestImage2.png'),
    ('case1_BG_00_TestImage3', 'BG_00_TestImage3.png'),
    ('case2_BG_00', 'BG_00.png'),
]
STATUS = ('PRESENT', 'ABSENT', 'REVIEW_REQUIRED', 'NOT_VISIBLE')
REPORTS = {key: json.loads((ROOT / 'results' / f'{key}.json').read_text()) for key, _ in CASES}
EVAL = json.loads((ROOT / 'evaluation/metrics.json').read_text())
test_log = (ROOT / 'test_results.txt').read_text()
TESTS = int(re.search(r'Ran (\d+) tests', test_log)[1])
REFERENCE = json.loads((ROOT / 'reference_results/case1_BG_00_TestImage2.json').read_text())
assert test_log.strip().endswith('OK')
assert [p['id'] for p in REFERENCE['parts'] if p['status'] == 'REVIEW_REQUIRED'] == [10, 24]
assert all(row['improved'] == REPORTS[row['sample']]['counts'] for row in EVAL['clean'])


def asset(key, suffix):
    return (MEDIA/f'{key}_{suffix}.jpg').read_bytes()


def part_name(key, identifier):
    part = next(p for p in REPORTS[key]['parts'] if p['id'] == identifier)
    return f'{part["name"]} (#{identifier})'


def embedded_jpegs(page):
    objects = page['/Resources']['/XObject']
    return [objects[operands[0]].get_data()
            for operands, operator in page.get_contents().operations if operator == b'Do']


PAIRS = [[asset(key, suffix) for suffix in ('cad', 'real')] for key, _ in CASES]
C2_CROPS = [asset('case2_BG_00', f'{identifier}_real') for identifier in (30, 31)]

W, H = A4
LEFT, RIGHT = 38, W - 38
CONTENT_WIDTH = RIGHT - LEFT
BOOK = Canvas(str(OUTPUT), pagesize=A4, pageCompression=1, invariant=1)
BOOK.setTitle('CAD-Based Component Inspection')
BOOK.setAuthor('Surya R')
BOOK.setSubject('VizExperts AI Developer Intern Assignment')


def text(x, y, value, size=10.5, bold=False, align='left'):
    BOOK.setFillGray(0)
    BOOK.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    if align == 'center':
        BOOK.drawCentredString(x, H-y, value)
    else:
        BOOK.drawString(x, H-y, value)


def paragraph(x, y, value, width=CONTENT_WIDTH, size=10.5, leading=14.5):
    line = ''
    for word in value.split():
        trial = f'{line} {word}'.strip()
        if line and stringWidth(trial, 'Helvetica', size) > width:
            text(x, y, line, size)
            y += leading
            line = word
        else:
            line = trial
    if line:
        text(x, y, line, size)
    return y + leading


def rule(x1, y1, x2, y2, weight=.45):
    BOOK.setLineWidth(weight)
    BOOK.setStrokeGray(0)
    BOOK.line(x1, H-y1, x2, H-y2)


def picture(data, center, top, max_width, max_height):
    img = ImageReader(BytesIO(data))
    width, height = img.getSize()
    scale = min(max_width / width, max_height / height)
    width, height = width * scale, height * scale
    BOOK.drawImage(img, center-width/2, H-top-height, width, height)
    return height


def counts_for(key):
    return [REPORTS[key]['counts'][status] for status in STATUS]


def legend(y):
    x = LEFT
    labels = ('Present', 'Absent (expected location)', 'Review required', 'Not visible')
    colors = ((57,194,129), (249,89,93), (248,188,71), (146,155,168))
    for label, color in zip(labels, colors):
        BOOK.setFillColorRGB(*(v/255 for v in color))
        BOOK.rect(x, H-y, 8, 8, fill=1, stroke=0)
        text(x+13, y, label, 9.5)
        x += 13 + stringWidth(label, 'Helvetica', 9.5) + 22


def case_one_page():
    text(LEFT, 48, 'CAD-Based Component Inspection', 19, True)
    text(LEFT, 67, 'Surya R  |  VizExperts AI Developer Intern Assignment', 10)
    text(LEFT, 86, GITHUB, 9.7)
    end_x = LEFT + stringWidth(GITHUB, 'Helvetica', 9.7)
    rule(LEFT, 88, end_x, 88, .45)
    BOOK.linkURL(GITHUB, (LEFT, H-90, end_x, H-76), relative=0, thickness=0)
    text(LEFT, 102, 'Run after installation   python inspect_parts.py data/assignment.zip --out results', 9.5)
    text(LEFT, 127, 'Problem Statement 1 - Test Case 1', 13, True)
    paragraph(LEFT, 146, 'I decoded the CAD masks to identify parts and aligned each photo using fixed assembly edges. '
              'I inspected each expected part location using shape, edge alignment, contrast and texture.',
              size=10.3, leading=13)
    cad_center, photo_center = 304, 479
    text(LEFT, 182, 'Sample and CAD-only counts', 10, True)
    text(cad_center, 182, 'CAD render', 10, True, 'center')
    text(photo_center, 182, 'Real photograph', 10, True, 'center')
    rule(LEFT, 188, RIGHT, 188)
    findings = {
        'case1_BG_00_TestImage': 'Missing at the upper-right mount: washer #10 and hex nut #24.',
        'case1_BG_00_TestImage3': 'Review at the upper-left mount: hex nut #25.',
    }
    for i, ((key, filename), images) in enumerate(zip(CASES[:4], PAIRS[:4])):
        top = 193 + i*134
        present, absent, review, hidden = counts_for(key)
        text(LEFT, top+23, filename, 10.4, True)
        text(LEFT, top+42, f'Present {present}  |  Absent {absent}', 10)
        text(LEFT, top+57, f'Review required {review}  |  Not visible {hidden}', 10)
        if key in findings:
            paragraph(LEFT, top+79, findings[key], width=166, size=10, leading=13)
        picture(images[0], cad_center, top, 162, 125)
        picture(images[1], photo_center, top, 162, 125)
    legend(741)
    paragraph(LEFT, 762, 'Not visible means hidden, outside the frame, or showing too little area to inspect reliably.',
              size=9.4, leading=12)
    text(LEFT, 785, 'TestImage2, separate reference-assisted run', 9.7, True)
    ref = REFERENCE['counts']
    text(LEFT, 801, f'Present {ref["PRESENT"]}  |  Absent {ref["ABSENT"]}  |  Review required {ref["REVIEW_REQUIRED"]}  |  '
         f'Not visible {ref["NOT_VISIBLE"]}. See evidence on page 4.', 9.4)
    BOOK.showPage()


def case_two_page():
    text(LEFT, 52, 'Problem Statement 1 - Test Case 2', 17, True)
    text(LEFT, 78, 'BG_00.png', 10.5)
    column = (CONTENT_WIDTH - 13) / 2
    centers = (LEFT+column/2, RIGHT-column/2)
    for center, label, data in zip(centers, ('CAD render', 'Real photograph'), PAIRS[4]):
        text(center, 108, label, 10.5, True, 'center')
        picture(data, center, 117, column, 191)
    text(LEFT, 333, 'Missing M8 bolts', 12, True)
    for center, label, data in zip((W/2-88,W/2+88),
                                   (part_name('case2_BG_00', 30), part_name('case2_BG_00', 31)),
                                   C2_CROPS):
        height = picture(data, center, 345, 132, 127)
        text(center, 345+height+16, label, 9.5, align='center')
    text(LEFT, 522, 'CAD-only results', 12, True)
    centers = (279, 345, 424, 518)
    text(LEFT, 544, 'Test case and sample', 10, True)
    for center, label in zip(centers, ('Present', 'Absent', 'Review required', 'Not visible')):
        text(center, 544, label, 10, True, 'center')
    rule(LEFT, 550, RIGHT, 550)
    for i, (key, filename) in enumerate(CASES):
        y = 568+20*i
        text(LEFT, y, f'{1 if i < 4 else 2}  /  {filename}', 10)
        for center, count in zip(centers, counts_for(key)):
            text(center, y, str(count), 10, align='center')
    rule(LEFT, 655, RIGHT, 655)
    legend(677)
    paragraph(LEFT, 708, 'Registration assumes a similar camera viewpoint and sufficient visible assembly features. '
              'It supports bounded translation, rotation and scale.', size=10, leading=14)
    paragraph(LEFT, 747, f'All {TESTS} automated tests passed, and median load and inspection time was '
              f'{EVAL["median_processing_ms"]:.1f} ms per photo across five trials on Apple Silicon.',
              size=10, leading=14)
    paragraph(LEFT, 787, 'Evaluation used the supplied photos. Generalization to unseen assemblies has no independent '
              'validation.', size=10, leading=14)
    BOOK.showPage()


def diagram_node(center, top, width, label, height=34):
    BOOK.setLineWidth(.65)
    BOOK.setStrokeGray(0)
    BOOK.rect(center-width/2, H-top-height, width, height, stroke=1, fill=0)
    text(center, top+height/2+3.7, label, 10.5, align='center')


def down(x, top, bottom):
    rule(x, top, x, bottom, .65)
    rule(x-3.4, bottom-4.1, x, bottom, .65)
    rule(x+3.4, bottom-4.1, x, bottom, .65)


def position_page():
    text(LEFT, 52, 'Position and Dimension Verification', 19, True)
    text(LEFT, 77, 'Problem Statement 2 - Proposed architecture', 11)
    center = W/2
    diagram_node(center-102, 101, 183, 'CAD model and tolerances')
    diagram_node(center+102, 101, 183, 'Calibrated image acquisition')
    for endpoint in (center-102, center+102):
        rule(endpoint, 135, endpoint, 145, .65)
        rule(endpoint, 145, center, 145, .65)
    down(center, 145, 156)
    steps = (
        'Registration and pose estimation',
        'Component localization and matching',
        'Position and dimension measurement',
        'Tolerance comparison',
        'PASS / FAIL / REVIEW',
    )
    for i, step in enumerate(steps):
        top = 156 + 43*i
        diagram_node(center, top, 286, step, height=30)
        if i != len(steps)-1:
            down(center, top+30, top+43)
    notes = [
        ('1. Position verification', 'Estimate assembly pose from fixed reference features. Compare each '
         'matched part position with its nominal location in the same coordinate frame.'),
        ('2. Orientation verification', 'Fit an axis, edge or plane to the observed part. Compare its angle '
         'with the CAD orientation, allowing equivalent angles for symmetric parts.'),
        ('3. Dimensional verification', 'Fit geometry to the observed edges and compare dimensions such '
         'as bolt diameter or face width with the drawing.'),
        ('4. Tolerance-based decision-making', 'Pass when the uncertainty interval fits within tolerance '
         'and fail when it falls entirely outside. Review measurements that cross a limit or lack reliable evidence.'),
    ]
    y = 383
    for label, detail in notes:
        text(LEFT, y, label, 10.5, True)
        paragraph(LEFT, y+15, detail, size=9.8, leading=12.5)
        y += 49
    paragraph(LEFT, 584, 'Physical measurements require calibration and a known scale. Non-planar dimensions '
              'may require calibrated stereo, multiple views or structured light.', size=9.8, leading=12.5)
    text(LEFT, 627, 'Approach and Future Extension', 12, True)
    paragraph(LEFT, 648, 'Five photos are too few for supervised training. CAD masks provide the part geometry, '
              'and deterministic shape and appearance checks give a reason for each decision. A pretrained feature '
              'trial did not establish a reliable improvement.', size=9.8, leading=13)
    paragraph(LEFT, 696, 'Generate CAD images with instance masks and vary light, pose, material and occlusion '
              'through domain randomization. Train Mask R-CNN or YOLO segmentation and validate it on real photographs.',
              size=9.8, leading=13)
    paragraph(LEFT, 747, 'Estimate six-degree-of-freedom pose from 3D-to-2D matches using PnP and RANSAC. '
              'Use subpixel edges or ellipse fitting for calibrated bolt measurements.',
              size=9.8, leading=13)
    BOOK.showPage()


def evidence_page():
    text(LEFT, 50, 'Test Case 1 - Evidence crops', 17, True)
    cad_center, real_center = 215, 383

    def crop_pair(y, left, right, left_label, right_label):
        text(cad_center, y, left_label, 9.8, align='center')
        text(real_center, y, right_label, 9.8, align='center')
        picture(left, cad_center, y+8, 150, 124)
        picture(right, real_center, y+8, 150, 124)

    missing = 'case1_BG_00_TestImage'
    text(LEFT, 83, 'BG_00_TestImage.png - Upper-right mount', 11.3, True)
    text(LEFT, 100, f"{part_name(missing, 10)} and {part_name(missing, 24)}", 9.8)
    crop_pair(122, asset(missing, '10_cad'), asset(missing, '10_real'), 'Expected CAD location', 'Observed photograph')
    paragraph(LEFT, 272, 'The photographed mount shows a flat surface with no supported washer or fastener contour.',
              size=10, leading=13)

    altered = 'case1_BG_00_TestImage2'
    text(LEFT, 312, 'BG_00_TestImage2.png - Upper-right mount', 11.3, True)
    text(LEFT, 329, 'Separate reference-assisted appearance check for #10 and #24', 9.8)
    crop_pair(353, asset('case1_BG_00', '24_real'), asset(altered, '24_real'),
              'Original reference photograph', 'Observed photograph')
    paragraph(LEFT, 504, 'The components appear to remain installed. The CAD-only run reports them present. '
              'Their appearance differs from the original photo, so the reference-assisted run flags both for review.',
              size=10, leading=13)

    review = 'case1_BG_00_TestImage3'
    text(LEFT, 565, 'BG_00_TestImage3.png - Upper-left mount', 11.3, True)
    text(LEFT, 582, part_name(review, 25), 9.8)
    crop_pair(607, asset(review, '25_cad'), asset(review, '25_real'), 'Expected CAD location', 'Observed photograph')
    paragraph(LEFT, 757, 'The mount retains local edge evidence, while the head texture and relief are atypical. '
              'The CAD-only run therefore marks #25 as review required.', size=10, leading=13)
    BOOK.showPage()


case_one_page()
case_two_page()
position_page()
evidence_page()
BOOK.save()

final = PdfReader(OUTPUT)
assert len(final.pages) == 4
assert OUTPUT.stat().st_size < 950_000
assert embedded_jpegs(final.pages[0]) == [image for pair in PAIRS[:4] for image in pair]
assert embedded_jpegs(final.pages[1]) == PAIRS[4] + C2_CROPS
assert f'{EVAL["median_processing_ms"]:.1f} ms per photo' in final.pages[1].extract_text()
assert 'PASS / FAIL / REVIEW' in final.pages[2].extract_text()
assert {entry.get_object()['/A']['/URI'] for entry in final.pages[0]['/Annots']} == {GITHUB}
print(f'{len(final.pages)} pages | {OUTPUT.stat().st_size:,} bytes')

"""Presentation helpers shared by the CLI, dashboard and submission report."""
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inspect_parts import COLORS, csv_text

LABELS = {'PRESENT': 'Present', 'ABSENT': 'Absent', 'REVIEW_REQUIRED': 'Review required', 'NOT_VISIBLE': 'Not visible'}
INK = '#eef1f4'
MUTED = '#aab3bf'
BACKGROUND = '#15181c'


def font(size, bold=False):
    paths = ('/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf',
             '/usr/share/fonts/truetype/dejavu/DejaVuSans' + ('-Bold' if bold else '') + '.ttf')
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def bounded(box, width, height, pad):
    x, y, w, h = box
    return max(0, x-pad), max(0, y-pad), min(width, x+w+pad), min(height, y+h+pad)


def scene_box(stencil_regions, shape):
    if not stencil_regions:
        return 0, 0, shape[1], shape[0]
    union = np.logical_or.reduce([mask[0] | mask[1] for mask in stencil_regions.values()])
    return bounded(cv2.boundingRect(union.astype(np.uint8)), shape[1], shape[0], round(shape[1]*.047))


def dashed_rect(image, box, color, thickness=3, dash=9):
    x, y, w, h = box
    for a, b, d in ((x, y, w), (x, y+h, w)):
        for j in range(0, d, dash*2):
            cv2.line(image, (a+j, b), (a+min(j+dash, d), b), color, thickness, cv2.LINE_AA)
    for a, b, d in ((x, y, h), (x+w, y, h)):
        for j in range(0, d, dash*2):
            cv2.line(image, (a, b+j), (a, b+min(j+dash, d)), color, thickness, cv2.LINE_AA)


def callout(draw, bounds, anchor, label, color, occupied):
    w, h = bounds
    x, y = anchor
    face = font(26, True)
    label_width = round(draw.textlength(label, font=face)) + 22
    for dx, dy in ((35, -34), (-label_width-38, -34), (35, 26), (-label_width-38, 26), (12, -74), (12, 60)):
        a, b = max(3, min(w-label_width-3, x+dx)), max(3, min(h-39, y+dy))
        rect = (a, b, a+label_width, b+36)
        if all(rect[2]+4 < p[0] or p[2]+4 < rect[0] or rect[3]+4 < p[1] or p[3]+4 < rect[1] for p in occupied):
            break
    occupied.append(rect)
    tx = min(max(a, x), a+label_width)
    draw.line((x, y, tx, b+18), fill='#13171a', width=6)
    draw.line((x, y, tx, b+18), fill=color, width=3)
    draw.rounded_rectangle(rect, radius=5, fill='#161a1e', outline=color, width=2)
    draw.text((a+10, b+2), label, font=face, fill=color)


def panels(report, cad, real, visuals, annotated=True):
    x0, y0, x1, y1 = scene_box(visuals, cad.shape)
    pictures = []
    for j, source in enumerate((cad, real)):
        out = source.copy()
        labels = []
        rows = sorted(report['parts'], key=lambda row: (row['status'] != 'PRESENT', -row['coherent_pixels']))
        if annotated and (j == 0 or report['registration']['reliable']):
            for row in rows:
                if row['id'] not in visuals:
                    continue
                status = row['status']
                color = COLORS[status]
                region = visuals[row['id']][j]
                box = row['expected_bbox'] if j else row['cad_bbox']
                if not box:
                    continue
                x, y, w, h = box
                if j and status != 'PRESENT':
                    dashed_rect(out, [x-3, y-3, w+6, h+6], color)
                elif j and row['observed_center']:
                    cx, cy = map(round, row['observed_center'])
                    if row['observed_bbox'] and row['coherent_pixels'] < .019*out.shape[0]*out.shape[1]:
                        bx, by, bw, bh = row['observed_bbox']
                        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), color, 3, cv2.LINE_AA)
                    elif row['coherent_pixels'] > .019*out.shape[0]*out.shape[1]:
                        # The formation outline is the registered expected structure.
                        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(out, contours, -1, color, 3, cv2.LINE_AA)
                    cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
                else:
                    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(out, contours, -1, color, 3, cv2.LINE_AA)
                if status in ('ABSENT', 'REVIEW_REQUIRED'):
                    labels.append((x+w//2-x0, y-4-y0, f"#{row['id']:02d}", color))
        pic = Image.fromarray(out[y0:y1, x0:x1])
        if labels:
            draw = ImageDraw.Draw(pic)
            occupied = []
            for x, y, label, color in labels:
                callout(draw, pic.size, (x, y), label, color, occupied)
        pictures.append(pic)
    return pictures


def evidence_crop(image, box, selected_size=290):
    if box is None:
        return None
    x, y, w, h = box
    pad = max(16, round(max(w, h)*.42))
    cropped = Image.fromarray(image).crop(bounded(box, image.shape[1], image.shape[0], pad))
    cropped.thumbnail((selected_size, selected_size), Image.Resampling.LANCZOS)
    if max(cropped.size) < selected_size:
        ratio = selected_size/max(cropped.size)
        cropped = cropped.resize(tuple(round(n*ratio) for n in cropped.size), Image.Resampling.LANCZOS)
    return cropped


def screenshot(report, views, output):
    width, height = 1600, 1060
    margin = 42
    canvas = Image.new('RGB', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    def line(x, y, text, size=22, color=INK, bold=False):
        draw.text((x, y), str(text), fill=color, font=font(size, bold))

    line(margin, 27, 'CADInspect', 49, bold=True)
    line(margin, 92, 'CAD-Guided Assembly Verification', 23, MUTED)
    line(1020, 52, report['sample'], 23, bold=True)
    line(1020, 87, f"{report['mode']}  /  {report['processing_ms'] / 1000:.2f} s", 21, MUTED)
    metrics = [('Total', report['total'], INK)] + [(LABELS[s], n, COLORS[s]) for s, n in report['counts'].items()]
    for j, (name, value, color) in enumerate(metrics):
        x = margin+j*303
        draw.rectangle((x, 139, x+288, 229), fill='#22262b')
        line(x+15, 149, name, 20, color)
        line(x+15, 171, value, 41, INK, True)
    for j, view in enumerate(views):
        x = margin + j*765
        line(x, 252, ('CAD render', 'Real photograph')[j], 26, bold=True)
        view.thumbnail((750, 565), Image.Resampling.LANCZOS)
        draw.rectangle((x, 289, x+750, 855), fill='#111316')
        canvas.paste(view, (x+(750-view.width)//2, 289+(565-view.height)//2))
    line(margin, 880, 'Inspection findings', 27, bold=True)
    issues = [p for p in report['parts'] if p['status'] in ('ABSENT', 'REVIEW_REQUIRED')]
    if not issues:
        line(margin, 925, 'No absence or review findings among visible components.', 23, MUTED)
    for j, p in enumerate(issues[:4]):
        x, y = margin+(j%2)*760, 920+(j//2)*33
        line(x, y, f"#{p['id']:02d}  {p['display_name']}  /  {LABELS[p['status']]}", 23, COLORS[p['status']], True)
    line(margin, 1012, 'Dashed markers show expected photo locations. Green markers use local photo evidence.', 19, MUTED)
    canvas.save(output)


def jpeg(image, quality=83):
    stream = BytesIO()
    image.save(stream, format='JPEG', quality=quality, optimize=True)
    return stream.getvalue()


def write_report(out, report, cad, real, visuals):
    name = report['sample']
    (out/(name+'.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out/(name+'.csv')).write_text(csv_text(report), encoding='utf-8')
    screenshot(report, panels(report, cad, real, visuals), out/(name+'.png'))

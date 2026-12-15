"""Generate a reproducible textured two-plane target and a labelled RGB sequence."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from live.enrol import build


def generate(root):
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(108)
    K = np.array([[420., 0, 200], [0, 420, 150], [0, 0, 1]])
    faces = np.array([[[-175, -120, 0], [175, -120, 0], [175, 120, 0], [-175, 120, 0]],
                      [[-50, -55, -38], [95, -55, -38], [95, 65, -38], [-50, 65, -38]]], float)
    obj = root/'target.obj'
    with obj.open('w') as f:
        for x, y, z in faces.reshape(-1, 3):
            print('v', x, y, z, file=f)
        print('f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8', file=f)
    textures = []
    for _ in faces:
        noise = rng.integers(55, 250, size=(120, 175), dtype='uint8')
        textures.append(np.stack([noise, noise//2, noise//4], axis=2))
    corners = np.float32([[0, 0], [174, 0], [174, 119], [0, 119]])

    def render(rv, t):
        image = np.full((300, 400, 3), 70, 'uint8')
        label = np.zeros((300, 400), 'uint8')
        for texture, face in zip(textures, faces):
            uv = cv2.projectPoints(face, rv, t, K, None)[0].reshape(-1, 2)
            matrix = cv2.getPerspectiveTransform(corners, uv.astype('float32'))
            warped = cv2.warpPerspective(texture, matrix, (400, 300))
            inside = warped[:, :, 0] > 40
            image[inside] = warped[inside]
            label[inside] = 255
        return image, label

    t0 = np.array([0., 0., 500.])
    rgb, mask = render(np.zeros(3), t0)
    photo, label = str(root/'ref.png'), str(root/'mask.png')
    cv2.imwrite(photo, rgb[:, :, ::-1])
    cv2.imwrite(label, mask)
    xyz = np.vstack([faces.reshape(-1, 3), faces.mean(1)])
    uv = cv2.projectPoints(xyz, np.zeros(3), t0, K, None)[0].reshape(-1, 2)
    cfg = dict(K=[420, 420, 200, 150], pairs=np.hstack([xyz, uv]).tolist())
    (root/'config.json').write_text(json.dumps(cfg))
    pack = build(cfg, obj, photo, [(photo, label)])
    (root/'pack.json').write_text(json.dumps(pack))
    truth = []
    writer = cv2.VideoWriter(str(root/'replay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 12, (400, 300))
    web = cv2.VideoWriter(str(root/'replay.webm'), cv2.VideoWriter_fourcc(*'VP90'), 12, (400, 300))
    with (root/'frames.bin').open('wb') as stream:
        for i in range(96):
            phase = i * np.pi / 24
            rv = np.array([.018*np.sin(phase), .055*np.sin(phase), .02*np.cos(phase)])
            t = t0 + [42*np.sin(phase), 5*np.cos(phase), 5*np.sin(phase*2)]
            image, mask = render(rv, t)
            image = cv2.convertScaleAbs(image, alpha=.86+.13*np.cos(phase))
            state = 'visible'
            if 23 <= i <= 26:
                state = 'occluded'
                image.fill(0)
                mask.fill(0)
            if 60 <= i <= 64:
                image = cv2.blur(image, (9, 3))
                state = 'blur'
            if 76 <= i <= 81:
                image[:, :175] = 70
                mask[:, :175] = 0
                state = 'partial'
            truth.append(dict(R=cv2.Rodrigues(rv)[0].tolist(), t=t.tolist(), state=state))
            stream.write(cv2.cvtColor(image, cv2.COLOR_RGB2RGBA).tobytes())
            stream.write(mask.tobytes())
            if web.isOpened():
                web.write(image[:, :, ::-1])
            if writer.isOpened():
                writer.write(image[:, :, ::-1])
    web.release()
    writer.release()
    video = cv2.VideoCapture(str(root/'replay.mp4'))
    if video.isOpened():
        with (root/'compressed.bin').open('wb') as output, (root/'frames.bin').open('rb') as raw:
            for _ in truth:
                ok, decoded = video.read()
                if not ok:
                    raise RuntimeError('Truncated generated replay')
                output.write(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGBA).tobytes())
                raw.seek(400*300*4, 1)
                output.write(raw.read(400*300))
        video.release()
    (root/'truth.json').write_text(json.dumps(truth))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    generate(parser.parse_args().directory)

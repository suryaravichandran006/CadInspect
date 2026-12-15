"""Compare the real browser shader with ORT outputs. All pixels stay local."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from live.tests.replay import bundle
from live.train import ROOT, scene


def encoded(array):
    return base64.b64encode(array).decode()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--esbuild', default='esbuild')
    p.add_argument('--photos', type=Path)
    args = p.parse_args()
    session = ort.InferenceSession(str(ROOT/'fixture-w8.onnx'), providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(8983)
    samples = [scene(rng, 160)[0] for _ in range(3)]
    if args.photos:
        for photo in sorted(args.photos.rglob('BG*.png')):
            pixels = cv2.resize(cv2.imread(str(photo)), (160, 160), interpolation=cv2.INTER_AREA)
            samples.append(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    inputs = []
    for image in samples:
        masks = session.run(None, {'rgb': image.transpose(2, 0, 1)[None].astype('f')/255})[0]
        inputs.append([encoded(cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)), encoded(masks)])
    script = bundle(ROOT.parent, args.esbuild, 'gpu.mjs')
    script += '\nconst cases='+json.dumps(inputs)
    script += """
    function check(){
      const network=gpu()
      const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
      let max=0,total=0,flips=0,count=0
      for(const [pixels,expected] of cases){
        const actual=network.infer(bytes(pixels))
        const oracle=new Float32Array(bytes(expected).buffer)
        for(let i=0;i<actual.length;i++){
          const err=Math.abs(oracle[i]-actual[i])
          max=Math.max(max,err)
          total+=err
          const threshold=i<160*160?.5:.65
          if((oracle[i]>=threshold)!==(actual[i]>=threshold))flips++
          count++
        }
      }
      return {passed:max<.001,cases:cases.length,count,max,mean:total/count,flips}
    }
    try{document.body.innerText=JSON.stringify(check())}
    catch(e){document.body.innerText=e.message}
    """
    args.output.write_text('<!doctype html><title>Inference parity</title><body><script type="module">'+
                           script+'</script></body>')

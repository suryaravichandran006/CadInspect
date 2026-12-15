"""Build a self-contained browser integration test from the live client and generated fixture."""
import argparse
import base64
import json
import subprocess
from pathlib import Path


def bundle(dirpath, executable, name):
    return subprocess.check_output([str(Path(executable).resolve()) if '/' in executable else executable, name, '--bundle', '--format=iife' if name=='worker.mjs' else '--format=esm',
                                    '--external:./vendor/*', '--log-level=error'],
                                   cwd=dirpath, text=True)


def build(folder, executable):
    src = Path(__file__).resolve().parents[1]
    html = (src/'index.html').read_text()
    html = html.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'").replace(
        "default-src 'self'", "default-src 'self'; style-src 'unsafe-inline'")
    html = html.replace('<link rel="stylesheet" href="style.css" />',
                        '<style>'+(src/'style.css').read_text()+'</style>')
    worker = bundle(src, executable, 'worker.mjs')
    script = bundle(src, executable, 'app.mjs')
    worker_url = 'URL.createObjectURL(new Blob(['+json.dumps(worker)+"], {type:'text/javascript'}))"
    original = 'new URL("./worker.mjs", import.meta.url)'
    if original not in script:
        raise RuntimeError('Worker entry point changed')
    script = script.replace(original, worker_url).replace('{ type: "module" }', '{ type: "classic" }')
    for key, name in [('pack', 'pack.json'), ('clip', 'replay.webm')]:
        data = base64.b64encode((folder/name).read_bytes()).decode()
        script += f"""
        {{
          const files=new DataTransfer()
          files.items.add(new File([Uint8Array.from(atob('{data}'),c=>c.charCodeAt(0))],'{name}'))
          document.getElementById('{key}').files=files.files
          document.getElementById('{key}').dispatchEvent(new Event('change'))
        }}
        """
    script += """
    const summary=document.createElement('pre')
    summary.style='white-space:pre-wrap;padding:12px;font-size:16px'
    document.body.prepend(summary)
    document.getElementById('cloud').checked=true
    if(location.hash==='#gpu') document.getElementById('segment').value='gpu'
    document.getElementById('start').click()
    const check=setInterval(()=>{
      const message=document.getElementById('note').textContent
      if(document.getElementById('stop').disabled){
        clearInterval(check)
        const n=history.length
        if(n<2){summary.textContent='FAIL '+message;return}
        const elapsed=history.at(-1).timeMs-history[0].timeMs
        const times=history.map(r=>r.frameMs).sort((a,b)=>a-b)
        const lost=history.findIndex(r=>r.state==='Lost' && !r.pose)
        const poses=history.filter(r=>r.pose && r.objects.length).length
        const ok=message==='Recording complete' && poses>0 && lost>=0 &&
          history.slice(lost+1).some(r=>r.pose) && !document.getElementById('save').disabled &&
          !document.getElementById('capture').disabled && document.documentElement.scrollWidth<=innerWidth
        summary.textContent=JSON.stringify({ok,message,frames:n,poses,lost,
          fps:1000*(n-1)/elapsed,p50:times[Math.floor(n*.5)],p95:times[Math.floor(n*.95)],
          backend:history[0].backend,points:history.at(-1).points,viewport:innerWidth})
      }
    },200)
    """
    return html.replace('<script type="module" src="app.mjs"></script>',
                        '<script type="module">'+script.replace('</script', '<\\/script')+'</script>')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--esbuild', default='esbuild')
    args = p.parse_args()
    (args.folder/'check.html').write_text(build(args.folder, args.esbuild))
    (args.folder/'mobile.html').write_text(
        '<!doctype html><meta charset="utf-8"><iframe style="width:390px;height:844px" src="check.html#gpu"></iframe>')

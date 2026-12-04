"""CAD-guided, aligned-view inspection. No trained weights or network required."""
import argparse, json, zipfile, io, csv, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH=1600
COLORS={'PRESENT':(36,186,120),'ABSENT':(237,70,75),'REVIEW':(244,176,65),'NOT_VISIBLE':(145,155,169)}

def image(z,path):
    return np.array(Image.open(io.BytesIO(z.read(path))).convert('RGB'))

def load(z,prefix,photo):
    cad=image(z,prefix+'FG_00.png'); raw=image(z,prefix+photo); mask=image(z,prefix+'Mask_00_00.bmp')
    if cad.shape!=raw.shape or mask.shape!=cad.shape: raise ValueError('Expected aligned, equally sized images')
    if np.any(mask[:,:,1:]): raise ValueError('Expected red-channel stencil encoding')
    parts=next(iter(json.loads(z.read(prefix+'0000.json')).values()))
    ids=[p['StencilValue'] for p in parts]
    if len(set(ids))!=len(ids) or set(np.unique(mask[:,:,0]))-set(ids)-{0}: raise ValueError('Invalid stencil mapping')
    sz=(WIDTH,round(cad.shape[0]*WIDTH/cad.shape[1]))
    return cv2.resize(cad,sz),cv2.resize(raw,sz),cv2.resize(mask[:,:,0],sz,interpolation=cv2.INTER_NEAREST),parts

def geometry(mask,i):
    n,lab,stats,_=cv2.connectedComponentsWithStats((mask==i).astype('uint8'), connectivity=8)
    if n==1:return None,0,0
    j=1+np.argmax(stats[1:,4]); a=int(stats[j,4]); total=int(stats[1:,4].sum())
    return lab==j,a,total

def field(rgb):
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')
    grad=np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0)/8,cv2.Sobel(g,cv2.CV_32F,0,1)/8)
    edges=cv2.Canny(cv2.GaussianBlur(g.astype('uint8'),(5,5),0),25,65)
    d=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    return g,grad,d

def measure(cm,f):
    g,grad,d=f; a=int(cm.sum()); x,y,w,h=cv2.boundingRect(cm.astype('uint8'))
    pad=max(12,int(np.sqrt(a/np.pi))); x0=max(0,x-pad); y0=max(0,y-pad); x1=min(g.shape[1],x+w+pad); y1=min(g.shape[0],y+h+pad)
    sl=np.s_[y0:y1,x0:x1]; c=cm[sl].astype('uint8'); gg=g[sl]; gr=grad[sl]
    b=c-cv2.erode(c,np.ones((3,3),np.uint8)); edge=float(np.mean(d[sl][b>0]<=10))
    r=np.sqrt(a/np.pi); outside=cv2.distanceTransform(1-c,cv2.DIST_L2,5)
    ring=(outside>r*.5)&(outside<r*.9); contrast=float(gg[c>0].mean()-gg[ring].mean()) if ring.any() else 0.
    return {'edge_support':edge,'gradient_p90':float(np.percentile(gr[c>0],90)),'texture_std':float(gg[c>0].std()),'contrast':contrast}

def decision(name,a,w,h,e,change=None):
    if a<200 or min(w,h)<8: return 'NOT_VISIBLE','Insufficient coherent visible pixels'
    structural=any(t in name.lower() for t in ('cover','box','plate'))
    if structural:
        if e['edge_support']>=.60:return 'PRESENT','Structural boundary supported'
        return 'REVIEW','Weak structural boundary / alignment'
    if e['gradient_p90']<4 and e['texture_std']<5:return 'ABSENT','Expected component region is nearly featureless'
    # Recesses can create a circular rim; require negative local contrast plus weak interior structure.
    if ('bolt' in name.lower() or 'nut' in name.lower()) and e['gradient_p90']<10 and e['contrast']<0 and e['texture_std']<17:
        return 'ABSENT','Low edge energy and recessed/dark appearance'
    if change is not None and change>.12:return 'REVIEW','Appearance differs from optional reference; verify identity/condition'
    if e['edge_support']>=.60 and e['gradient_p90']>=8:return 'PRESENT','Local geometry and edge evidence supported'
    return 'REVIEW','Insufficient or conflicting appearance evidence'

def inspect(cad,real,mask,parts,ref=None):
    f=field(real); rows=[]; regions={}
    diff=None if ref is None else np.max(np.abs(real.astype('int16')-ref.astype('int16')),axis=2)
    # Structural boundary gate: independently observed image edges, not per-fastener alignment.
    support=[]
    for p in parts:
        i=p['StencilValue']; cm,a,total=geometry(mask,i)
        if cm is None: w=h=0; bbox=None
        else: x,y,w,h=cv2.boundingRect(cm.astype('uint8')); bbox=[int(x),int(y),int(w),int(h)]
        if cm is None or a<200 or min(w,h)<8:
            status,reason='NOT_VISIBLE','Insufficient coherent visible pixels'; e={}; change=None
        else:
            e=measure(cm,f); change=None if diff is None else float(np.mean(diff[cm]>18)); status,reason=decision(p['Name'],a,w,h,e,change)
            regions[i]=cm
            if a>50000:support.append(e['edge_support'])
        rows.append({'id':i,'name':p['Name'],'status':status,'reason':reason,'coherent_pixels':a,'total_pixels':total,'bbox':bbox,**{k:round(v,4) for k,v in e.items()},'reference_change':None if change is None else round(change,4)})
    gate=bool(support and max(support)>=.60)
    if not gate:
        for row in rows:
            if row['status']!='NOT_VISIBLE':row['status']='REVIEW';row['reason']='Alignment/structural evidence gate failed'
    return rows,regions,gate

def render(cad,real,rows,regions):
    result=[]
    for src in [cad,real]:
        out=src.copy()
        for row in sorted(rows,key=lambda r:-r['coherent_pixels']):
            i=row['id']; status=row['status']; color=COLORS[status]
            if i not in regions:continue
            cm=regions[i]; out[cm]=(out[cm]*.79+np.array(color)*.21).astype('uint8')
            contours,_=cv2.findContours(cm.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out,contours,-1,color,3)
            if row['coherent_pixels']<50000:
                x,y,w,h=row['bbox']; cv2.putText(out,str(i),(x,max(y-8,18)),cv2.FONT_HERSHEY_SIMPLEX,.75,color,2,cv2.LINE_AA)
        result.append(out)
    return result

def font(size,bold=False):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf','/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf']:
        if Path(p).exists():return ImageFont.truetype(p,size)
    return ImageFont.load_default()

def dashboard(cad,real,rows,regions,gate,title,output):
    W,H=1800,1230; im=Image.new('RGB',(W,H),'#101820'); d=ImageDraw.Draw(im)
    def txt(x,y,s,size=24,fill='#e5edf5',bold=False):d.text((x,y),str(s),font=font(size,bold),fill=fill)
    txt(40,25,'ASSEMBLY INSPECTION',38,bold=True);txt(40,78,title+'  |  CAD-guided component verification',22,'#a5b4c3')
    counts={s:sum(r['status']==s for r in rows) for s in COLORS}
    for j,(s,n) in enumerate(counts.items()):
        x=40+j*430;d.rounded_rectangle((x,125,x+410,218),12,fill='#1c2935');txt(x+18,137,s.replace('_',' '),18,COLORS[s],True);txt(x+18,161,n,36,bold=True)
    pics=render(cad,real,rows,regions)
    # Identical crop of assembly in each panel, with context margin.
    if regions:
        union=np.logical_or.reduce(list(regions.values()));x,y,w,h=cv2.boundingRect(union.astype('uint8'));p=45;x0=max(0,x-p);y0=max(0,y-p);x1=min(cad.shape[1],x+w+p);y1=min(cad.shape[0],y+h+p)
    else:x0=y0=0;x1=cad.shape[1];y1=cad.shape[0]
    for j,pic in enumerate(pics):
        x=40+j*870;txt(x,240,['CAD / EXPECTED','REAL / OBSERVED'][j],23,bold=True)
        tile=Image.fromarray(pic[y0:y1,x0:x1]);tile.thumbnail((850,610));d.rounded_rectangle((x,280,x+850,890),10,fill='#081018');im.paste(tile,(x+(850-tile.width)//2,280+(610-tile.height)//2))
    txt(40,905,'INSPECTION FINDINGS',25,bold=True)
    issues=[r for r in rows if r['status'] in ('ABSENT','REVIEW')]
    if not issues:txt(40,950,'No absence or review findings among inspectable components.',23,'#a5b4c3')
    for j,r in enumerate(issues[:6]):
        x=40+(j%2)*870;y=950+(j//2)*65;txt(x,y,f"#{r['id']:02d}  {r['status']}  |  {r['name'][:48]}",20,COLORS[r['status']],True);txt(x,y+27,r['reason'][:86],17,'#bdc9d5')
    txt(40,1170,f"Structural evidence gate: {'PASS' if gate else 'REVIEW'}   |   Grey/unmarked = not inspectable in this view. Real overlays indicate expected regions, not measured segmentation.",18,'#a5b4c3')
    im.save(output)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('zip');ap.add_argument('--out',default='outputs');ap.add_argument('--reference',action='store_true',help='Use case 1 BG_00 as optional unverified appearance reference');args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.zip) as z:
        prefixes=sorted({n[:-len('FG_00.png')] for n in z.namelist() if n.endswith('FG_00.png')})
        for idx,prefix in enumerate(prefixes,1):
            for path in sorted(n for n in z.namelist() if n.startswith(prefix+'BG_') and n.endswith('.png')):
                if '/' in path[len(prefix):]:continue
                start=time.perf_counter(); photo=path[len(prefix):]; cad,real,mask,parts=load(z,prefix,photo)
                ref=None
                if args.reference and photo!='BG_00.png' and prefix+'BG_00.png' in z.namelist():ref=load(z,prefix,'BG_00.png')[1]
                rows,regions,gate=inspect(cad,real,mask,parts,ref);name=f'case{idx}_{Path(photo).stem}'
                report={'image':path,'reference_used':ref is not None,'structural_gate':gate,'counts':{s:sum(r['status']==s for r in rows) for s in COLORS},'parts':rows}
                (out/(name+'.json')).write_text(json.dumps(report,indent=2));dashboard(cad,real,rows,regions,gate,name,out/(name+'.png'))
                with (out/(name+'.csv')).open('w',newline='') as ff:
                    keys=list(dict.fromkeys(k for r in rows for k in r));wr=csv.DictWriter(ff,keys);wr.writeheader();wr.writerows(rows)
                print(name,report['counts'],[(r['id'],r['status']) for r in rows if r['status'] in ('ABSENT','REVIEW')],round(time.perf_counter()-start,2),'s',flush=True)
if __name__=='__main__':main()

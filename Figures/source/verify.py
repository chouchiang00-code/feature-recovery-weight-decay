"""Check the three vector PDFs, not just the numbers sent to the renderer.
Run with Python -B verify.py path/to/05_Figures path/to/data
"""
from pathlib import Path
import csv,hashlib,json,math,re,sys
from statistics import NormalDist
import pymupdf as fitz
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(d,name):
    with (d/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def center(draw):
    r=draw['rect']
    return (r.x0+r.x1)/2,(r.y0+r.y1)/2
def close(x,y,tol=.025):
    assert abs(x-y)<tol,(x,y)
def text(page):return ' '.join(page.get_text().replace('−','-').split())
def shape(fig,width,height):
    assert len(fig)==1
    p=fig[0]
    close(p.rect.width,width)
    close(p.rect.height,height)
    assert not p.get_images(full=True)
    assert len(p.get_fonts())>0
    for font in p.get_fonts():
        assert font[2]!='Type3' and fig.extract_font(font[0])[-1]
    assert all(p.rect.contains(fitz.Rect(t[:4])) for t in p.get_text('words'))
    for token in ['\ufffd','??','undefined']:
        assert token not in text(p)
def mechanism(page,data):
    s=text(page)
    arrays=load(data,'growth')
    model=json.loads((data/'model.json').read_text())
    f=model['threshold']
    def dy(t,v):return t*v*(model['gain']-t**3)-model['decay']
    close(dy(f,model['cap']),0.,1e-11)
    assert f'{f:.5f}' in s
    assert len(arrays)==504
    xs=sorted(set(float(row['factor']) for row in arrays))
    path=[v['items'] for v in page.get_drawings() if v['type']=='s' and len(v['items'])>400]
    assert len(path)==2
    for lines,rate in zip(path,[model['cap'],model['baseline']]):
        pts=[lines[0][1]]+[q[2] for q in lines]
        assert len(pts)==len(xs)==503
        for v,pt in zip(xs,pts):
            close(pt.x,252+190*v/.15)
            close(pt.y,119-93*(dy(v,rate)+.01)/.025)
    dots=[c for c in page.get_drawings() if c['type']=='fs' and c['rect'].x0>250]
    assert len(dots)==3
    for v,pt in zip([f,.04,.12],dots):
        x,y=center(pt)
        close(x,252+190*v/.15)
        close(y,119-93*(dy(v,model['cap'])+.01)/.025)
    table=load(data,'retention')
    for arm in ['early','late','uniform']:
        rows=sorted((r for r in table if r['schedule']==arm),key=lambda r:float(r['start']))
        assert len(rows)==2 and arm.title()+' '+' '.join(f"{r['retained']} / {r['trials']}" for r in rows) in s
    assert 'Start 0.04 Start 0.12' in s
    print('Fig. 1: 503 unique vertices on each curve, two marked starts, threshold, all six retention counts.')
def calibration(page,data):
    s=text(page)
    pts=page.get_drawings()
    curve,=[v['items'] for v in pts if len(v['items'])==200 and v['type']=='s']
    for item in curve:
        x,y=item[1]
        close(y,102-48*math.exp(-.5*((x-345)/32)**2),.026)
    shaded,=[v['rect'] for v in pts if v['type']=='f' and len(v['items'])>190 and v['rect'].width<200]
    close(NormalDist().cdf((shaded.x1-345)/32),.90,.0002)
    for wrd in page.get_text('words'):
        x0,y0,x1,y1=tuple(wrd[:4])
        if y0<176:assert x1<224 or x0>226, wrd
    bars=[v['rect'] for v in pts if v['type']=='f' and abs(v['rect'].x0-48)<.05 and 235<v['rect'].y0<278]
    assert len(bars)==3
    follow=[v['rect'] for v in pts if v['type']=='f' and 273<v['rect'].x0<275 and 235<v['rect'].y0<278]
    assert len(follow)==3
    for bar,hatch in zip(bars,follow):
        close(hatch.x0,48+268*2705/3205)
        close(hatch.x1,316)
        close(bar.y0,hatch.y0)
        close(bar.y1,hatch.y1)
    for r,bar in zip(load(data,'pulse'),bars):
        n,k,N,steps=map(int,[r['pulse_steps'],r['retained'],r['n'],r['end']])
        p,eta,sigma,t=map(float,[r['p'],r['eta'],r['s_tau'],r['t_star']])
        assert int((t+math.sqrt(eta)*sigma*NormalDist().inv_cdf(p))/eta)==n
        close(bar.width,268*n/steps,.025)
        assert f'{p*100:.0f}% {n:,} {k} / {N} {100*k/N:.2f}%' in s
    assert '2,705' in s and '3,205' in s and '2,027 updates at the cap' in s
    print('Fig. 3: normal curve, 0.90 quantile, decision-tree gutter, three bar lengths, pulse counts, retention rates.')
def networks(page,data):
    s=text(page)
    pts=page.get_drawings()
    dots=[v for v in pts if v['type']=='fs']
    intervals=[v for v in pts if v['type']=='s' and v['rect'].x0>245 and v['rect'].height<.1]
    assert len(intervals)==len(dots)==12
    cells=[v for v in pts if v['type']=='f' and 36.4<v['rect'].width<36.65 and 16.75<v['rect'].height<16.9]
    assert len(cells)==60
    rows=sorted(load(data,'networks'),key=lambda r:(int(r['pre']),r['act']!='tanh',int(r['layers'])))
    assert len(rows)==12
    xmap=lambda v:253.5+134.8*v
    j=0
    light=[]
    for row,(r,mark,ln) in enumerate(zip(rows,dots,intervals)):
        y0=59+(row//6)*176+(row%6+.5)*17.9+(3 if row%6>=3 else 0)
        x,y=center(mark)
        est,lo,hi=map(float,(r['diff'],r['lo'],r['hi']))
        tied=r['equal']=='1'
        close(x,xmap(est))
        close(y,y0)
        close(ln['rect'].x0,xmap(lo))
        close(ln['rect'].x1,xmap(hi))
        close(ln['rect'].y0,y0)
        assert (min(mark['fill'])>.99)==tied
        record=[('tanh' if r['act']=='tanh' else 'ReLU'),r['layers']]
        for col,name in enumerate(('early','late','uniform','weaker','base')):
            val=float(r[name])
            record.append(f'{100*val:.2f}' if val not in [0,1] else str(int(100*val)))
            close(center(cells[row*5+col])[1],y0)
            light.append((val,sum(cells[row*5+col]['fill'])))
        record.append(f'{100*est:+.2f}' if est else '0.00')
        record.append('All pairs tied' if tied else f'[{100*lo:.2f}, {100*hi:.2f}]')
        j=s.index(' '.join(record),j)+1
    light.sort()
    assert all(b[1]<=a[1]+1.e-6 for a,b in zip(light,light[1:]))
    assert s.count('All pairs tied')==3
    print('Fig. 8: 60 cell labels and ordered fills, 12 aligned point estimates with intervals, three sets of paired ties.')
def verify(folder,data):
    ref=HERE/'data'
    for name in ('growth.csv','retention.csv','pulse.csv','networks.csv','model.json'):
        assert sha(ref/name)==sha(data/name),name
    for n,height,test in [(1,269,mechanism),(3,307,calibration),(8,351,networks)]:
        with fitz.open(folder/f'Fig{n}.pdf') as pdf:
            shape(pdf,456,height)
            test(pdf[0],data)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python with assertions enabled.')
    verify(Path(sys.argv[1]),Path(sys.argv[2]))

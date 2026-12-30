# Historical v1.0.0 layout only. For the current drawing use Figures/source/pulse.py.
"""Measure actual label boxes in a temporary XeLaTeX build and test the geometry.
No labels, markers or boxes are added to the published artwork.
"""
from pathlib import Path
import json, sys, re, hashlib, subprocess, tempfile, shutil
from layout_flow import build, WIDTH, HEIGHT
from typeset import compile_one
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def measured(src,lang='en'):
    master=src.with_suffix('.pdf')
    data=src.read_text('utf-8-sig')
    keys=[v for v in build(lang).items if v['kind']=='text']
    count=0
    with tempfile.TemporaryDirectory(prefix="pulse_boxes_") as tmp:
        dest=Path(tmp)/'checking.tex'
        lines=[]
        for line in data.splitlines():
            lines.append(line)
            if line.startswith(r'\usepackage{tikz}'):lines.append(r'\usetikzlibrary{calc}')
            if not line.startswith(r'\node['):continue
            ident=f'text{count}'
            lines[-1]=line.replace('] at (','] ('+ident+') at (',1)
            lines.append(r'\path let \p1=('+ident+r'.south west), \p2=('+ident+r'.north east) in \pgfextra{\typeout{BOX'+str(count)+r'=\x1,\y1,\x2,\y2}};')
            count+=1
        assert len(keys)==count
        dest.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
        compile_one(dest)
        if shutil.which('pdftoppm') and master.is_file():
            def raster(f):return subprocess.check_output(['pdftoppm','-singlefile','-r','200',str(f)])
            assert raster(master)==raster(dest.with_suffix('.pdf')), 'Unexpected drawing difference in measurement build'
        values=dest.with_suffix('.log').read_text('utf-8',errors='ignore')
        boxes=[]
        for i,p in enumerate(keys):
            occ=re.findall(r'\bBOX'+str(i)+r'=([-0-9.,pt]+)',values)
            assert len(occ)==1,(i,occ)
            x,y1,X,y0=[float(s.replace('pt',''))*72/72.27 for s in occ[0].split(',')]
            y,Y=-y0,-y1
            boxes.append(dict(index=i,text=p['text'],box=[round(v,4) for v in (x,y,X,Y)]))
    return dict(source_sha256=sha(src),master_sha256=sha(master),width=WIDTH,height=HEIGHT,unit='bp',boxes=boxes)
def test(report,lang='en'):
    assert report['width']==WIDTH and report['height']==HEIGHT and report['unit']=='bp'
    items=[v for v in build(lang).items if v['kind']=='text']
    assert [v['text'] for v in items]==[e['text'] for e in report['boxes']]
    spill=[];pairs=[]
    for j,r in enumerate(report['boxes']):
        x,y,X,Y=r['box']
        assert X>x and Y>y
        if min(x,y,WIDTH-X,HEIGHT-Y)<-.01:spill.append(r)
        for e in report['boxes'][:j]:
            u,v,U,V=e['box']
            dx=min(X,U)-max(x,u);dy=min(Y,V)-max(y,v)
            if dx>.01 and dy>.01:pairs.append([r['text'],e['text'],dx,dy])
    print(lang,len(items),'labels. Outside page:',spill,'Overlaps:',pairs)
    assert not spill and not pairs
    return dict(text_elements=len(items),min_text_pt=min(a['fs'] for a in items),width_mm=round(WIDTH*25.4/72,3),
                height_mm=round(HEIGHT*25.4/72,3),spill=spill,check_text_pairs=pairs)
if __name__=='__main__':
    src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path('PulseFlow.tex').resolve()
    language='zh' if '_zh' in src.stem else 'en'
    report=measured(src,language)
    test(report,language)
    src.with_suffix('.boxes.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')

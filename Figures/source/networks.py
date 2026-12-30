"""Figure 8. Two value matrices, each row-aligned to its own paired estimate."""
from layout import *
COLS=('early','late','uniform','weaker','base')
NAMES=('Early','Late','Uniform','Reduced\ndecay','No\nchange')
CM=LinearSegmentedColormap.from_list('rate',[(0,'#f3f6f7'),(.28,'#b4d9e7'),(.51,'#75b6d2'),(.75,'#357fa7'),(1,'#11527f')],N=1024)
def color(v):return to_hex(CM(float(v)))
def percent(x): return f'{100*x:.2f}' if x not in (0,1) else str(int(100*x))
def sign(x,plus=True):
    s=f'{100*x:+.2f}' if plus and x else f'{100*x:.2f}'
    return s.replace('-','−')
def from_tables(tables):
    """Keep one numeric row per setting, aligned with the manuscript columns."""
    def rows(name):
        with (tables/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def key(r):return (int(r['pre']), r['activation'], int(r['hidden']))
    tab={}
    for r in rows('E2_contrasts.csv'):
        if r['left']!='early' or r['right']!='uniform' or r['measure']!='value90':continue
        k=key(r)
        assert k not in tab and int(r['n'])==256
        tab[k]=dict(diff=r['mean'],lo=r['low'],hi=r['high'],equal=r['degenerate'])
    for r in rows('E2_pooled.csv'):
        row=tab[key(r)]
        assert r['arm'] not in row and int(r['n'])==256
        row[r['arm']]=r['value90_mean']
    for v in tab.values():
        assert all(0<=float(v[a])<=1 for a in COLS)
        assert abs(float(v['early'])-float(v['uniform'])-float(v['diff']))<1e-12
    return tab

def draw(output,tables=None):
    tab=(from_tables(tables) if tables else
         {(int(r['pre']),r['act'],int(r['layers'])):r for r in read('networks')})
    assert len(tab)==12
    P=Plate('Fig8',351,'Recovery across activation functions, network depths and durations of prior training')
    # The columns share their physical locations in both blocks.
    x0=44.7
    cell=37.7
    xc=np.array([x0+cell*(i+.5)+(3.5 if i>=3 else 0) for i in range(5)])
    matend=xc[-1]+cell/2
    def xpos(v):return 253.5+v*1.348
    # All contrasts, including extremely small negative ones, have the same scale.
    for block,pre in enumerate((5000,15000)):
        y=block*176
        P.heading(2,y+9,'ab'[block],f'{pre:,} updates before the change')
        P.right(333,y+9,'Mean fraction of checks passed',MUTED,9.0)
        P.right(354,y+9,'0%',INK,8.65)
        for j in range(40):
            P.block(360+1.57*j,y+5.5,1.57 if j==39 else 1.94,7,color(j/39))
        P.block(360,y+5.5,62.8,7,'none',EDGE,.44)
        P.right(454,y+9,'100%',INK,8.65)
        P.center(349,y+26,'Early minus uniform (percentage points)',MUTED,8.75,True)
        P.line(243,y+33,454.5,y+33,EDGE,.64)
        P.center((xc[0]+xc[2])/2,y+26,'Equal-cost exploration',MUTED,8.75,True)
        P.center((xc[3]+xc[4])/2,y+26,'Controls',MUTED,8.75,True)
        P.line(x0+.5,y+33,xc[2]+cell/2-.5,y+33,EDGE,.64)
        P.line(xc[3]-cell/2+.5,y+33,matend-.5,y+33,EDGE,.64)
        P.center(22,y+46,'Network',INK,8.55,True)
        for xx,caption in zip(xc,NAMES):
            P.center(xx,y+46,caption,INK,8.55,True)
        P.center(364,y+46,'Diff.',INK,8.7,True)
        P.center(419.7,y+46,'95% CI',INK,8.7,True)
        top=y+59
        h=17.9
        gap=3.0
        base=top+6*h+gap
        P.line(243,y+58,454.5,y+58,PALE,.65)
        for v in (0,20,40,60):
            x=xpos(v)
            P.center(x,y+46,str(v),MUTED,8.55)
            P.line(x,y+58,x,base,EDGE if not v else PALE,.85 if not v else .54,(0,(2.25,1.9)) if not v else '-')
        P.line(2,top+3*h+gap/2,454.5,top+3*h+gap/2,PALE,.67)
        for i,(act,dep) in enumerate([(a,d) for a in ('tanh','relu') for d in range(1,4)]):
            r=tab[pre,act,dep]
            cy=top+h*(i+.5)+(gap if i>=3 else 0)
            P.txt(3.2,cy,('tanh' if act=='tanh' else 'ReLU')+f' {dep}',INK,9.15)
            for x,col in zip(xc,COLS):
                v=float(r[col])
                assert 0<=v<=1
                bg=color(v)
                fg=WHITE if contrast(WHITE,bg)>contrast(INK,bg) else INK
                P.block(x-cell/2+.58,cy-h/2+.54,cell-1.16,h-1.08,bg)
                P.center(x,cy,percent(v),fg,8.92,bg=bg)
            d,l,u=[float(r[k]) for k in ('diff','lo','hi')]
            eq=int(r['equal'])
            assert -.04<=l<=d<=u<=.70
            assert not eq or d==l==u==0
            dx=xpos(100*d)
            co=BLUE if act=='tanh' else LAV
            P.line(xpos(100*l),cy,xpos(100*u),cy,co,1.55)
            P.dot(dx,cy,WHITE if eq else co,'o' if act=='tanh' else '^',4.85 if act=='tanh' else 5.35,co,1.05)
            P.right(381,cy,sign(d),INK,8.88,True)
            interval='All pairs tied' if eq else f'[{sign(l,False)}, {sign(u,False)}]'
            P.center(419.8,cy,interval,MUTED if eq else INK,8.54)
    P.line(1.5,174.3,454.5,174.3,PALE,.85)
    return P.save(output)
def study(study_root):
    """Regenerate the plot from a new study, never from a cached projection."""
    import tempfile,subprocess,shutil
    target=study_root/'artwork'
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='network-figure-') as work:
        wd=Path(work)
        with mpl.rc_context(STYLE):
            if draw(wd,study_root/'tables'):
                raise RuntimeError('Text layout check failed')
        if not shutil.which('pdftoppm'):
            raise RuntimeError('The 600 dpi PNG preview requires Poppler pdftoppm on PATH.')
        subprocess.run(['pdftoppm','-singlefile','-png','-r','600',str(wd/'Fig8.pdf'),str(wd/'Fig8')],check=True)
        for name in ['Fig8.pdf','Fig8.png']:shutil.copyfile(wd/name,target/name)
    meta=dict(name='Fig8',summary='Mean fractions of checks passed and paired early-minus-uniform contrasts',
              width_pt=456,height_pt=351,font=FONT,matplotlib=mpl.__version__,
              source_files={p:digest(study_root/p) for p in ['tables/E2_pooled.csv','tables/E2_contrasts.csv']})
    (target/'Fig8.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')

if __name__=='__main__':
    import sys
    if sys.argv[1]=='--study':
        study(Path(sys.argv[2]).resolve())
    else:
        with mpl.rc_context(STYLE):
            if draw(Path(sys.argv[1])):raise RuntimeError('Check text layout')

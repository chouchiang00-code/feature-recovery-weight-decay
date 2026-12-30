"""Check the current Fig. 3, rebuild it with --typeset, or export a Fig. 1/3 master."""
from pathlib import Path
import csv,sys,os,json,math,tempfile,shutil,argparse,subprocess,hashlib
BASE=Path(__file__).resolve().parents[2]
FLOW=BASE/'figures/flow'
DATA=BASE/'paper_v1/data/closed_loop'
MASTER=BASE.parent/'Figures'
SRC=MASTER/'source'
sys.path.insert(0,str(FLOW))
from check_flow import solve
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def file_json(p):return json.loads(p.read_text(encoding='utf8'))
def check(n):
    stem={1:'Threshold',3:'PulseFlow'}[n]
    canvas=BASE/f'figures/review/checks/{stem}_canvas.json'
    md=file_json(canvas)
    pdf=BASE/md['source']
    assert sha(pdf)==md['source_sha256']==sha(MASTER/f'Fig{n}.pdf')
    for name,h in md['inputs_sha256'].items():assert sha(BASE/name)==h,name
    for name,v in md['value_files'].items():assert sha(BASE/name)==v['sha256'],name
    if n==3:
        records=solve(DATA)
        with (FLOW/'pulse_values.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(records)==3
        for row,a in zip(rows,records):
            assert set(row)==set(a)
            for k,v in a.items():assert math.isclose(float(row[k]),v,rel_tol=1e-11,abs_tol=1e-11),(k,v)
        assert sha(FLOW/'PulseFlow.tex')==sha(SRC/'pulse.tex')
        assert sha(FLOW/'pulse_data.tex')==sha(SRC/'pulse_data.tex')
        assert sha(FLOW/'PulseFlow.svg')==sha(MASTER/'Fig3.svg')
        m=file_json(FLOW/'PulseFlow.boxes.json')
        assert m['source_sha256']==sha(FLOW/'PulseFlow.tex') and m['master_sha256']==sha(pdf)
    return md
def verify():
    """No TeX needed. Compare the covariance, saved histories and rendering inputs."""
    return check(3)
def export(n,where,dpi=600):
    where=Path(where).resolve()
    if where in [FLOW,MASTER,BASE/'figures/final',SRC]:raise ValueError('Use an independent output directory.')
    where.mkdir(exist_ok=True,parents=True)
    md=check(n)
    if n==3:
        for suffix in ['.pdf','.svg']:shutil.copyfile(MASTER/('Fig3'+suffix),where/('Fig3'+suffix))
        shutil.copyfile(SRC/'pulse.tex',where/'Fig3.tex')
        shutil.copyfile(SRC/'pulse_data.tex',where/'pulse_data.tex')
    else:
        subprocess.run([sys.executable,'-B',str(SRC/'mechanism.py'),str(where)],cwd=SRC,check=True)
    if dpi:subprocess.run(['pdftoppm','-singlefile','-png','-r',str(dpi),str(where/f'Fig{n}.pdf'),str(where/f'Fig{n}')],check=True)
    (where/f'Fig{n}.json').write_text(json.dumps(md,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
def draw_plate(n):
    if os.environ.get('ARTICLE_EXPORT'):
        export(n,os.environ['ARTICLE_EXPORT'],int(os.environ.get('ARTICLE_DPI','600')))
    elif n==1:
        with tempfile.TemporaryDirectory() as tmp:export(n,tmp,0)
    else:verify()
    print('Checked Fig.'+str(n)+' against the v1.1.0 materials.')
def draw():draw_plate(3)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--typeset',type=Path,help='Compile and verify a new PDF in a separate directory.')
    q=parser.parse_args()
    draw()
    if q.typeset:
        d=q.typeset.resolve()
        if d.exists():parser.error('Use an unused directory.')
        subprocess.run([sys.executable,'-B',str(SRC/'pulse.py'),str(d)],check=True)
        shutil.copyfile(SRC/'pulse.tex',d/'pulse.tex')
        sys.path.insert(0,str(SRC))
        from verify import calibration
        import pymupdf as mp
        with mp.open(d/'Fig3.pdf') as fig:calibration(fig[0],SRC/'data')
        print('Byte-identical to Fig3.pdf:',sha(d/'Fig3.pdf')==sha(MASTER/'Fig3.pdf'))

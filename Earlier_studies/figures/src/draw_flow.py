"""Rebuild the data and check every label of the worked example in Figure 3.
Run python figures/src/draw_flow.py --typeset OUTPUT to also compile a fresh PDF.
The default needs no TeX installation and checks against the measured master.
"""
from pathlib import Path
import csv, sys, os, json, tempfile, shutil, math, subprocess, argparse
BASE=Path(__file__).resolve().parents[2]
FLOW=BASE/'figures/flow'
DATA=BASE/'paper_v1/data/closed_loop'
PDF=BASE/'figures/final/PulseFlow.pdf'
TABLE=BASE/'figures/data/Fig3_pulse.csv'
META=BASE/'figures/review/checks/PulseFlow_canvas.json'
sys.path.insert(0,str(FLOW))
from check_flow import solve
from typeset import prepare,compile_one
from measure_flow import sha,test,measured
from editable import svg
from layout_flow import build
def rel(x):return x.relative_to(BASE).as_posix()
def read(x):return x.read_text(encoding='utf-8-sig')
def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
def verify():
    ref=solve(DATA)
    with (FLOW/'pulse_values.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(ref)==3
    for row,a in zip(rows,ref):
        assert set(row)==set(a)
        for key,v in a.items():
            assert math.isclose(float(row[key]),v,rel_tol=1.e-11,abs_tol=1.e-11),(key,v,row[key])
    report=json.loads(read(FLOW/'PulseFlow.boxes.json'))
    assert report['source_sha256']==sha(FLOW/'PulseFlow.tex')
    assert report['master_sha256']==sha(PDF)
    with tempfile.TemporaryDirectory(prefix='pulse_tex_') as temp:
        tf=prepare('en',Path(temp))
        assert read(tf)==read(FLOW/'PulseFlow.tex')
        assert svg(build('en'),'en')==read(FLOW/'PulseFlow.svg')
    # The last three bars share one origin, deadline and end. Recover each
    # step count from actual vector geometry rather than from the text labels.
    shapes=build('en').items
    intervals=[e for e in shapes if e['kind']=='rect' and e['group']=='c' and e['y']>230]
    assert len(intervals)==9
    for j,r in enumerate(ref):
        cap,base,obs=intervals[3*j:3*j+3]
        total=obs['x']+obs['w']-cap['x']
        steps=lambda dx:dx*r['end']/total
        assert abs(steps(cap['w'])-r['pulse_steps'])<1e-8
        assert abs(steps(obs['w'])-r['follow_steps'])<1e-8
        assert abs(steps(base['w']+cap['w'])-r['deadline'])<1e-8
        assert abs(cap['x']+cap['w']-base['x'])<1e-9 and abs(base['x']+base['w']-obs['x'])<1e-9
    return test(report,'en')
def draw():
    checks=verify()
    TABLE.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(FLOW/'pulse_values.csv',TABLE)
    sources=[DATA/('frontier_'+n) for n in ('protocol.json','runs.csv','summary.csv')]
    sources.extend(FLOW/s for s in ['PulseFlow.tex','PulseFlow.boxes.json','PulseFlow.svg','pulse_values.csv'])
    metadata=dict(article='Fig3',figure='Choosing a pulse for a target retention probability',
        description='Two equal factors. The 90 percent target requires 2,027 updates at the cap. Both decisions remained correct for 684 of 768 paired runs at all 501 assessed states.',
        source=rel(PDF),source_sha256=sha(PDF),font='Arial and Latin Modern',renderer='XeLaTeX and TikZ',
        inputs_sha256={rel(p):sha(p) for p in sources},value_files={rel(TABLE):dict(rows=3,sha256=sha(TABLE))},**checks)
    write(META,metadata)
    if os.environ.get('ARTICLE_EXPORT'):
        dest=Path(os.environ['ARTICLE_EXPORT']);dest.mkdir(parents=True,exist_ok=True)
        for src in [PDF,FLOW/'PulseFlow.svg',FLOW/'PulseFlow.tex',META]:
            shutil.copyfile(src,dest/('Fig3'+src.suffix))
        if not shutil.which('pdftoppm'):
            raise RuntimeError('PNG export for Fig3 requires Poppler pdftoppm on PATH. The vector files are ready.')
        subprocess.run(['pdftoppm','-singlefile','-r',os.environ.get('ARTICLE_DPI','600'),'-png',str(PDF),str(dest/'Fig3')],check=True)
    print('Fig3 verified the ODE, paired counts, bar endpoints, XeLaTeX boxes and master PDF.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--typeset',type=Path,help='Process the verified input again with XeLaTeX and measure the output.')
    opt=parser.parse_args()
    draw()
    if opt.typeset:
        d=opt.typeset.resolve()
        assert d not in [FLOW,PDF.parent], 'Use an independent directory for comparison'
        d.mkdir(parents=True,exist_ok=True)
        tf=prepare('en',d)
        compile_one(tf)
        report=measured(tf)
        test(report)
        write(tf.with_suffix('.boxes.json'),report)
        if shutil.which('pdftoppm'):
            def pixel_hash(file):
                import hashlib
                return hashlib.sha256(subprocess.check_output(['pdftoppm','-singlefile','-r','300',str(file)])).hexdigest()
            print('Identical to the archived PDF when rendered at 300 dpi:',pixel_hash(tf.with_suffix('.pdf'))==pixel_hash(PDF))

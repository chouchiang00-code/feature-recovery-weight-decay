"""Figure 3. Build the timing-density inset and bars from the matched pulse table."""
from pathlib import Path
import math, shutil, os, subprocess, sys, csv
from statistics import NormalDist
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent
def make_data():
    with (HERE/'data/pulse.csv').open(encoding='utf-8',newline='') as f:
        data=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert [r['p'] for r in data]==[.1,.5,.9]
    r=data[-1]
    shift=math.sqrt(r['eta'])*r['s_tau']*NormalDist().inv_cdf(r['p'])
    assert abs(shift-r['correction'])<1e-11
    z90=NormalDist().inv_cdf(r['p'])
    qx=345+32*z90
    assert int(r['pulse_steps'])==math.floor((r['t_star']+shift)/r['eta'])
    def curve(end):
        return '--'.join(f'({345+32*t:.5f},{102-48*math.exp(-t*t/2):.5f})' for t in (-3.375+j*(end+3.375)/200 for j in range(201)))
    def step(t):return 48+268*t/r['end']
    def fmt(t):return '{'+f'{int(t):,}'+'}'
    fields={'stepSize':f"{r['eta']:.2f}",'contact':f"{r['t_star']:.5f}",'timeScale':f"{r['s_tau']:.4f}",'shift':f"{shift:.5f}",
        'adjusted':f"{r['adjusted_time']:.5f}",'pulseN':fmt(r['pulse_steps']),'pairedN':int(r['n']),'deadline':fmt(r['deadline']),
        'deadX':f"{step(r['deadline']):.5f}",'qX':f'{qx:.6f}','fullcurve':curve(3.375),'targetcurve':curve(z90)}
    ticks=[0,1000,2000,r['deadline'],r['end']]
    fields['ticks']=','.join(f'{step(t):.5f}/'+fmt(t) for t in ticks)
    rows=[]
    for i,v in enumerate(data):
        assert all(v[k]==r[k] for k in ('n','deadline','follow_steps','end','eta','t_star','s_tau'))
        rows.append(f"{round(v['p']*100)}/{fmt(v['pulse_steps'])}/{step(v['pulse_steps']):.5f}/{int(v['retained'])}/{v['retained_percent']:.2f}/{245+i*16.6:.2f}")
    fields['scheduleRows']=','.join(rows)
    return ''.join('\\def\\'+k+'{'+str(v)+'}\n' for k,v in fields.items())
def draw(output):
    output.mkdir(exist_ok=True,parents=True)
    data=make_data()
    (output/'pulse_data.tex').write_text(data,encoding='utf8',newline='\n')
    with TemporaryDirectory(prefix='pulse-tikz-') as folder:
        wd=Path(folder)
        shutil.copyfile(HERE/'pulse.tex',wd/'pulse.tex')
        shutil.copyfile(output/'pulse_data.tex',wd/'pulse_data.tex')
        env=dict(os.environ,SOURCE_DATE_EPOCH='1798502400',FORCE_SOURCE_DATE='1')
        cmd=['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','pulse.tex']
        if 'miktex' in str(shutil.which('xelatex')).lower():cmd.insert(1,'--disable-installer')
        p=subprocess.run(cmd,cwd=wd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        msg=p.stdout.decode('utf8','replace')
        if p.returncode or any(s in msg for s in ('Missing character:','Overfull','Underfull','LaTeX Font Warning:')):
            print(msg[-1680:])
            raise RuntimeError('Review XeLaTeX messages for the figure before continuing.')
        shutil.copyfile(wd/'pulse.pdf',output/'Fig3.pdf')
    subprocess.run(['pdftocairo','-svg',str(output/'Fig3.pdf'),str(output/'Fig3.svg')],check=True)
    import re
    svg=output/'Fig3.svg'
    body=svg.read_text(encoding='utf-8')
    start=body.index('<svg ')
    end=body.index('>',start)
    tag=re.sub(r'(width|height)="(\d+(?:\.\d+)?)"',r'\1="\2pt"',body[start:end])
    body=body[:start]+tag+body[end:]
    if '<title>' not in body:body=body.replace('<defs>','<title>Pulse calibration and observed retention at three targets</title>\n<defs>',1)
    svg.write_text(body,encoding='utf-8',newline='\n')
    print('Fig3  three targets   XeLaTeX, text and vector paths')
if __name__=='__main__':draw(Path(sys.argv[1]).resolve())

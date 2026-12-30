# Historical v1.0.0 layout only. For the current drawing use Figures/source/pulse.py.
"""Emit standalone XeLaTeX/TikZ and compile the English or Chinese plate."""
from pathlib import Path
from layout_flow import *
import sys,subprocess,re,os
from concurrent.futures import ThreadPoolExecutor
def fmt(n):return f'{n:.6f}'.rstrip('0').rstrip('.')
def coord(x,y):return f'({fmt(x)},{fmt(y)})'
def esc(s):
    return s.replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
def prepare(code,out):
    f=build(code)
    colors=set(k for v in f.items for k in (v.get('stroke'),v.get('fill'),v.get('c')) if k)
    a=[r'\documentclass[tikz,border=0pt]{standalone}',r'\usepackage{lmodern,amsmath,amssymb,fontspec}',
       r'\usepackage{tikz}',r'\setsansfont{Arial}']
    if code=='zh':a.append(r'\newfontfamily\han{Microsoft YaHei}')
    a+=['\\definecolor{c'+s+'}{HTML}{'+s+'}' for s in sorted(colors)]
    a+=[r'\begin{document}',r'\begin{tikzpicture}[x=1bp,y=-1bp,inner sep=0pt,outer sep=0pt,line join=miter,line cap=butt]',
       r'\path[use as bounding box] (0,0) rectangle '+coord(WIDTH,HEIGHT)+';']
    section=''
    for i,p in enumerate(f.items):
        k=p['kind']
        if p['group']!=section:section=p['group'];a.append('% Panel '+section)
        col=lambda role:'c'+p[role] if p.get(role) else 'none'
        if k=='text':
            size=fmt(p['fs']);font=r'\han' if code=='zh' and re.search('[\u3400-\u9fff]',p['text']) else r'\sffamily'
            font+=r'\bfseries' if p['b'] else ''
            font+=r'\fontsize{'+size+'bp}{'+size+r'bp}\selectfont'
            s=p.get('tex') or esc(p['text'])
            anchor=dict(C='center',L='west',R='east')[p['a']]
            a+=[r'\node[anchor='+anchor+',text='+col('c')+',font={'+font+'}] at '+coord(p['x'],p['y'])+' {'+s+'};']
        else:
            args='draw='+col('stroke')+',fill='+col('fill')+',line width='+fmt(p['lw'])+'bp'
            if k=='rect':g=coord(p['x'],p['y'])+' rectangle '+coord(p['x']+p['w'],p['y']+p['h'])
            elif k in ('line','poly'):g=' -- '.join(coord(*t) for t in p['points'])+(' -- cycle' if k=='poly' else '')
            elif k=='circle':g=coord(p['x'],p['y'])+' circle [radius='+fmt(p['r'])+'bp]'
            a+=[r'\path['+args+'] '+g+';']
    a+=[r'\end{tikzpicture}',r'\end{document}']
    file=out/('PulseFlow'+('_zh' if code=='zh' else '')+'.tex')
    file.write_text('\n'.join(a)+'\n',encoding='utf-8',newline='\n')
    return file
def compile_one(file):
    cmd=['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error',file.name]
    r=subprocess.run(cmd,cwd=file.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env={**os.environ,'SOURCE_DATE_EPOCH':'1798416000'})
    log=r.stdout.decode('utf-8','replace')
    if r.returncode:print(log[-1000:]);r.check_returncode()
    flags=[s for s in log.splitlines() if any(k in s for k in ['Missing character','Overfull','Warning','LaTeX Error'])]
    print(file.name,flags[:6],flush=True)
    assert not any('Missing character' in v for v in flags)
if __name__=='__main__':
    out=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();out.mkdir(exist_ok=True,parents=True)
    files=[prepare(s,out) for s in ['en','zh']]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(compile_one,files))

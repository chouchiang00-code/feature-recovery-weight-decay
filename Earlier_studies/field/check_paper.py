"""Recompute six tables from run-level data, optionally compare with the revised TeX files."""
from pathlib import Path
import sys,re,math
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent/'results'
def data(name):return pd.read_csv(D/f'{name}.csv',keep_default_na=False,na_values=[''])
j=data('jester_runs')
d=data('digits_runs')
u=data('unknown_runs')
f=data('digits_followup')
a=pd.read_csv(D.parents[1]/'checks'/'checkpoint_pairs.csv')
a['F']=1.-a.bad_steps/5001.
modes=['fixed','shuffle','second']
def mean(v):return float(v.mean())
def percent(v):return round(100*mean(v),2)
def rating(v):return round(mean(v),3)
def se(v,k):return round(float(v.std(ddof=1)/math.sqrt(len(v))),k)
def subset(arm,mode):return j[(j.arm==arm)&(j['mode']==mode)]
def mask(frame,k):return frame[frame.arm==k]
def compute():
    out={}
    drows=[]
    for k in ['base','early','late','uniform','off','monitor','pause','release','both']:
        v=mask(d,k)
        drows.append([percent(v.fraction),se(v.fraction*100,2),v.all_states.sum(),
                     v['last'].sum(),round(mean(v.total))])
    out['digits']=drows
    jrows=[]
    for k in ['base','early','uniform','monitor','pause','release','both','lower','off','random','linucb']:
        row=[]
        for mode in modes[:2]:
            scores=subset(k,mode)['mean']
            row.extend([rating(scores),se(scores,3)])
        if k not in ['random','linucb']:row.append(round(mean(subset(k,'fixed').extra_eps),1))
        jrows.append(row)
    out['jester']=jrows
    out['fractions']=[]
    for env in ('bit','majority','parity','digits','branch'):
        v=a[a.env==env]
        out['fractions'].append([len(mask(v,'early'))]+[percent(mask(v,k).F) for k in ('early','late','uniform','no_decay')])
    out['hidden']=[]
    for k in ('base','release','early','uniform','swapped','error','known'):
        v=mask(u,k)
        out['hidden'].append([round(mean(v.cost),4),percent(v.fraction),percent(v.strict),round(mean(v.reward))])
    out['extraDigits']=[]
    for k in ('base','monitor','release','lower','off','uniform','both','early_low','uniform_low'):
        v=mask(f,k)
        out['extraDigits'].append([percent(v[v.split==z].fraction) for z in ('ordered','reversed')])
    out['thresholds']=[]
    for k in ('monitor80','monitor','monitor98','swapped','base','release','off','linucb','best_fixed'):
        row=[]
        for mode in modes:
            if k=='best_fixed':row.append(rating(subset('base',mode).best_fixed))
            else:
                v=subset(k,mode)
                row.append(rating(v['mean']))
                if k.startswith('monitor'):row.append(int(sum(v.first_alarm>=0)))
        out['thresholds'].append(row)
    return out

def validate(text):
    mismatch=[]
    count=0
    for key,expected in compute().items():
        tab=text.split(r'\label{tab:'+key+'}')[1].split(r'\bottomrule')[0].split(r'\midrule',1)[1]
        rows=[t.strip() for t in tab.splitlines() if '&' in t]
        assert len(rows)==len(expected),(key,len(rows),len(expected))
        for i,(line,values) in enumerate(zip(rows,expected)):
            nums=[float(x) for x in re.findall(r'(?<!-)-?(?:\d+(?:\.\d+)?|\.\d+)',line.split('&',1)[1].replace(',',''))]
            if nums!=values:mismatch.append((key,i+1,line,values))
            count+=len(values)
        print('Checked',key,len(rows),'rows')
    if mismatch:
        for r in mismatch:print('MISMATCH',*r)
        raise ValueError('Numerical cells differ from the run-level records.')
    print('PASS all',count,'numeric entries in 6 tables')
if __name__=='__main__':
    if len(sys.argv)==3:
        validate('\n'.join(Path(k).read_text(encoding='utf8') for k in sys.argv[1:]))
    else:
        for key,rows in compute().items():
            print(key)
            for row in rows:print(*row)


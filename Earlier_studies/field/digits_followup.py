"""Fresh post-analysis replications, with new streams and reversed classes."""
import digits
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import argparse
ARMS='base monitor release lower off uniform both early_low uniform_low'.split()
OUT=digits.DIR/'follow'
def summarize():
    rows=[]
    for b in (2,3):
        for arm in ARMS:
            with np.load(OUT/f'{b}_{arm}.npz') as d:
                for run in range(digits.N):
                    ok=d['ok'][:,run]
                    rows.append(dict(split='ordered' if b==2 else 'reversed',run=run,arm=arm,
                           fraction=ok.mean(),strict=int(ok.all()),last=int(ok[-1]),
                           reward=d['cum'][run],extra=d['extra'][run],alarm=d['start'][run],
                           half_gap=d['traces'][-1,1,run]))
    df=pd.DataFrame(rows)
    dest=digits.DIR/'results';dest.mkdir(exist_ok=True)
    df.to_csv(dest/'digits_followup.csv',index=False,float_format='%.12g')
    print(df.groupby(['split','arm'])[['fraction','strict','reward','alarm']].mean().round(5))
    for split,g in df.groupby('split'):
        w=g.pivot(index='run',columns='arm',values='fraction')
        for a in ['early_low','uniform_low','off','uniform']:
            diff=w.both-w[a]
            print(split,'both -',a,diff.mean(),diff.sem())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--summary-only',action='store_true')
    o=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not o.summary_only:
        with ProcessPoolExecutor(o.workers) as ex:
            list(ex.map(digits.sim,[(i,k) for k in ARMS for i in (2,3)]))
    summarize()

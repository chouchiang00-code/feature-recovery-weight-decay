"""Common controls and output routines. Use an isolated Python environment."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib, json, platform
import numpy as np
import numba as nb
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
TAB=ROOT/'tables'
for directory in (TAB,RAW):
    directory.mkdir(exist_ok=True)
nb.set_num_threads(min(int(os.getenv("STUDY_THREADS","10")),nb.config.NUMBA_NUM_THREADS))
ETA=0.01
LO=1/160
HI=0.10
GAP=HI-LO
M=-0.65
G=1.5
SIG=0.50
FOLLOW=5000
NAMES=['base','early','late','uniform','weaker']

def table(rows,file,cols=None):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=cols)
    out=Path(file)
    opts=dict(index=False,encoding='utf-8',lineterminator='\n',float_format='%.15g')
    if out.suffix=='.gz':
        opts.update(compression={'method':'gzip','mtime':0,'compresslevel':4})
    df.to_csv(out,**opts)
    return df

def meta(path,**k):
    data=dict(python=platform.python_version(),numpy=np.__version__,numba=nb.__version__,pandas=pd.__version__,**k)
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

@nb.njit(cache=True)
def ipow(s,d):
    v=1.
    for _ in range(d):
        v*=s
    return v

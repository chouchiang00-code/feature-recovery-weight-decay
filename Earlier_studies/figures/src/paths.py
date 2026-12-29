"""Source and output trees are deliberately separate."""
import hashlib
import json
import os
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT
P=SOURCE/'paper_v1'
DATA=P/'data'
TEX=SOURCE/'springer_ml'
OUT=Path(os.environ.get('PAPER_OUTPUT',ROOT)).resolve()
VALID=Path(os.environ.get('PAPER_VALIDATION',ROOT/'validation')).resolve()
REPLAY=VALID/'replay'
NEW=VALID/'additional'
FIG=OUT/'figures'
DER=FIG/'derived'
REVIEW=FIG/'review'
FINAL=FIG/'final'
CHINESE=FIG/'final_zh'
MAIN=DATA/'closed_loop'
ZH=OUT/'manuscript/zh'
SUPP=FIG/'supplement'
MAN=OUT/'manuscript'
CHECK=REVIEW/'checks'
VIEWS=REVIEW/'new_controls'
for d in [FIG,DER,REVIEW,FINAL,CHINESE,SUPP,MAN,CHECK,VIEWS]:
    d.mkdir(exist_ok=True,parents=True)

def get(path):
    return pd.read_csv(path, float_precision='round_trip')

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_frame(df,name):
    df.to_csv(DER/name,index=False,lineterminator='\n')

def relative(path):
    path=path.resolve()
    if path.is_relative_to(SOURCE):
        return path.relative_to(ROOT).as_posix()
    if path.is_relative_to(OUT):
        return path.relative_to(OUT).as_posix()
    if path.is_relative_to(VALID):
        return 'validation/'+path.relative_to(VALID).as_posix()
    return path.relative_to(ROOT).as_posix()

D=read_json(DATA/'results_summary.json')
WIDTH=372*72/72.27  # PDF points, from \the\textwidth in sn-jnl

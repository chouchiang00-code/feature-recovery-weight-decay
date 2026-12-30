"""Recreate the printed Figs. 1, 3 and 8, with no changes to the source tree."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
os.environ['SOURCE_DATE_EPOCH']='1798502400'
os.environ['FORCE_SOURCE_DATE']='1'
from layout import mpl,STYLE,DATA,digest,FONT
import pulse,mechanism,networks
MASTER=Path(__file__).resolve().parents[1]
HERE=MASTER/'source'

def raster(pdf,dpi):
    subprocess.run(['pdftoppm','-singlefile','-png','-r',str(dpi),str(pdf),str(pdf.with_suffix(''))],check=True)

def render(out,selection=(1,3,8),dpi=600):
    if not __debug__:raise RuntimeError('Run without -O to keep integrity checks active.')
    if out.resolve() in (MASTER,HERE,DATA):
        raise ValueError('Use a separate output directory.')
    out.mkdir(exist_ok=True,parents=True)
    (out/'audit').mkdir(exist_ok=True)
    checks=[]
    with mpl.rc_context(STYLE):
        for number,fn in [(1,mechanism.draw),(8,networks.draw)]:
            if number in selection:checks.extend(fn(out))
    if checks:raise ValueError('Check the label audit before using these drawings.')
    if 3 in selection:
        pulse.draw(out)
        shutil.copyfile(HERE/'pulse.tex',out/'pulse.tex')
    records={}
    for n in selection:
        name='Fig'+str(n)
        if dpi:raster(out/(name+'.pdf'),dpi)
        exts=['pdf','svg']+(['png'] if dpi else [])
        records[name]={ext:digest(out/f'{name}.{ext}') for ext in exts}
        for ext in exts:
            print(f'{name}.{ext}', 'byte match' if records[name][ext]==digest(MASTER/f'{name}.{ext}') else 'different bytes: inspect renderer versions or edits')
    manifest=dict(version='v1.1.0',software={'Matplotlib':mpl.__version__,'font':FONT},
                  input_sha256={f.name:digest(f) for f in sorted(DATA.glob('*')) if f.is_file()},art_sha256=records)
    (out/'audit'/'redraw.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    return records

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('destination',type=Path,help='New directory, outside the distributed artwork')
    ap.add_argument('--verify',action='store_true',help='Check vectors and numerical labels in the new PDFs')
    ap.add_argument('--bootstrap',action='store_true',help='Re-extract the data and repeat the ODE and stratified bootstrap first')
    ap.add_argument('--strict',action='store_true',help='Require byte matches for each generated PDF, SVG and PNG')
    ap.add_argument('--dpi',type=int,default=600,help='PNG resolution, use 0 for vector output only')
    a=ap.parse_args()
    out=a.destination.resolve()
    if out.exists() or out.is_relative_to(MASTER):ap.error('Use a new directory outside Figures.')
    if a.dpi<0 or (a.strict and a.dpi not in (0,600)):ap.error('Choose a nonnegative resolution. Use 600 or 0 with --strict.')
    if a.bootstrap:
        from extract import export
        with tempfile.TemporaryDirectory(prefix='recheck-') as temp:
            fresh=Path(temp)
            export(MASTER.parent,fresh,True)
            for file in DATA.iterdir():
                if file.is_file() and digest(file)!=digest(fresh/file.name):raise ValueError('Input mismatch: '+file.name)
    rendered=render(out,dpi=a.dpi)
    if a.verify:
        from verify import verify
        verify(out,DATA)
    if a.strict:
        for name,formats in rendered.items():
            for ext,actual in formats.items():
                if actual!=digest(MASTER/f'{name}.{ext}'):raise RuntimeError(f'Byte comparison failed for {name}.{ext}')
if __name__=='__main__':main()

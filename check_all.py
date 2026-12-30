"""Compare manuscript tables against archived records and artwork against its sources."""
from pathlib import Path
import re,sys,hashlib,json,os,subprocess
here=Path(__file__).resolve().parent
VERSION='1.1.0'
RELEASE_URL='https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/tag/v'+VERSION

def validate_figures(mapping):
    """Bind the paper masters, public downloads, generator inputs and figure map."""
    import csv
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    with (here/'FIGURES.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16 and set(mapping)=={r['figure'] for r in rows}
    for r in rows:
        master=mapping[r['figure']]
        assert master==here/r['vector_master']
        assert digest(master)==r['sha256'],r['figure']
        assert (here/r['provenance']).is_file()
    folder=here/'Figures'
    src=folder/'source'
    versions=json.loads((src/'revision.json').read_text(encoding='utf-8'))
    inputs=json.loads((src/'data/inputs.json').read_text(encoding='utf-8'))
    assert versions['release']==inputs['version']=='v'+VERSION and inputs['replay']
    assert versions['version_url']==RELEASE_URL
    for path,expected in inputs['sha256'].items():
        assert digest(here/path)==expected,path
    assert set(versions['article_figures'])=={'Fig1','Fig3','Fig8'}
    for key,v in versions['article_figures'].items():
        assert mapping[key]==here/v['master']
        assert mapping[key].read_bytes()==(folder/(key+'.pdf')).read_bytes()
        for ext in ('pdf','svg','png'):
            assert digest(folder/(key+'.'+ext))==v['sha256'][ext],(key,ext)
        assert all((src/p).is_file() for p in v['code'])
    for origin,copy in [('Fig3.svg','PulseFlow.svg'),('source/pulse.tex','PulseFlow.tex'),('source/pulse_data.tex','pulse_data.tex')]:
        assert digest(folder/origin)==digest(here/'Earlier_studies/figures/flow'/copy)
    assert digest(folder/'Fig8.png')==digest(here/'Experiments/artwork/Fig8.png')
    print('Matched the 16-entry index, 9 revised exports and',len(inputs['sha256']),'recorded inputs.')

def validate_guide(src):
    """Audit the editorial tables separately from empirical values."""
    def body(key):
        return src.split(r'\label{tab:'+key+'}',1)[1].split(r'\bottomrule',1)[0].split(r'\midrule',1)[1]
    def rows_of(body):
        return [x.strip().removesuffix(r'\\') for x in body.splitlines() if '&' in x]
    notation=rows_of(body('notation'))
    roadmap=rows_of(body('roadmap'))
    assert len(notation)==15 and all(row.count('&')==2 for row in notation)
    assert len(roadmap)==8 and all(row.count('&')==3 for row in roadmap)
    assert all('?' in row.split('&')[1] for row in roadmap)
    ids=re.findall(r'\\ref\{sec:([^}]+)\}',body('roadmap'))
    study=src.split(r'\label{sec:exp}',1)[1].split(r'\section{Discussion}',1)[0]
    assert ids==['timing','calibration','map','clocks','four','validation','transfer','dense','originaldigits','jester']
    blocks=re.split(r'\\subsection\{[^}]+\}\\label\{sec:([^}]+)\}',study)
    assert blocks[1::2]==ids
    for key,text in zip(ids,blocks[2::2]):
        prose=text.split(r'\section{',1)[0].strip()
        end=re.sub(r'(?:\\FloatBarrier|\\Needspace\{[^}]+\}|\s)+$','',prose)
        assert '?' in re.split(r'(?<=\.)\s',prose,1)[0],key
        assert end.count(r'\takeaway{')==1 and re.search(r'\\takeaway\{[^{}\n]+\}$',end),key
    assert src.index(r'\label{sec:model}')<src.index(r'\label{tab:notation}')<src.index(r'\label{sec:threshold}')
    assert src.index(r'\label{sec:exp}')<src.index(r'\label{tab:roadmap}')<src.index(r'\label{sec:timing}')
    assert all(x in src for x in (r'$\lambda_j$ & $\mathbb E_j\lambda_j$ & $\Lambda$',r'\widehat t_{\rm rem}',r't_{\rm eq}(t)',r'\mathbf S_a',r'\mathcal R_n'))
    assert all(x not in src for x in (r'$d_j$',r'$\mathbb E_j d_j$',r'\widehat r+',r'a(t)=\mathcal C(t)/\Delta'))
    print('Matched notation (15 rows), roadmap (8 rows covering 10 subsections), and 10 question/Takeaway pairs.')

def validate(source):
    earlier=here/'Earlier_studies'
    extra=here/'Experiments'
    text='\n'.join((source/f).read_text(encoding='utf8') for f in ('main.tex','supplement.tex'))
    keys=re.findall(r'\\label\{tab:([^}]+)\}',text)
    assert len(keys)==len(set(keys))==25
    validate_guide((source/'main.tex').read_text(encoding='utf8'))
    print('Checking the 15 earlier tables from the records.',flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',str(earlier/'check_tables.py'),str(source/'main.tex'),str(source/'supplement.tex')],cwd=earlier,check=True)
    bodies=sorted((extra/'tables/tex').glob('*.tex'))
    assert len(bodies)==8
    for f in bodies:
        assert f.stem in keys
        table=text.split(r'\label{tab:'+f.stem+'}')[1].split(r'\bottomrule',1)[0]
        rows=table.split(r'\midrule',1)[1].strip()
        assert f.read_text(encoding='utf8').strip()==rows, f.stem
        print('Matched',f.stem,sum('&' in l for l in rows.splitlines()),'typeset rows')
    files=[*sorted((earlier/'figures/review/checks').glob('*canvas.json')),
           *sorted((earlier/'field/results').glob('*.json'))]
    mapping={}
    for f in files:
        meta=json.loads(f.read_text(encoding='utf8'))
        if 'article' in meta:
            key=meta['article']
            n={'Fig5':'Fig7','Fig6':'Fig9'}.get(key,key)
            mapping[n]=earlier/meta['source']
    assert len(mapping)==11
    for f in (extra/'artwork').glob('*.json'):
        meta=json.loads(f.read_text(encoding='utf8'))
        for csv,digest in meta['source_files'].items():
            assert hashlib.sha256((extra/csv).read_bytes()).hexdigest()==digest
        mapping[f.stem]=f.with_suffix('.pdf')
    assert len(mapping)==16
    validate_figures(mapping)
    assert set(mapping)==set(re.findall(r'\\includegraphics[^\n]+?\{(FigS?\d+)\.pdf\}',text))
    for n,p in mapping.items():
        assert (source/'figures'/(n+'.pdf')).read_bytes()==p.read_bytes(),n
    print('PASS 25 tables (23 empirical, 2 reading aids), 16 included vector files and hashes of new plotted inputs.')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('Usage: python -B -X utf8 check_all.py PATH_TO_SOURCE_DIRECTORY')
    validate(Path(sys.argv[1]).resolve())

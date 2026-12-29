"""Reconstruct a dense Jester benchmark from the Berkeley ratings, without imputation."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from urllib.request import urlopen
import sys, io, json
import numpy as np

HERE=Path(__file__).resolve().parent
URLS=['https://goldberg.berkeley.edu/jester-data/jester-data-1.zip',
      'https://raw.githubusercontent.com/BerkeleyAutomation/Jester-Frontend/4449c6e7f4a8d3644308f5c5edc7e11404ea808b/dataset/jester_dataset_1_1.zip']
SHA='cb7841756ded125b15f3d95c9f8241224065e96354c132a46ae4214deeab7615'

def read(src=None,second=False):
    urls=[u.replace('data-1.zip','data-2.zip').replace('1_1.zip','1_2.zip') for u in URLS] if second else URLS
    digest='4d312fd824d8c8cb2c9c952a7b1fb7c00d1f5fd3ece370f7285aa701d371748b' if second else SHA
    member='jester-data-2.xls' if second else 'jester-data-1.xls'
    import xlrd
    if src:
        content=Path(src).read_bytes()
    else:
        for url in urls:
            try:
                with urlopen(url, timeout=120) as stream: content=stream.read(5000000)
                if sha256(content).hexdigest()==digest: break
            except OSError as exc: print(exc)
        else: raise ValueError('No verified file. Pass the requested local Berkeley ZIP.')
    if sha256(content).hexdigest()!=digest: raise ValueError('Unexpected archive digest')
    book=xlrd.open_workbook(file_contents=ZipFile(io.BytesIO(content)).read(member))
    sheet=book.sheet_by_index(0)
    raw=np.array([sheet.row_values(i) for i in range(sheet.nrows)],dtype='<f8')
    assert raw.shape==((23500 if second else 24983),101)
    values=raw[:,1:]
    observed=values!=99
    assert np.array_equal(observed.sum(1),raw[:,0])
    assert np.all(np.abs(values[observed])<=10)
    ids=np.sort(np.argsort(-observed.sum(0),kind='stable')[:40])
    if second:
        ids=np.array(json.loads((HERE/'source.json').read_text(encoding='utf8'))['jokes'])-1
    rows=observed[:,ids].all(1)
    dense=np.ascontiguousarray(values[rows][:,ids])
    assert dense.shape==((18095 if second else 19181),40) and np.all(np.abs(dense)<=10)
    metadata=dict(source=urls,zip_sha256=digest,order='source row, ascending joke ID',
                  available_rows=int(len(raw)),complete_rows=int(len(dense)),jokes=(ids+1).tolist(),
                  fixed_context=(ids[:32]+1).tolist(),fixed_arms=(ids[32:]+1).tolist(),
                  sha256_little_endian_f64=sha256(dense.astype('<f8').tobytes()).hexdigest())
    return dense,metadata

def load(second=False):
    a=np.load(HERE/('jester_local2.npy' if second else 'jester_local.npy'),allow_pickle=False)
    metadata=json.loads((HERE/('source2.json' if second else 'source.json')).read_text(encoding='utf8'))
    if a.shape!=(metadata['complete_rows'],40) or sha256(a.astype('<f8').tobytes()).hexdigest()!=metadata['sha256_little_endian_f64']:
        raise ValueError('Rating table mismatch')
    return a

if __name__=='__main__':
    second='--second' in sys.argv
    data,meta=read(*[s for s in sys.argv[1:] if s!='--second'],second=second)
    print(json.dumps(meta,indent=2))
    (HERE/('source2.json' if second else 'source.json')).write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    np.save(HERE/('jester_local2.npy' if second else 'jester_local.npy'),data)

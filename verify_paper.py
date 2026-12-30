"""Check the two separate article source packages against the archived records.

Usage: python -B -X utf8 verify_paper.py Manuscript_LaTeX.zip Supplementary_LaTeX.zip
Only the named sources, bibliography and figures are read. No file in either input ZIP is executed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import check_all

def collect(source_zip,stem,count,work):
    suffix = 'S' if stem=='supplement' else ''
    wanted = [stem+'.tex',stem+'.bbl','references.bib'] + ['Fig'+suffix+str(j)+'.pdf' for j in range(1,count+1)]
    with ZipFile(source_zip) as z:
        if len(z.namelist()) != len(wanted) or set(z.namelist()) != set(wanted):
            raise ValueError('Unexpected source ZIP contents for '+stem)
        for name in wanted:
            if z.namelist().count(name)!=1:
                raise ValueError('Expected one '+name+' in '+str(source_zip))
            if z.getinfo(name).file_size>50*1024*1024:
                raise ValueError('Unexpected size for '+name)
            data=z.read(name)
            if name.endswith(('.tex','.bib','.bbl')):
                text=data.decode('utf-8')
                if check_all.RELEASE_URL not in text or '/releases/tag/v1.0.0' in text or 'version 1.0.0' in text:
                    raise ValueError('Check release URL in '+stem+'/'+name)
                if name.endswith(('.bib','.bbl')):
                    for token in ('Qiu2026Archive','version '+check_all.VERSION,'30 December'):
                        if token not in text:
                            raise ValueError('Citation mismatch in '+stem+'/'+name)
                    continue
                if text.count('v'+check_all.VERSION) < 2:
                    raise ValueError('Check displayed release in '+stem)
            dest = work/name if name.endswith('.tex') else work/'figures'/name
            dest.write_bytes(data)
        print('Matched release citation in',stem,'source, bibliography and compiled references.',flush=True)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:
        raise SystemExit('Usage: python -B -X utf8 verify_paper.py Manuscript_LaTeX.zip Supplementary_LaTeX.zip')
    with TemporaryDirectory() as d:
        root=Path(d)
        (root/'figures').mkdir()
        collect(Path(sys.argv[1]),'main',9,root)
        collect(Path(sys.argv[2]),'supplement',7,root)
        check_all.validate(root)

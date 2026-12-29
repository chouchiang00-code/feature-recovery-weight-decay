"""Check the two separate article source packages against the archived records.

Usage: python -B -X utf8 verify_paper.py Manuscript_LaTeX.zip Supplementary_LaTeX.zip
Only TeX and the named figures are read. No file in either input ZIP is executed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import check_all

def collect(source_zip,stem,count,work):
    suffix = 'S' if stem=='supplement' else ''
    wanted = [stem+'.tex'] + ['Fig'+suffix+str(j)+'.pdf' for j in range(1,count+1)]
    with ZipFile(source_zip) as z:
        for name in wanted:
            if z.namelist().count(name)!=1:
                raise ValueError('Expected one '+name+' in '+str(source_zip))
            if z.getinfo(name).file_size>50*1024*1024:
                raise ValueError('Unexpected size for '+name)
            dest = work/name if name.endswith('.tex') else work/'figures'/name
            dest.write_bytes(z.read(name))

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:
        raise SystemExit('Usage: python -B -X utf8 verify_paper.py Manuscript_LaTeX.zip Supplementary_LaTeX.zip')
    with TemporaryDirectory() as d:
        root=Path(d)
        (root/'figures').mkdir()
        collect(Path(sys.argv[1]),'main',9,root)
        collect(Path(sys.argv[2]),'supplement',7,root)
        check_all.validate(root)

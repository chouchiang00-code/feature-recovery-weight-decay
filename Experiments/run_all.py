"""Reproduce the five new studies without overwriting the distributed results."""
from pathlib import Path
import argparse, hashlib, os, shutil, subprocess, sys, time

BASE = Path(__file__).resolve().parent
STAGES = ['unknown', 'dense', 'geometry', 'followup', 'exchange', 'allowance',
          'analyse', 'audit', 'paper_tables', 'figures', 'extra_figures']

def hashes(p):
    targets = [*p.glob('raw/*.*'), *p.glob('tables/*.csv'), *p.glob('tables/tex/*.tex')]
    return {f.relative_to(p).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(targets) if f.is_file()}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, help='New directory, required for a full rerun')
    ap.add_argument('--check', action='store_true', help='Only audit the archived outcomes')
    ap.add_argument('--threads', type=int, default=8, help='Maximum Numba workers')
    ap.add_argument('--strict', action='store_true', help='Require exact matches for all 41 numerical records and table files')
    args = ap.parse_args()
    if args.threads < 1:
        ap.error('--threads must be positive')
    if args.check == (args.output is not None):
        ap.error('Choose --check or --output NEW_DIRECTORY')
    env = os.environ.copy()
    env.update(STUDY_THREADS=str(args.threads), MPLBACKEND='Agg', PYTHONUTF8='1',
               PYTHONDONTWRITEBYTECODE='1', SOURCE_DATE_EPOCH='1798502400')
    env.pop('PYTHONOPTIMIZE', None)
    start = time.monotonic()
    if args.check:
        import tempfile
        with tempfile.TemporaryDirectory() as cache:
            env['NUMBA_CACHE_DIR'] = cache
            subprocess.run([sys.executable, '-B', '-X', 'utf8', 'audit.py'],
                           cwd=BASE, env=env, check=True)
        return
    dst = args.output.resolve()
    if dst.exists():
        ap.error('Output directory must be new. Nothing was overwritten.')
    expected = hashes(BASE)
    dst.mkdir(parents=True)
    for f in BASE.iterdir():
        if f.is_file() and f.suffix in {'.py','.md','.txt'}:
            shutil.copy2(f, dst / f.name)
    # Carry the current plotter into the fresh run, with no cached observations.
    plots=BASE.parent/'Figures'/'source' if not (BASE/'figure8').is_dir() else BASE/'figure8'
    (dst/'figure8').mkdir()
    for name in ('layout.py','networks.py'):
        shutil.copy2(plots/name,dst/'figure8'/name)
    env['NUMBA_CACHE_DIR'] = str(dst / '.numba')
    for task in STAGES:
        print('Running',task,flush=True)
        subprocess.run([sys.executable, '-B', '-X', 'utf8', task+'.py'],
                       cwd=dst, env=env, check=True)
    observed = hashes(dst)
    assert sum(f.startswith('raw/') for f in observed) == 16
    assert sum(f.endswith('.csv') and f.startswith('tables/') for f in observed) == 17
    assert sum(f.endswith('.tex') for f in observed) == 8
    assert len(list((dst/'artwork').glob('*.pdf'))) == 5
    if expected:
        names = sorted(set(observed)|set(expected))
        changes = [f for f in names if observed.get(f) != expected.get(f)]
        print('Matching data and table files',len(names)-len(changes),'of',len(names))
        if changes:
            print('Byte differences (inspect software versions and numeric precision):',changes)
            if args.strict:
                raise SystemExit(1)
    print('Completed in %.1f seconds' % (time.monotonic()-start),flush=True)

if __name__ == '__main__':
    main()

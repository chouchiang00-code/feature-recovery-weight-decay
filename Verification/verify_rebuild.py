"""Read-only comparison of independently regenerated outputs with this release."""
from pathlib import Path
import argparse
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    description = 'Check the three distinct rebuilds documented in Figures/README.md.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--studies', type=Path, required=True, help='Experiments/run_all.py output')
    parser.add_argument('--redraw', type=Path, required=True, help='Figures/source/redraw.py output')
    parser.add_argument('--earlier', type=Path, required=True, help='Earlier_studies export with legacy figure numbers')
    args = parser.parse_args()
    if len({p.resolve() for p in vars(args).values()}) != 3:
        parser.error('Use three different output directories.')
    for path in vars(args).values():
        if path.resolve().is_relative_to(ROOT):
            parser.error('Keep rebuilt files outside the reference archive.')
    records = (ROOT / 'Verification/replication_sha256.txt').read_text(encoding='utf-8').splitlines()
    expected = {line.split('  ', 1)[1]: line.split('  ', 1)[0] for line in records}
    if len(expected) != 56 or len(records) != 56:
        raise ValueError('Incomplete study manifest')
    for name, checksum in expected.items():
        if digest(args.studies / name) != checksum or digest(ROOT / 'Experiments' / name) != checksum:
            raise ValueError('Study output differs: ' + name)
    print('Matched 41 data/table files and 15 artwork files from the five studies.')
    for key in ['Fig1', 'Fig3', 'Fig8']:
        for ext in ['pdf', 'svg', 'png']:
            f = key + '.' + ext
            if digest(args.redraw / f) != digest(ROOT / 'Figures' / f):
                raise ValueError('Redrawn file differs: ' + f)
    for f in ['pulse.tex', 'pulse_data.tex']:
        if digest(args.redraw / f) != digest(ROOT / 'Figures/source' / f):
            raise ValueError('Pulse source differs: ' + f)
    print('Matched all nine drawings and both TeX inputs.')
    with (ROOT / 'FIGURES.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    keys = {'Fig' + str(i) for i in range(1, 10)} | {'FigS' + str(i) for i in range(1, 8)}
    if len(rows) != 16 or {row['figure'] for row in rows} != keys:
        raise ValueError('Incomplete figure map')
    for row in rows:
        key = row['figure']
        if key in {'Fig1', 'Fig3', 'Fig8'}:
            regenerated = args.redraw / (key + '.pdf')
        elif row['vector_master'].startswith('Experiments/'):
            regenerated = args.studies / 'artwork' / (key + '.pdf')
        else:
            legacy = {'Fig7': 'Fig5', 'Fig9': 'Fig6'}.get(key, key)
            regenerated = args.earlier / (legacy + '.pdf')
        if digest(regenerated) != row['sha256'] or digest(ROOT / row['vector_master']) != row['sha256']:
            raise ValueError('PDF mismatch in ' + key)
    print('Matched the 9 main and 7 supplementary PDF files to their index and archived masters.')


if __name__ == '__main__':
    main()

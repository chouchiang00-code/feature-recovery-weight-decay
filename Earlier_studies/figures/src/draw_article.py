"""Regenerate the eleven figures. Argument names are the printed identifiers."""
import argparse
from importlib import import_module
from pathlib import Path
import os
JOBS={'Fig1':('article_model','threshold'),'Fig2':('article_model','geometry'),
      'Fig3':('draw_flow','draw'),'Fig4':('article_model','calibration'),'Fig5':('article_feedback','alarms'),
      'Fig6':('article_feedback','ratings'),'FigS1':('article_checks','width'),
      'FigS2':('article_checks','passage'),'FigS3':('article_checks','critical'),
      'FigS4':('article_checks','transfer'),'FigS5':('article_feedback','digits')}
def draw(name):
    module,fun=JOBS[name]
    getattr(import_module(module),fun)()
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('figures',nargs='*',help='Fig1,...,Fig6,FigS1,...,FigS5. No selection renders all.')
    arg.add_argument('--export',type=Path,help='Also save editable SVG, PNG, PDF and JSON under these figure numbers.')
    arg.add_argument('--dpi',type=int,default=600)
    args=arg.parse_args()
    if args.export:
        os.environ['ARTICLE_EXPORT']=str(args.export.resolve())
        os.environ['ARTICLE_DPI']=str(args.dpi)
    for name in args.figures or JOBS:
        if name not in JOBS:arg.error('unknown figure '+name)
        draw(name)

"""Redraw the three studies using observed feedback."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'figures/src'))
from draw_article import draw
if __name__=='__main__':
    for name in ['Fig5','Fig6','FigS5']:draw(name)

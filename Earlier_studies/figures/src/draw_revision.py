"""Compatibility wrapper for the original internal file stems.
For manuscript numbering use draw_article.py, which also supports --export.
"""
import sys
from draw_article import draw as draw_printed
STEMS={'Threshold':'Fig1','Fig1':'Fig2','PulseFlow':'Fig3','Fig4':'Fig4','Alarm':'Fig5','Field':'Fig6',
       'Fig2':'FigS1','Fig3':'FigS2','Fig5':'FigS3','Fig6':'FigS4','Trajectories':'FigS5'}
def draw(stem):
    draw_printed(STEMS[stem])
if __name__=='__main__':
    for n in sys.argv[1:] or STEMS:draw(n)

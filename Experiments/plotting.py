"""Vector drawing primitives. All positions and font sizes use PDF points."""
import os
os.environ['SOURCE_DATE_EPOCH']='1798502400'
from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
from matplotlib.text import Text
import json, hashlib
W=448.
INK='#14283B'
MUTED='#465F71'
GRID='#D9E2E8'
BG='#EFF4F7'
B='#09649B'
R='#B04217'
T='#007461'
P='#784785'
K='#4A5965'
STEPS=[.01,.0025,.000625]
MS=['o','s','^']
CL=[B,R,T]
if os.name=='nt':
    for f in ('arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf'):
        font=Path('C:/Windows/Fonts')/f
        if font.exists():font_manager.fontManager.addfont(str(font))
FONT=next((name for name in ['Arial','Liberation Sans','DejaVu Sans'] if any(font.name==name for font in font_manager.fontManager.ttflist)),'DejaVu Sans')
RC={'font.family':FONT,'font.size':9.4,'mathtext.fontset':'dejavusans','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':MUTED,'axes.labelcolor':INK,'text.color':INK,
    'axes.axisbelow':True,'axes.labelsize':9.5,'axes.labelpad':3.,'axes.linewidth':.66,
    'xtick.labelsize':8.7,'ytick.labelsize':8.7,'xtick.major.pad':2,'ytick.major.pad':2,
    'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.color':INK,'ytick.color':INK,
    'xtick.major.width':.66,'ytick.major.width':.66,'legend.frameon':False,
    'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'lines.solid_capstyle':'round','lines.linewidth':1.3,'grid.linewidth':.5,'grid.color':GRID,'savefig.bbox':None}
out=ROOT/'artwork'
out.mkdir(exist_ok=True)
def csv(name,raw=False):
    return pd.read_csv((RAW if raw else TAB)/name,float_precision='round_trip')
def fig(h):
    g=plt.figure(figsize=(W/72,h/72))
    g.H=h
    return g
def ax(g,x,y,w,h):
    return g.add_axes([x/W,1-(y+h)/g.H,w/W,h/g.H])
def txt(g,x,y,s,fs=9.4,c=INK,**kw):
    return g.text(x/W,1-y/g.H,s,fontsize=fs,color=c,va='center',**kw)
def head(g,x,y,tag,title):
    txt(g,x,y,tag,11.2,weight='bold')
    txt(g,x+15,y,title,10.0,weight='bold')
def line(g,x1,x2,y,c=GRID,width=.7):
    g.add_artist(Line2D([x1/W,x2/W],[1-y/g.H]*2,color=c,linewidth=width,transform=g.transFigure))
def mark(g,x,y,c,m,name,fs=8.9,open=False):
    g.add_artist(Line2D([x/W],[1-y/g.H],transform=g.transFigure,marker=m,ls='none',mec=c,mfc='white' if open else c,ms=4.4,mew=1.0))
    txt(g,x+6,y,name,fs)
def stepkey(g,y,x=110):
    for i,lab in enumerate(('0.01','0.0025','0.000625')):
        mark(g,x+61*i,y,CL[i],MS[i],lab)
def end(g,name,source,desc):
    g.canvas.draw()
    renderer=g.canvas.get_renderer()
    spill=[]
    for s in g.findobj(match=Text):
        if not s.get_visible() or not s.get_text().strip(): continue
        bb=s.get_window_extent(renderer)
        if bb.x0<-.2 or bb.y0<-.2 or bb.x1>g.bbox.width+.2 or bb.y1>g.bbox.height+.2:
            spill.append((s.get_text(),tuple(round(k,1) for k in bb.bounds)))
    if spill:print('CHECK MARGINS',name,spill,flush=True)
    md={'Title':desc,'Author':'Qiang Qiu','Subject':name+' — numerical study','Creator':'Matplotlib and Python'}
    g.savefig(out/(name+'.pdf'),metadata=md,facecolor='white',transparent=False)
    g.savefig(out/(name+'.png'),dpi=300,facecolor='white',transparent=False)
    meta(out/(name+'.json'),name=name,summary=desc,width_pt=W,height_pt=g.H,font=FONT,source_files={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source},matplotlib=mpl.__version__)
    plt.close(g)
    print('Exported',name,flush=True)

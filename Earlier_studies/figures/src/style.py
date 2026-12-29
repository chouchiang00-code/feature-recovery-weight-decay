"""Single-column vector art at the measured manuscript width, in PDF points."""
from __future__ import annotations
import os
import math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault('SOURCE_DATE_EPOCH','1797465600')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.ticker import NullLocator, NullFormatter
from matplotlib.text import Text
from PIL import Image
import subprocess
from paths import WIDTH, CHINESE, FINAL, SUPP, VIEWS, REVIEW, CHECK, write_json

INK='#202C38'
MUTE='#425564'
LINE='#536572'
GRID='#DAE3E7'
LIGHT='#F1F5F7'
BLUE='#245E86'
ORANGE='#AC4E1C'
GREEN='#147560'
PLUM='#755483'
PALE_BLUE='#DCEBF5'
PALE_ORANGE='#F9E4D7'
BAND='#FAE9BC'
TEAL_PALE='#D9EEE9'
BLACK='#162431'
W=WIDTH

def prefer_system_faces():
    """Resolve duplicate per-user faces deterministically, only within this process.

    Case-insensitive lookup may pick a user's older Arial.ttf on a cold cache.
    Prefer the OS files used for the measured sheet. No OS font or cache edit.
    """
    if os.name!='nt':
        return
    base=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    regular=['arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf','msyh.ttc','msyhbd.ttc']
    paths=[base/name for name in regular if (base/name).is_file()]
    front={p:i for i,p in enumerate(paths)}
    before={Path(face.fname) for face in fm.fontManager.ttflist}
    for path in paths:
        if path not in before:
            fm.fontManager.addfont(path)
    fm.fontManager.ttflist.sort(key=lambda face:front.get(Path(face.fname),len(paths)))
    fm.fontManager._findfont_cached.cache_clear()
    for family,normal,bold in [('Arial','arial.ttf','arialbd.ttf'),
                               ('Microsoft YaHei','msyh.ttc','msyhbd.ttc')]:
        for weight,filename in [('normal',normal),('bold',bold)]:
            if (base/filename).is_file():
                prop=fm.FontProperties(family=family,weight=weight)
                use=Path(fm.findfont(prop,fallback_to_default=False))
                assert use.samefile(base/filename),(family,weight,str(use))

prefer_system_faces()
FONT=next((font for font in ('Arial','Helvetica','Liberation Sans','DejaVu Sans')
            if any(f.name==font for f in fm.fontManager.ttflist)), 'DejaVu Sans')
ZH_FONT=os.getenv('FIGURE_CHINESE_FONT','Microsoft YaHei')
CN=False
def language(zh):
    global CN
    CN=bool(zh)
    if CN: fm.findfont(ZH_FONT,fallback_to_default=False)
def tr(en,zh):
    return zh if CN else en
LABEL=8.75
TICK=8.25
TINY=8.05
RULE=(0,(3.4,2.6))
DOT=(0,(1.0,2.0))
ZERO=(0,(4,1.6,1,1.6))
STYLES=dict(burst=(BLUE,'o','-',PALE_BLUE),uniform=(ORANGE,'s',RULE,PALE_ORANGE),
            fixed=(INK,'o','-',LIGHT),geometric=(GREEN,'D','-',TEAL_PALE))

def configure():
    mpl.rcParams.update({
        'font.family':'sans-serif','font.sans-serif':[tr(FONT,ZH_FONT),'DejaVu Sans'],
        'mathtext.fontset':'dejavusans','mathtext.default':'it',
        'font.size':8.6,'text.color':INK,'axes.labelsize':LABEL,'axes.labelpad':3,
        'axes.edgecolor':LINE,'axes.linewidth':.62,'axes.labelcolor':INK,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
        'axes.unicode_minus':True,'axes.formatter.useoffset':False,'axes.xmargin':.04,
        'xtick.labelsize':TICK,'ytick.labelsize':TICK,'xtick.color':INK,'ytick.color':INK,
        'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.pad':2.4,'ytick.major.pad':2.4,
        'xtick.minor.size':1.6,'ytick.minor.size':1.6,'xtick.minor.width':.46,'ytick.minor.width':.46,
        'grid.color':GRID,'grid.linewidth':.5,'grid.linestyle':'-',
        'legend.frameon':False,'legend.fontsize':8.3,'legend.handlelength':1.9,'legend.handletextpad':.55,
        'legend.labelspacing':.43,'legend.borderaxespad':0,'legend.columnspacing':1.4,
        'patch.linewidth':.72,'hatch.linewidth':.4,'lines.linewidth':1.35,'lines.markersize':4.2,
        'lines.markeredgewidth':.85,'lines.solid_capstyle':'round','lines.dash_capstyle':'butt',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'traps20261218',
        'pdf.use14corefonts':False,'ps.useafm':False,'pdf.compression':6,
        'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white',
        'figure.dpi':144,'savefig.bbox':None,'savefig.transparent':False,'timezone':'UTC',
    })

def mark(ax,x,y,marker='o',c=BLUE,ms=4.25,open=False,edge=None,mew=.85,**kw):
    return ax.plot(x,y,marker=marker,linestyle='none',markersize=ms,
                   markerfacecolor='white' if open else c,markeredgecolor=edge or c,
                   markeredgewidth=mew,color=c,zorder=kw.pop('zorder',4),**kw)[0]

def intervals(ax,x,y,lo,hi,c=BLUE,marker='o',orient='x',ms=4,open=False,lw=1,caps=1.8,**kw):
    v=np.atleast_1d(x if orient=='x' else y)
    err=np.maximum(np.array([v-np.asarray(lo),np.asarray(hi)-v]),0.)
    ax.errorbar(x,y,**{orient+'err':err},fmt='none',ecolor=c,capsize=caps,capthick=.85,
                elinewidth=lw,zorder=3)
    return mark(ax,x,y,marker,c,ms,open,**kw)

def legend_entry(name,c=INK,m=None,ls='none',open=False,ms=4,lw=1.3):
    return Line2D([0],[0],label=name,marker=m,color=c,markerfacecolor='white' if open else c,
                  markeredgecolor=c,markersize=ms,linestyle=ls,linewidth=lw)

def fmt_axis(ax,grid=None):
    if grid: ax.grid(True,axis=grid,which='major')
    return ax

def pct(ax,axis='x',ticks=(0,.5,1),pad=.05,sign=False):
    setter=ax.set_xticks if axis=='x' else ax.set_yticks
    setter(ticks,[('+' if sign and n>0 else '')+f'{n*100:g}' for n in ticks])
    (ax.set_xlim if axis=='x' else ax.set_ylim)(-pad,1+pad)
    ax.grid(axis=axis)

def logticks(ax,axis,ticks,labels=None):
    a=getattr(ax,axis+'axis')
    getattr(ax,'set_'+axis+'scale')('log',base=10)
    (ax.set_xticks if axis=='x' else ax.set_yticks)(ticks,labels or [f'{x:g}' for x in ticks])
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())

def note(ax,x,y,s,ha='left',va='center',size=TICK,c=INK,weight='normal',**kw):
    return ax.text(x,y,s,size=size,color=c,ha=ha,va=va,weight=weight,zorder=kw.pop('zorder',6),**kw)

def arrow(ax,xy0,xy1,c=INK,lw=1,head=7,**kw):
    patch=FancyArrowPatch(xy0,xy1,arrowstyle='-|>',linewidth=lw,mutation_scale=head,color=c,
                          shrinkA=0,shrinkB=0,joinstyle='miter',**kw)
    ax.add_patch(patch)
    return patch

def paperbox(color='white',pad=.7):
    return dict(fc=color,ec='none',boxstyle=f'square,pad={pad/8:.3f}')

class Plate:
    """A point grid with the origin at top left. All sizes map 1:1 to final print dimensions."""
    def __init__(self, height):
        configure()
        self.h=height
        self.f=plt.figure(figsize=(W/72,height/72),layout=None)
        self.layer=self.f.add_axes([0,0,1,1],zorder=20,frameon=False)
        self.layer.set(xlim=(0,W),ylim=(height,0))
        self.layer.set_axis_off()
    def ax(self, left,top,width,height,grid=None):
        return fmt_axis(self.f.add_axes([left/W,1-(top+height)/self.h,width/W,height/self.h]),grid)
    def txt(self,x,y,s,**kw):
        return note(self.layer,x,y,s,**kw)
    def label(self,x,y,letter):
        return self.txt(x,y,'('+letter+')',size=10.0,weight='bold',c=BLACK)
    def rule(self,x,y,x2,y2=None,c=GRID,lw=.6,ls='-',**kw):
        return self.layer.plot([x,x2],[y,y if y2 is None else y2],color=c,lw=lw,ls=ls,**kw)[0]
    def key(self,x,y,s,c=INK,m='o',open=False,ls=None,ms=4,span=13,**kw):
        if ls is not None:
            self.rule(x,y,x+span,c=c,lw=1.25,ls=ls)
        if m:
            mark(self.layer,x+span/2,y,m,c,ms,open)
        self.txt(x+span+3.5,y,s,**kw)

    def save(self,name):
        dest=(REVIEW/'hold' if name.endswith('_review') else FINAL if name.startswith('Fig')
              else SUPP if name.startswith('S') else VIEWS)
        dest.mkdir(exist_ok=True,parents=True)
        if CN:
            assert dest==FINAL and name.startswith('Fig')
            dest=CHINESE
        out=dest/name
        name=tr(name,name+'_zh')
        if CN and int(name[3:].split('_')[0])>=7:
            from chinese import translate_benchmark
            translate_benchmark(self.f)
        self.f.canvas.draw()
        rend=self.f.canvas.get_renderer()
        w,h=self.f.get_size_inches()*self.f.dpi
        spill=[]
        for tx in self.f.findobj(Text):
            if not tx.get_visible() or not tx.get_text().strip(): continue
            if tx.get_text()=='lp': continue
            box=tx.get_window_extent(rend)
            if box.width<1 or box.height<1: continue
            if min(box.x0,box.y0,w-box.x1,h-box.y1)<-1.0:
                spill.append([tx.get_text(),[float(round(u*72/self.f.dpi,1)) for u in box.extents]])
        if spill:
            print('Text at edge:',name,spill,flush=True)
        write_json(CHECK/(name+'_canvas.json'),dict(width_pt=W,height_pt=self.h,font=tr(FONT,ZH_FONT),spill=spill))
        if os.getenv('ART_DRAFT')=='1':
            from paths import write_json as save
            save(CHECK/(name+'_labels.json'),[v.get_text() for v in self.f.findobj(Text) if v.get_visible() and v.get_text()])
        self.f.savefig(out.with_suffix('.pdf'),metadata={'Creator':'Matplotlib, closed-loop study',
            'CreationDate':None,'ModDate':None,'Title':name},bbox_inches=None)
        preview=REVIEW/'color'
        preview.mkdir(exist_ok=True)
        if os.getenv('RENDER_PROOFS')=='1':
            render(out.with_suffix('.pdf'),preview/(name+'.png'),205)
        plt.close(self.f)
        print(name,'%.2f x %.2f mm'%(W*25.4/72,self.h*25.4/72),flush=True)
        return out

def render(pdf,png,dpi=180,gray=False,n=1):
    """Render PDF directly, including true grayscale proofs. No resizing or resampling."""
    import io
    cmd=['pdftoppm','-f',str(n),'-l',str(n),'-singlefile','-r',str(dpi)]
    cmd+=['-gray'] if gray else ['-png']
    data=subprocess.run([*cmd,str(pdf)],check=True,stdout=subprocess.PIPE).stdout
    with Image.open(io.BytesIO(data)) as image:
        image.convert('L' if gray else 'RGB').save(png,dpi=(dpi,dpi))

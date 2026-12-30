"""Shared vector drawing helpers. Figure coordinates are printer's points, y down."""
import os
os.environ.setdefault('SOURCE_DATE_EPOCH','1798502400')
from pathlib import Path
import csv, json, hashlib, warnings
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
import numpy as np
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'
W=456.
INK='#12283B'
MUTED='#435C6E'
EDGE='#7E93A1'
PALE='#CEDAE1'
FILL='#EFF4F7'
BLUE='#116598'
DARK='#104C73'
SKY='#E5F2F9'
RED='#A64321'
WARM='#FBEEE6'
TEAL='#00685F'
LAV='#71478F'
WHITE='#FFFFFF'
def read(name):
    with (DATA/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def family():
    for name in ('Arial','Liberation Sans'):
        try:
            fm.findfont(fm.FontProperties(family=name),fallback_to_default=False)
            return name
        except ValueError:pass
    raise RuntimeError('Install Arial or metrically compatible Liberation Sans.')
FONT=family()
STYLE={'font.family':FONT,'font.size':9.1,'pdf.fonttype':42,'ps.fonttype':42,
       'svg.fonttype':'none','svg.hashsalt':'exploration-layout-20261229',
       'mathtext.fontset':'stix','mathtext.default':'it','axes.unicode_minus':True,
       'savefig.transparent':False,'savefig.facecolor':'white','figure.facecolor':'white',
       'axes.spines.top':False,'axes.spines.right':False,'path.simplify':False}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def luminance(c):
    rgb=np.array(to_rgb(c))
    return np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
def contrast(a,b):
    u,v=sorted([luminance(a),luminance(b)])
    return (v+.05)/(u+.05)
class Plate:
    def __init__(self,name,h,title):
        self.H=h
        self.title=title
        self.name=name
        self.fig=plt.figure(figsize=(W/72,h/72),dpi=144,layout=None)
        self.ax=self.fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(h,0))
        self.ax.set_axis_off()
        self.labels=[]
    def txt(self,x,y,s,c=INK,size=9.2,b=False,ha='left',va='center',rot=0,bg=WHITE,**kwargs):
        t=self.ax.text(x,y,s,color=c,fontsize=size,fontweight='bold' if b else 'normal',ha=ha,va=va,
                    rotation=rot,linespacing=1.14,clip_on=False,zorder=10,**kwargs)
        self.labels.append((t,c,bg))
        return t
    def center(self,x,y,s,*a,**kw):return self.txt(x,y,s,*a,ha='center',**kw)
    def right(self,x,y,s,*a,**kw):return self.txt(x,y,s,*a,ha='right',**kw)
    def block(self,x,y,w,h,fc,ec='none',lw=.65,z=0):
        self.ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=z,clip_on=False))
    def path(self,pts,c=EDGE,lw=.7,ls='-',z=2):
        x,y=zip(*pts)
        self.ax.plot(x,y,lw=lw,c=c,linestyle=ls,zorder=z,clip_on=False,solid_capstyle='butt',solid_joinstyle='round')
    def line(self,x,y,u,v,c=EDGE,lw=.7,ls='-',z=2):
        self.path([(x,y),(u,v)],c,lw,ls,z)
    def dot(self,x,y,c=BLUE,m='o',s=5,edge=None,lw=.8,z=6):
        self.ax.plot(x,y,marker=m,mfc=c,mec=edge or c,mew=lw,ms=s,ls='none',zorder=z,clip_on=False)
    def arrow(self,pts,c=MUTED,lw=.96,L=4.8,h=2.45):
        p=np.array(pts[-1],float)
        q=p-np.array(pts[-2],float)
        u=q/np.linalg.norm(q)
        v=np.array([-u[1],u[0]])
        self.path(list(pts[:-1])+[p-u*L*.75],c,lw)
        self.ax.add_patch(Polygon([p,p-L*u+h*v,p-L*u-h*v],closed=True,fc=c,ec='none',zorder=5))
    def heading(self,x,y,letter,title,size=10.55):
        self.txt(x,y-.25,letter,INK,12.45,True)
        self.txt(x+15,y,title,INK,size,True)
    def save(self,where):
        where.mkdir(exist_ok=True,parents=True)
        self.fig.canvas.draw()
        r=self.fig.canvas.get_renderer()
        txt=[]
        checks=[]
        for t,c,bg in self.labels:
            b=t.get_window_extent(r)
            f=self.fig.dpi/72
            box=[round(b.x0/f,2),round(self.H-b.y1/f,2),round(b.x1/f,2),round(self.H-b.y0/f,2)]
            txt.append(dict(label=t.get_text(),box=box,size=t.get_fontsize(),contrast=round(contrast(c,bg),3)))
            if box[0]<-.2 or box[1]<-.2 or box[2]>W+.2 or box[3]>self.H+.2:
                checks.append(('outside',t.get_text(),box))
            if contrast(c,bg)<4.5: checks.append(('contrast',t.get_text(),contrast(c,bg)))
        for i,x in enumerate(txt):
            for y in txt[i+1:]:
                a,b,c,d=x['box']
                e,f,g,h=y['box']
                if min(c,g)-max(a,e)>.6 and min(d,h)-max(b,f)>.85:
                    checks.append(('overlap',x['label'],y['label'],x['box'],y['box']))
        meta={'Title':self.title,'Creator':'Matplotlib','Author':'Qiang Qiu'}
        self.fig.savefig(where/(self.name+'.pdf'),format='pdf',metadata=meta,facecolor='white')
        # Outline the STIX calligraphic reward glyph along with its labels for portability.
        with mpl.rc_context({'svg.fonttype':'path' if self.name=='Fig1' else 'none'}):
            self.fig.savefig(where/(self.name+'.svg'),format='svg',metadata={'Title':self.title,'Creator':'Matplotlib','Description':self.title})
        audit=where/'audit'
        audit.mkdir(exist_ok=True)
        (audit/(self.name+'.json')).write_text(json.dumps(dict(font=FONT,width=W,height=self.H,labels=txt,issues=checks),indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
        print(self.name,round(W*25.4/72,2),'mm',len(txt),'text objects.',len(checks),'warnings',checks[:4])
        plt.close(self.fig)
        return checks

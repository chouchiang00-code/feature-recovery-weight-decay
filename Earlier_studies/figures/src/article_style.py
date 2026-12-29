"""Plotting utilities for the article and Online Resource 1. All sizes in PDF points."""
import os, sys, json, math, hashlib, warnings
from pathlib import Path
os.environ.setdefault('SOURCE_DATE_EPOCH','1797465600')
from style import prefer_system_faces, FONT
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator
from scipy.special import ndtr
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from paths import ROOT, DER, MAIN, CHECK, FINAL, WIDTH
W=WIDTH
FIELD=ROOT/'field'/'results'
CTRL=ROOT/'checks'
MAPPING={'Fig1':'Threshold','Fig2':'Fig1','Fig4':'Fig4','Fig5':'Alarm','Fig6':'Field',
         'FigS1':'Fig2','FigS2':'Fig3','FigS3':'Fig5','FigS4':'Fig6','FigS5':'Trajectories'}
C='#172635'; M='#455968'; G='#B7C3CB'; GRID='#DCE3E7'; B='#14649A'; R='#AD5026'; T='#007665'; P='#784F87'; K='#364452'
LIGHT='#F2F5F7'; ICE='#E8F2FA'; SAND='#F9EEE5'; MINT='#E6F3EF'
DASH=(0,(4,2.3)); DOT=(0,(1.2,1.8)); DD=(0,(5,1.5,1.1,1.5))
STYLE=dict(early=(B,'o','-'),uniform=(R,'s',DASH),late=(P,'^',DD),off=(T,'D',DD),both=(P,'^',DOT),
           base=(K,'v',DOT),monitor=(B,'o','-'),release=(R,'s',DASH),linucb=(P,'^',DOT),
           error=(B,'o','-'),swapped=(R,'s',DASH),known=(T,'D',DD))
NAMES=dict(early='Early pulse',late='Late pulse',uniform='Uniform',off='No decay',base='Unchanged',
           both='Both at alarm',monitor='Alarm pulse',release='Less decay',linucb='LinUCB',
           error='Own alarm',swapped='Swapped',known='Known change')
RC={'font.family':'sans-serif','font.sans-serif':[FONT,'DejaVu Sans'],'font.size':8.4,
    'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.62,'axes.labelsize':8.5,'axes.labelpad':2.5,'axes.edgecolor':M,
    'axes.labelcolor':C,'text.color':C,'axes.unicode_minus':True,'axes.axisbelow':True,
    'axes.formatter.useoffset':False,'xtick.color':C,'ytick.color':C,'xtick.labelsize':8.0,
    'ytick.labelsize':8.0,'xtick.major.size':2.35,'ytick.major.size':2.35,
    'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.width':.6,'ytick.major.width':.6,
    'lines.linewidth':1.4,'lines.solid_capstyle':'round','grid.color':GRID,'grid.linewidth':.48,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
    'savefig.transparent':False,'path.simplify':False,'svg.fonttype':'none',
    'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'bandit-recovery-1',
    'figure.autolayout':False,'figure.constrained_layout.use':False}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def signed(v,n=2):
    return (f'{v:+.{n}f}' if abs(v)>=.5*10**-n else f'{0:.{n}f}').replace('-','−')
def short(v):return ('%.6f'%v).rstrip('0').rstrip('.').lstrip('0') if 0<v<1 else '%g'%v
def mix(c,z,base='#FFFFFF'):return mc.to_hex((1-z)*np.array(mc.to_rgb(base))+z*np.array(mc.to_rgb(c)))
def write(p,data):p.write_text(json.dumps(data,indent=2,ensure_ascii=True,allow_nan=False)+'\n','utf-8')
def wilson(k,n):
    p=np.asarray(k)/n; z=norm.ppf(.975); a=z*z/n
    r=z*np.sqrt((p*(1-p)+a/4)/n)/(1+a)
    return (p+a/2)/(1+a)-r,(p+a/2)/(1+a)+r
def note(a,x,y,s,col=C,ha='left',fs=8.2,bold=False,**kw):
    return a.text(x,y,s,va='center',ha=ha,fontsize=fs,color=col,fontweight='bold' if bold else 'normal',**kw)
def curve(a,x,y,col=B,style='-',lw=1.35,**kw):return a.plot(x,y,color=col,ls=style,lw=lw,**kw)[0]
def series(a,x,y,k,idx=0,step=12,start=1,ms=3.5,fill=False,**kw):
    c,m,l=STYLE[k]
    return curve(a,x,y,c,l,marker=m,ms=ms,markevery=(start+idx*2,step),mec=c,mfc=c if fill else 'white',mew=.85,**kw)
def point(a,x,y,c=B,m='o',ms=4.6,hollow=False,**kw):
    return a.plot(x,y,marker=m,ls='none',color=c,ms=ms,mec=c if hollow else 'white',mfc='white' if hollow else c,mew=.95 if hollow else .5,zorder=5,**kw)[0]
def interval(a,x,y,lo,hi,c=B,m='o',hor=True,hollow=False,ms=4,caps=1.5,**kw):
    e=np.maximum(0,np.array([np.asarray(x if hor else y)-lo,hi-np.asarray(x if hor else y)])).reshape(2,-1)
    return a.errorbar(x,y,**{('xerr' if hor else 'yerr'):e},fmt=m,color=c,ms=ms,mec=c,mfc='white' if hollow else c,
                      mew=.8,elinewidth=.98,capsize=caps,capthick=.8,zorder=4,**kw)
def arrow(a,x0,y0,x1,y1,col=M,lw=.75,ms=7,**kw):
    p=FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',color=col,mutation_scale=ms,linewidth=lw,shrinkA=0,shrinkB=0,**kw)
    a.add_patch(p)
def zero(a,y=0,col=M):a.axhline(y,color=col,lw=.76,zorder=1)
def base(a,x=0,col=M):a.axvline(x,color=col,lw=.76,zorder=1)
def style_grid(a,axis='y'):
    if axis:a.grid(True,axis=axis,zorder=0)
def dotaxis(a,ticks,lim,labels=None):
    a.set(xlim=lim,xticks=ticks)
    if labels is not None:a.set_xticklabels(labels)
    a.set_yticks([]);a.spines['left'].set_visible(False);a.grid(True,axis='x')
class Page:
    def __init__(self,name,h,title,summary):
        self.name=name;self.h=h;self.title=title;self.summary=summary;self.inputs={}; self.data={}
        mpl.rcParams.update(RC)
        self.f=plt.figure(figsize=(W/72,h/72),dpi=144)
        self.o=self.f.add_axes([0,0,1,1],zorder=20,frameon=False)
        self.o.set(xlim=(0,W),ylim=(h,0)); self.o.set_axis_off()
    def track(self,p):
        self.inputs[p.relative_to(ROOT).as_posix()]=digest(p)
        return p
    def csv(self,n,folder=DER):return pd.read_csv(self.track(folder/(n+'.csv')),float_precision='round_trip',keep_default_na=False,na_values=[''])
    def json(self,p):return json.loads(self.track(p).read_text('utf-8'))
    def datafile(self,name,df):
        self.data[name]=df.copy() if isinstance(df,pd.DataFrame) else pd.DataFrame(df)
    def text(self,x,y,s,col=C,ha='left',fs=8.25,bold=False,**kw):return note(self.o,x,y,s,col,ha,fs,bold,**kw)
    def heading(self,x,y,letter,s):
        self.text(x,y,letter,C,fs=11.6,bold=True)
        self.text(x+13.3,y+.15,s,C,fs=9.05,bold=True)
    def rule(self,x1,y1,x2,y2,col=G,lw=.55,ls='-',**kw):return self.o.plot([x1,x2],[y1,y2],color=col,lw=lw,ls=ls,**kw)[0]
    def rect(self,x,y,w,h,c=LIGHT,**kw):self.o.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',**kw))
    def key(self,x,y,s,col=B,m='o',ls='-',span=15,hollow=True,fs=8.15):
        if ls:self.rule(x,y,x+span,y,col,1.28,ls)
        if m:self.o.plot(x+span/2,y,marker=m,ls='none',ms=3.6,mec=col,mew=.82,color=col,mfc='white' if hollow else col,zorder=4)
        self.text(x+span+3.5,y,s,fs=fs)
    def keys(self,keys,xs,y,span=15,labels=None):
        for j,(k,x) in enumerate(zip(keys,xs)):
            self.key(x,y,(labels or {}).get(k,NAMES[k]),*STYLE[k],span=span)
    def ax(self,x,y,w,h,grid='y'):
        a=self.f.add_axes([x/W,(self.h-y-h)/self.h,w/W,h/self.h])
        style_grid(a,grid);return a
    def save(self):
        self.f.canvas.draw()
        rr=self.f.canvas.get_renderer();scale=72/self.f.dpi; boxes=[];sizes=[];cut=[];pairs=[]
        for a in self.f.axes:
            if not a.axison:continue
            for t in a.xaxis.get_ticklabels()+a.yaxis.get_ticklabels():
                if t.get_visible() and t.get_text().strip():assert t.get_fontsize()>=7.99
        for tx in self.f.findobj(Text):
            s=tx.get_text().strip()
            if not tx.get_visible() or not s or s=='lp':continue
            coords=tx.get_window_extent(rr).extents*scale
            x,y,X,Y=coords
            if not np.isfinite(coords).all() or min(X-x,Y-y)<.2:continue
            if min(x,y,W-X,self.h-Y)<-.2:cut.append([s,coords.round(2).tolist()])
            for s2,c2 in boxes:
                dx,dy=np.minimum(coords[2:],c2[2:])-np.maximum(coords[:2],c2[:2])
                if dx>.8 and dy>1.2:pairs.append([s2,s,round(float(dx),1),round(float(dy),1)])
            boxes.append((s,coords));sizes.append(tx.get_fontsize())
        stem=MAPPING[self.name];field=stem in ('Alarm','Field','Trajectories')
        folder=FIELD if field else FINAL;folder.mkdir(parents=True,exist_ok=True)
        pdf=folder/(stem+'.pdf')
        self.f.savefig(pdf,metadata=dict(Creator='Matplotlib',Title=self.title,Subject=self.summary,CreationDate=None,ModDate=None))
        dat=ROOT/'figures'/'data';dat.mkdir(parents=True,exist_ok=True)
        exports={}
        for k,d in self.data.items():
            q=dat/f'{self.name}_{k}.csv'; d.to_csv(q,index=False,float_format='%.15g',lineterminator='\n')
            exports[q.relative_to(ROOT).as_posix()]=dict(rows=len(d),sha256=digest(q))
        meta=dict(article=self.name,figure=self.title,description=self.summary,source=pdf.relative_to(ROOT).as_posix(),
                  width_mm=round(W*25.4/72,3),height_mm=round(self.h*25.4/72,3),font=FONT,min_text_pt=min(sizes),
                  matplotlib=mpl.__version__,text_elements=len(sizes),spill=cut,check_text_pairs=pairs,
                  inputs_sha256=dict(sorted(self.inputs.items())),value_files=exports)
        if field:
            meta['source_files_sha256']=meta['inputs_sha256']
            meta['inputs_sha256']={Path(k).stem:v for k,v in self.inputs.items() if k.startswith('field/results/') and k.endswith('.csv')}
        write(folder/(stem+'.json') if field else CHECK/(stem+'_canvas.json'),meta)
        print(self.name,stem,'points',self.h,'in',len(self.inputs),'labels',len(boxes),'cut',cut,'overlap',pairs[:16],flush=True)
        if os.environ.get('ARTICLE_EXPORT'):
            import shutil
            dest=Path(os.environ['ARTICLE_EXPORT']);dest.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(pdf,dest/(self.name+'.pdf'))
            self.f.savefig(dest/(self.name+'.svg'),metadata=dict(Title=self.title,Description=self.summary,Date=None))
            self.f.savefig(dest/(self.name+'.png'),dpi=int(os.environ.get('ARTICLE_DPI','600')),metadata=dict(Title=self.title,Description=self.summary))
            write(dest/(self.name+'.json'),meta)
        plt.close(self.f)

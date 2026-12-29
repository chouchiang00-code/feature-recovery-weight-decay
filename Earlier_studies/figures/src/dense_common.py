"""Vector plates sized at final article width. Coordinates in PDF points."""
from style import *
from paths import ROOT, DER, MAIN, CHECK, FINAL, get, write_json, digest
import pandas as pd
from matplotlib import colors as mc
from matplotlib.patches import Polygon
from matplotlib.text import Text
from matplotlib.collections import LineCollection
import json,re
RF=ROOT/'field'/'results'
AC=ROOT/'checks'
SOURCE={}; AUDIT=[]
# A compact low-saturation palette. Hue is redundant with values, line styles or markers.
B='#225F89'; R='#AA4E25'; G='#127262'; P='#755184'; T='#1D2C39'; M='#4B6274'
MIST='#EDF3F6'; RULELINE='#C7D4DB'; PALE='#F5F8F9'; GRAY='#718491'
SZ=8.0
def csv(folder,name):
    p=folder/(name+'.csv')
    SOURCE[p.relative_to(ROOT).as_posix()]=digest(p)
    return pd.read_csv(p,float_precision='round_trip',keep_default_na=False,na_values=[''])
def loadmeta(p):
    SOURCE[p.relative_to(ROOT).as_posix()]=digest(p)
    return json.loads(p.read_text(encoding='utf-8'))
def shade(a,c=B,start='#F5F8FA',maximum=.94):
    v=float(np.clip(a,0,1))*maximum
    return mc.to_hex((1-v)*np.array(mc.to_rgb(start))+v*np.array(mc.to_rgb(c)))
def contrast(bg):
    z=np.array(mc.to_rgb(bg))
    L=np.dot(np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4),[.2126,.7152,.0722])
    # Choose the darker or lighter of two inks by relative luminance.
    return '#FFFFFF' if L<.179 else '#0A1923'
def signed(x,digits=1):
    if abs(x)<.5*10**(-digits):return f'{0:.{digits}f}'
    return f'{x:+.{digits}f}'.replace('-','−')
def minimal(x,d=4):return f'{x:.{d}f}'.rstrip('0').rstrip('.').lstrip('0')
def smallfmt(x,dp=1):
    if x==0 or x==100:return str(int(x))
    if 99.95<x<100:return '>99.9'
    if 0<x<.05:return '<0.1'
    return f'{x:.{dp}f}'
def curve(ax,x,y,color=B,ls='-',lw=1.3,**kwargs):
    return ax.plot(x,y,c=color,ls=ls,lw=lw,**kwargs)[0]
class Sheet(Plate):
    def __init__(self,height):
        super().__init__(height)
        mpl.rcParams.update({'font.size':8.1,'axes.labelsize':8.15,'xtick.labelsize':7.8,
              'ytick.labelsize':7.8,'axes.labelpad':2.2,'xtick.major.pad':1.9,'ytick.major.pad':1.9,
              'axes.edgecolor':GRAY,'axes.linewidth':.57,'grid.linewidth':.48,
              'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#DCE5E9'})
    def block(self,x,y,w,h,fc,**kw):
        self.layer.add_patch(Rectangle((x,y),w,h,fc=fc,ec='none',**kw))
    def label(self,x,y,letter):
        return self.txt(x,y,letter,size=10.7,weight='bold',c='#111D28')
    def heading(self,x,y,l,s,size=9.05):
        self.label(x,y,l)
        self.txt(x+13.5,y,s,c=T,weight='bold',size=size)
    def head(self,x,y,s,c=M,size=7.9,ha='center'):
        self.txt(x,y,s,ha=ha,size=size,weight='bold',c=c)
    def num(self,x,y,s,c=T,size=SZ,ha='center',bold=False):
        self.txt(x,y,s,ha=ha,c=c,size=size,weight='bold' if bold else 'normal')
    def group(self,y,text,right='',height=13):
        self.block(.6,y-height/2,W-1.2,height,MIST,zorder=.2)
        self.head(3.2,y,text,T,size=8.05,ha='left')
        if right:self.num(W-3,y,right,c=M,size=7.85,ha='right')
    def cell(self,x,y,w,h,s,bg,fs=8,bold=False):
        self.block(x-w/2+.42,y-h/2+.39,w-.84,h-.78,bg,zorder=.78)
        self.num(x,y,s,contrast(bg),fs,bold=bold)
    def grad(self,x,y,w,minv,midv,maxv,lo=R,hi=B,lim=.95):
        # Continuous scale rendered as vector rectangles.
        for j,v in enumerate(np.linspace(-1,1,48)):
            self.block(x+j*w/48,y-2.7,w/48+.1,5.4,shade(abs(v),lo if v<0 else hi,maximum=lim))
        for xp,s in [(x,minv),(x+w/2,midv),(x+w,maxv)]:
            self.num(xp,y+8.4,s,M,7.6)
    def tickrow(self,x,y,w,ticks,span,labels=None):
        self.rule(x,y,x+w,c=GRAY,lw=.5)
        for j,v in enumerate(ticks):
            X=x+w*(v-span[0])/(span[1]-span[0])
            self.rule(X,y,X,y+2.2,c=GRAY,lw=.6)
            self.num(X,y+8.2,labels[j] if labels else str(v).replace('-','−'),M,7.7)
    def finish(self,n,ids,details):
        self.f.canvas.draw()
        ren=self.f.canvas.get_renderer(); w,h=self.f.get_size_inches()*self.f.dpi
        spill=[]; boxes=[]; sizes=[]
        for tx in self.f.findobj(Text):
            s=tx.get_text().strip()
            if not tx.get_visible() or not s or s=='lp':continue
            bb=tx.get_window_extent(ren)
            if min(bb.width,bb.height)<.5:continue
            if min(bb.x0,bb.y0,w-bb.x1,h-bb.y1)<-1.1:spill.append(s)
            boxes.append((s,np.array(bb.extents)*72/self.f.dpi))
            sizes.append(tx.get_fontsize())
        overlaps=[]
        for i,(s,box) in enumerate(boxes):
            for j in range(i):
                u,other=boxes[j]
                ow,oh=np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])
                if ow>1.1 and oh>1.45:overlaps.append([u,s,round(float(ow),1),round(float(oh),1)])
        path=(FINAL if n.startswith('Fig') else RF)
        path.mkdir(exist_ok=True,parents=True)
        dest=path/(n+'.pdf')
        self.f.savefig(dest,metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None,'Title':details},bbox_inches=None)
        prov=dict(width_mm=round(W*25.4/72,3),height_mm=round(self.h*25.4/72,3),font=FONT,
                  min_text_pt=min(sizes),text_elements=len(sizes),reference_ids=ids,
                  inputs_sha256=dict(sorted(SOURCE.items())),figure=details,
                  matplotlib=mpl.__version__,spill=spill,check_text_pairs=overlaps)
        if n.startswith('Fig'):
            write_json(CHECK/(n+'_canvas.json'),prov)
        else:
            # The revision verifier uses a dictionary of source names relative to the results folder.
            prov['source_files_sha256']=prov['inputs_sha256']
            prov['inputs_sha256']={Path(k).stem:v for k,v in SOURCE.items() if k.startswith('field/results/') and k.endswith('.csv')}
            (RF/(n+'.json')).write_text(json.dumps(prov,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(n,'points',round(self.h),'labels',len(sizes),'spill',spill,'overlap',overlaps[:10],flush=True)
        plt.close(self.f); SOURCE.clear()


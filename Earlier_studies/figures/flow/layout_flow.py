# Historical v1.0.0 layout only. For the current drawing use Figures/source/pulse.py.
"""Geometry of the pulse calibration plate. Coordinates are PDF points, top down.
The TeX and editable drawing backends share the same endpoints and data.
"""
from pathlib import Path
from math import sqrt
import csv, json
ROOT=Path(__file__).resolve().parent
WIDTH=370.610212
HEIGHT=298.0
NAVY='172635'; MUTED='455968'; GRAY='B7C3CB'; GRID='CEDAE1'; BLUE='14649A'
RUST='A2431E'; TEAL='006956'; INK='364452'; PAPER='FFFFFF'
ICE='E8F2FA'; LIGHT='F2F5F7'; SAND='FCF1EB'; MINT='E1F2EF'; FOG='D7E1E7'
def records():
    raw=list(csv.DictReader((ROOT/'pulse_values.csv').open(encoding='utf-8-sig')))
    assert len(raw)==3
    return [{k:float(v) for k,v in r.items()} for r in raw]
class Plate:
    def __init__(self,lang='en'):
        self.lang=lang;self.items=[];self.group='a'
    def record(self,kind,**fields):
        self.items.append(dict(kind=kind,group=self.group,**fields))
    def rect(self,x,y,w,h,fill=PAPER,stroke=None,lw=.7):
        self.record('rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,lw=lw)
    def shape(self,pts,fill=PAPER,stroke=None,lw=.7):
        self.record('poly',points=pts,fill=fill,stroke=stroke,lw=lw)
    def circle(self,x,y,r,fill,stroke,lw=.8):
        self.record('circle',x=x,y=y,r=r,fill=fill,stroke=stroke,lw=lw)
    def line(self,x,y,u,v,col=INK,lw=.8):
        self.record('line',points=[(x,y),(u,v)],stroke=col,lw=lw)
    def arrow(self,x,y,u,v,col=BLUE,lw=.9,head=4.4):
        length=sqrt((u-x)**2+(v-y)**2)
        ax=(u-x)/length;ay=(v-y)/length
        at=(u-head*ax,v-head*ay);h=head*.485
        self.line(x,y,u-ax*head*.78,v-ay*head*.78,col,lw)
        self.shape([(u,v),(at[0]-ay*h,at[1]+ax*h),(at[0]+ay*h,at[1]-ax*h)],col)
    def choice(self,x,y,w,h):
        k=6.2
        self.shape([(x+k,y),(x+w-k,y),(x+w,y+k),(x+w,y+h-k),
                    (x+w-k,y+h),(x+k,y+h),(x,y+h-k),(x,y+k)],PAPER,INK,.77)
    def label(self,x,y,txt,fs=8.35,c=NAVY,b=False,a='C',tex=None):
        # Plain labels may contain _{...} and ^{...}, interpreted by all backends.
        self.record('text',x=x,y=y,text=txt,fs=fs,c=c,b=b,a=a,tex=tex)
    def title(self,key,y,t,tag='',tf=8.25,tagtex=None):
        self.group=key
        self.label(.8,y,key,11.0,NAVY,True,'L')
        self.label(14.1,y,t,9.45,NAVY,True,'L')
        if tag:self.label(WIDTH-1,y,tag,tf,MUTED,False,'R',tagtex)
    def fillcheck(self,x,y,w,h):
        self.rect(x,y,w,h,MINT)
        k=0
        while k<w+h:
            u=max(0,k-h);v=min(k,w)
            if v-u>.1:self.line(x+u,y+k-u,x+v,y+k-v,'69AD9E',.58)
            k+=4.
        self.line(x,y,x,y+h,TEAL,.74);self.line(x+w,y,x+w,y+h,TEAL,.65)
def build(lang='en'):
    q=records();r=q[-1];f=Plate(lang);txt=f.label
    def L(en,zh):return zh if lang=='zh' else en
    f.title('a',6.5,L('When can we calibrate a pulse?','何时可以校准脉冲时长？'),
            L('Known model   ·   (12) holds   ·   σ > 0','已知模型   ·   满足式 (12)   ·   σ > 0'),8.2,
            L(r'Known model \enspace$\cdot$\enspace (12) holds \enspace$\cdot$\enspace $\sigma>0$',
              r'已知模型 \enspace$\cdot$\enspace 满足式 (12) \enspace$\cdot$\enspace $\sigma>0$'))
    # Both exclusion branches leave the forward path. No finite-horizon
    # numerical timeout constitutes a proof that the contact time is infinite.
    top,ht=20.,33.
    f.rect(1.25,top,69.75,ht,ICE,BLUE,.69)
    f.choice(84.5,top,75,ht)
    f.choice(185.5,top,93,ht)
    f.rect(304.5,top,64.85,ht,ICE,BLUE,.69)
    f.arrow(71.3,36.5,83.55,36.5)
    for a,b in [(159.8,184.55),(278.8,303.55)]:
        f.arrow(a,36.5,b,36.5)
        txt((a+b)/2,29.7,L('Yes','是'),8.0,BLUE,True)
    txt(36.1,29.45,L('Maximum rate','最大探索率'),8.3,NAVY,True)
    txt(36.1,43.25,L('Track X̂ and P','求解 X̂ 和 P'),8.25,INK,tex=L(r'Track $\widehat X$ and $P$',r'求解 $\widehat X$ 和 $P$'))
    txt(122,29.45,L('Finite contact?','有限时间内触边？'),8.32,NAVY,True)
    txt(122,43.25,'q̂(t_{*}) = 0',8.85,INK,tex=r'$\widehat q(t_*)=0$')
    txt(232,29.45,L('All conditions met?','满足其他条件？'),8.32,NAVY,True)
    txt(232,43.25,L('γ > 0, t_{*} < T and (14)','γ > 0, t_{*} < T, (14)'),8.16,INK,
        tex=L(r'$\gamma>0$, $t_*<T$ and (14)',r'$\gamma>0$, $t_*<T$, (14)'))
    txt(336.92,29.45,L('Timing scale','时间波动尺度'),8.3,BLUE,True)
    txt(336.92,43.25,L('s_{τ} from (27)','由 (27) 求 s_{τ}'),8.25,BLUE,tex=L(r'$s_\tau$ from (27)',r'由 (27) 求 $s_\tau$'))
    for x,u in ((122.,90.75),(232.,274.1)):
        f.line(x,53.25,x,60,RUST,.84)
        f.line(x,60,u,60,RUST,.84)
        f.arrow(u,60,u,68,RUST,.84,4.2)
        txt(x+4 if x>u else x-4,60.6,L('No','否'),8.0,RUST,True,'L' if x>u else 'R')
    f.rect(4.5,69,172.45,18,SAND);f.rect(182.5,69,183.2,18,SAND)
    txt(90.75,78.1,L('No deterministic schedule reaches q = 0','任何确定性探索方案都无法触边'),8.12,RUST,False,
        tex=L(r'No deterministic schedule reaches $q=0$',None))
    txt(274.1,78.1,L('Theorem 7 gives no calibration guarantee','定理 7 的渐近校准结论不适用'),8.12,RUST)
    f.line(1,95,WIDTH-1,95,GRAY,.65)
    # The example is the same balanced path as Fig. 2. Use unrounded values.
    f.title('b',106.3,L('From a target to a pulse length','由目标概率计算脉冲步数'),
           'p = 90%   ·   η = 0.01   ·   s_{τ} ≈ 17.5343',8.25,
           r'$p=90\%$\enspace$\cdot$\enspace $\eta=0.01$\enspace$\cdot$\enspace $s_\tau\approx 17.5343$')
    for yy in [117,153]:
        f.rect(1.2,yy,125.6,30,LIGHT,'A0B1BD',.58)
    txt(64,125.5,L('Contact time','首次触边时刻'),8.25,NAVY,True)
    txt(64,138.15,f"t_{{*}} ≈ {r['t_star']:.5f}",8.8,INK,tex=r'$t_*\approx '+f"{r['t_star']:.5f}"+'$')
    txt(64,161.45,L('Quantile correction','分位数修正'),8.25,NAVY,True)
    txt(64,174.1,'√η s_{τ} Φ^{−1}(p) ≈ '+f"{r['correction']:.5f}",8.45,INK,tex=r'$\sqrt{\eta}\,s_\tau\Phi^{-1}(p)\approx '+f"{r['correction']:.5f}"+'$')
    for y,dy in [(132,142.1),(168,157.9)]:
        f.line(126.8,y,141.8,y,INK,.85)
        f.line(141.8,y,141.8,dy,INK,.85)
    f.circle(141.8,150,8.05,PAPER,INK,.85)
    f.line(137.95,150,145.65,150,INK,1.15);f.line(141.8,146.15,141.8,153.85,INK,1.15)
    f.arrow(149.85,150,162.75,150,INK,.85,4.15)
    f.rect(163.5,131.5,81.5,37,LIGHT,'8197A6',.69)
    txt(204.25,142.7,L('Adjusted time','修正后时长'),8.45,NAVY,True)
    txt(204.25,157.45,'t̃_{p} ≈ '+f"{r['adjusted_time']:.5f}",8.84,INK,tex=r'$\widetilde t_p\approx '+f"{r['adjusted_time']:.5f}"+'$')
    f.arrow(245.3,150,261.3,150,BLUE,.95,4.6)
    f.rect(262,127,107.35,46,ICE,BLUE,.8)
    txt(315.65,136.6,L('Run at the cap','按最大探索率运行'),8.3,NAVY,True)
    txt(315.65,150,'n_{p} = ⌊t̃_{p} / η⌋',9.1,BLUE,tex=r'$n_p=\lfloor\widetilde t_p/\eta\rfloor$')
    txt(315.65,164.25,L(f"{r['pulse_steps']:,.0f} updates",f"{r['pulse_steps']:,.0f} 步"),10.0,BLUE,True)
    txt(315.65,181.75,L('Require 0 ≤ n_{p} ≤ N','要求 0 ≤ n_{p} ≤ N'),8.1,MUTED,
        tex=L(r'Require $0\le n_p\le N$',r'要求 $0\le n_p\le N$'))
    f.line(1,192,WIDTH-1,192,GRAY,.65)
    # The test interval does not introduce a new sampling rate.
    f.title('c',203,L('Retention at three targets','目标概率与实测保持率'),L('Two equal factors   ·   768 paired runs','两个因子初值相等   ·   768 次配对训练'))
    f.rect(1.3,214.5,14,6.95,BLUE);txt(19.9,218,L('Maximum rate','最大探索率'),8.02,INK,False,'L')
    f.rect(94,214.5,14,6.95,FOG);txt(112.3,218,L('Baseline','基线探索率'),8.02,INK,False,'L')
    f.fillcheck(163,214.5,14,6.95);txt(181.65,218,L('Follow-up at baseline','评估期（维持基线）'),8.02,INK,False,'L')
    left,right=37.0,265.9
    def at(step):return left+(right-left)*step/r['end']
    deadline=at(r['deadline'])
    txt(1.3,232.4,L('Target','目标'),8.04,MUTED,True,'L')
    txt((left+right)/2,232.4,L('Updates since pulse onset','自脉冲开始后的更新步数'),8.04,MUTED,True)
    txt(300.5,232.4,L('Retained','成功次数'),8.04,MUTED,True)
    txt(350,232.4,L('Rate','保持率'),8.04,MUTED,True)
    for j,v in enumerate(q):
        y=245.3+14.4*j
        end=at(v['pulse_steps'])
        f.rect(left,y-5.67,end-left,11.34,BLUE)
        f.rect(end,y-5.67,deadline-end,11.34,FOG)
        f.fillcheck(deadline,y-5.67,right-deadline,11.34)
        txt(26.5,y,f"{v['p']:.0%}",8.32,NAVY,True,'R')
        txt((end+left)/2,y,f"{v['pulse_steps']:,.0f}",8.3,PAPER,True)
        txt(318,y,f"{v['retained']:.0f} / 768",8.2,INK,False,'R')
        txt(368,y,f"{v['retained_percent']:.2f}%",8.35,TEAL if j==2 else NAVY,True,'R')
    f.line(left,283,right,283,INK,.65)
    for z,lab in [(0,'0'),(1000,'1,000'),(2000,'2,000'),(2705,'2,705'),(3205,'3,205')]:
        x=at(z)
        f.line(x,283,x,286,INK,.6);txt(x,292,lab,8.04,MUTED)
    return f
if __name__=='__main__':
    for code in ('en','zh'):
        (ROOT/('flow_'+code+'.json')).write_text(json.dumps(build(code).items,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

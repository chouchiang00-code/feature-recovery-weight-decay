"""Multi-action theory, external probing, and the matched sequential control."""
import numpy as np
from paths import DER, get
from model import theory_steps
from style import (Plate, INK, MUTE, BLUE, ORANGE, GREEN, LIGHT, PALE_BLUE, PALE_ORANGE,
                   TEAL_PALE, BAND, LINE, GRID, mark, intervals, pct, note, DOT, RULE)

def draw():
    p=Plate(368)
    par=get(DER/'parallel.csv')
    pos=get(DER/'positions.csv')
    whole=get(DER/'paired_totals.csv').iloc[0]
    p.label(1.2,8,'a')
    p.txt(36,8,r'Fixed sampling  $u=0.4/K$',weight='bold',size=9)
    p.key(207,8,r'$K_c=40$',INK,m=None,ls=RULE,span=16)
    p.key(280,8,r'$K_{\max}=60$',INK,m=None,ls=DOT,span=16)
    a=p.ax(36,20,324,53)
    for l,r,c in [(0,40,TEAL_PALE),(40,60,BAND),(60,80,LIGHT)]:
        a.axvspan(l,r,facecolor=c,edgecolor='none')
    for k,ls in ((40,RULE),(60,DOT)):
        a.axvline(k,c=INK,lw=1.1,ls=ls)
    K=np.arange(1,81)
    w=np.maximum(0,1.5-.01*K/.4)
    a.plot(K,w,c=INK,lw=1.35,marker='o',ms=1.0,mew=.3)
    a.axhline(.5,ls=RULE,c=MUTE,lw=.6)
    a.set(xlim=(0,80),xticks=[1,10,20,30,40,50,60,70,80],ylim=(-.09,1.55),
          yticks=[0,.5,1,1.5],yticklabels=['0','0.5','1','1.5'],ylabel=r'Optimum $w^*$')
    note(a,13,.76,'Finite crossing',ha='center',weight='bold',size=8.2)
    note(a,50,1.05,'Local growth only',ha='center',weight='bold',size=8.2)
    note(a,70,1.05,'No linear growth',ha='center',weight='bold',size=8.2)
    p.txt(197,95,r'Actions $K$',ha='center',size=8.7)
    p.label(1.2,110,'b')
    p.txt(36,110,'External probes',weight='bold',size=9)
    p.key(133,110,'Simulation',BLUE,'o',span=8)
    p.key(217,110,'Fixed-rate prediction',INK,m=None,ls='-',span=15)
    b=p.ax(36,122,141,73)
    t=p.ax(219,122,141,73)
    pct(b,'y')
    b.set_ylabel('Ever crossed (%)')
    t.set(ylim=(-1800,51000),yticks=[0,25000,50000],yticklabels=['0','25','50'],
          ylabel='Steps to crossing (10³)')
    t.grid(axis='y')
    for ax in (b,t):
        for k,ls in ((40,RULE),(60,DOT)):
            ax.axvline(k,c=LINE,lw=.78,ls=ls,zorder=1)
        ax.set(xlim=(-1,69),xticks=[2,16,32,48,64],xlabel=r'Actions $K$')
    ks=np.arange(1,40)
    t.plot(ks,theory_steps(ks),lw=1.3,c=INK)
    for r in par.itertuples():
        intervals(b,r.K,r.crossed_rate,r.lo,r.hi,BLUE,'o','y',ms=3.15,caps=1.8)
        intervals(t,r.K,r.crossing_time_median,r.crossing_time_q25,r.crossing_time_q75,BLUE,
                  'o','y',ms=3.7 if r.K>=40 else 3.2,caps=1.7,open=(r.success_n<100))
    note(b,43,.825,'187',size=8.2,c=BLUE,weight='bold')
    note(b,48,.305,'29',ha='center',size=8.2,c=BLUE,weight='bold')
    note(b,64,.153,'2',ha='center',size=8.2,c=BLUE,weight='bold')
    note(b,17.5,.705,'200/200 at each\ntested $K\\leq32$',ha='center',size=8.25,c=MUTE)
    note(t,49.7,10200,'2 runs',size=8.15,c=BLUE,ha='center')
    t.annotate('',xy=(63.3,2600),xytext=(56,9200),arrowprops=dict(arrowstyle='-',lw=.7,color=BLUE))
    p.rule(1,229,369)
    p.label(1.2,240,'c')
    p.key(36,240,'Fixed',INK,'o',True,span=8)
    p.key(91,240,'Geometric',GREEN,'D',False,span=9)
    p.label(191,240,'d')
    p.txt(277,240,'Geometric minus fixed',ha='center',weight='bold',size=8.75)
    start=252;hh=87
    c=p.ax(36,start,141,hh)
    d=p.ax(211,start,123,hh)
    pct(c,ticks=(0,.25,.5,.75,1))
    c.set(xlabel='Crossed by block end (%)')
    d.set(xlim=(-46,71),xticks=[-40,0,40,60],xticklabels=['−40','0','40','60'],
          xlabel='Change (percentage points)')
    d.axvline(0,lw=.88,color=INK)
    for ax in (c,d):
        ax.set(ylim=(9.98,.43),yticks=[])
        ax.spines['left'].set_visible(False)
        ax.axhline(8.75,c=LINE,lw=.55)
    for i in range(9):
        y=i+1 if i<8 else 9.43
        if i<8:
            r=pos.iloc[i]
            fixed=r.fixed_by_block/200; geom=r.geometric_by_block/200
            diff,err=r.by_block_net_pp,r.by_block_mcse_pp
        else:
            fixed,geom=whole.fixed_pct/100,whole.geometric_pct/100
            diff,err=whole.net_pp,whole.mcse_pp
        py=start+(y-.43)*hh/9.55
        if i<8:
            p.txt(26,py,str(i+1),ha='center',size=8.25)
        else:
            p.txt(29,py,'Mean',ha='right',weight='bold',size=8.3)
        c.plot([fixed,geom],[y,y],color='#8297A2',lw=1.15)
        mark(c,fixed,y,'o',INK,4.15,open=True,mew=1)
        mark(c,geom,y,'D',GREEN,3.75)
        col=GREEN if diff>=0 else MUTE
        intervals(d,diff,y,diff-err,diff+err,col,'D',ms=3.6,caps=1.75,lw=.95,open=diff<0)
        fmt=f'{diff:+.1f}' if i<8 else f'{diff:+.2f}'
        p.txt(367,py,fmt.replace('-','−'),size=8.15,c=col,ha='right',
              weight='bold' if i==8 else 'normal')
    p.txt(8,start+hh*.405,r'Position $k$',rotation=90,ha='center',size=8.6)
    p.save('Fig10')
if __name__=='__main__':
    draw()

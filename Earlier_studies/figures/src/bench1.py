"""Appendix figure 7. Original-policy coexistence, with no empirical interpolation."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle
from model import bounds, branch
from style import (Plate, W, note, mark, arrow, INK, BLACK, MUTE, LINE, LIGHT, PALE_BLUE,
                   PALE_ORANGE, BAND, BLUE, ORANGE, TEAL_PALE, GREEN, RULE, DOT, paperbox)

def loop(p):
    a=p.layer
    p.label(1.2,8,'a')
    def rect(x,t,w,h,bg,edge):
        a.add_patch(FancyBboxPatch((x,t),w,h,boxstyle='round,pad=0,rounding_size=3.5',
                      facecolor=bg,edgecolor=edge,linewidth=.75,zorder=2))
    rect(2,31,59,36,LIGHT,LINE)
    p.txt(31.5,41,r'$Q_t(x_t)$',ha='center',size=9.2)
    p.txt(31.5,56,r'$b_t+w_t\,x_t$',ha='center',size=8.6)
    arrow(a,(61,49),(73,49))
    rect(74,31,60,36,'#E6EFF7',BLUE)
    p.txt(104,42,r'$\varepsilon$-greedy',ha='center',weight='bold',c=BLUE,size=9.1)
    p.txt(104,56,'policy',ha='center')
    p.txt(104,9,r'Exploration $\varepsilon$',ha='center',c=BLUE,weight='bold',size=8.75)
    arrow(a,(104,16),(104,30),c=BLUE)
    arrow(a,(134,49),(144,49))
    a.add_patch(Circle((155,49),10,facecolor='white',edgecolor=LINE,lw=.85))
    p.txt(155,49,r'$A_t$',ha='center',size=9.2)
    for yy,c in [(24,GREEN),(70,MUTE)]:
        a.plot([165,171,171],[49,49,yy],lw=.9,c=c)
        arrow(a,(171,yy),(181,yy),c=c,lw=.9)
    rect(182,7,77,34,TEAL_PALE,GREEN)
    p.txt(220.5,16,'Risky pull',weight='bold',c=GREEN,ha='center')
    p.txt(220.5,30,r'$\delta_t=r_t-Q_t(x_t)$',ha='center',size=8.5)
    rect(182,55,77,30,LIGHT,LINE)
    p.txt(220.5,63.5,'Safe action',ha='center',weight='bold',c=MUTE)
    p.txt(220.5,76,r'$\delta_t=0$',ha='center')
    arrow(a,(259,24),(273,31),c=GREEN)
    arrow(a,(259,70),(273,63),c=MUTE)
    rect(274,18,94,58,'white',LINE)
    p.txt(321,29,r'Update $b,\theta,\rho$',ha='center',weight='bold',size=9.0)
    p.rule(281,39,361)
    p.txt(321,50,r'Decay $\theta,\rho$ each step',ha='center',size=8.3)
    p.txt(321,64,r'No decay on $b$',ha='center',size=8.3)
    a.plot([321,321,31.5],[76,97,97],color=INK,lw=.9)
    arrow(a,(31.5,97),(31.5,68),lw=.9)
    p.txt(176,97,r'Next estimate  $Q_{t+1}$',ha='center',size=8.6,bbox=paperbox(pad=3))

def draw():
    p=Plate(264)
    loop(p)
    p.label(1.2,117,'b')
    p.label(190,117,'c')
    p.txt(105,117,'Original policy',ha='center',weight='bold',size=9)
    p.txt(294,117,r'Slice at $\lambda=0.010$',ha='center',weight='bold',size=9)
    ax=p.ax(33,132,139,100)
    bx=p.ax(221,132,139,100)
    probes=[8,12,16]
    e=np.linspace(.004,.022,901)
    lo,hi=bounds(e)
    ax.fill_between(e*1e3,3,lo*1e3,color=TEAL_PALE,linewidth=0)
    ax.fill_between(e*1e3,lo*1e3,hi*1e3,color=BAND,linewidth=0)
    ax.fill_between(e*1e3,hi*1e3,23,color=PALE_BLUE,linewidth=0)
    ax.plot(e*1e3,hi*1e3,color=INK,ls=RULE,lw=1.05)
    ax.plot(e*1e3,lo*1e3,color=INK,ls=DOT,lw=1.2)
    ax.axhline(10,color=MUTE,lw=.75)
    note(ax,8.65,14.8,'Blind',ha='center',weight='bold',c=INK,size=8.5)
    note(ax,16.6,6.0,'Exploiting',ha='center',weight='bold',size=8.5)
    note(ax,16.4,14.22,'Both',ha='center',weight='bold',size=8.5,rotation=37.1)
    ax.set(ylim=(3,18),yticks=[3,6,10,14,18],ylabel=r'Decay $\lambda$ ($\times10^{-3}$)')
    for a in (ax,bx):
        a.set(xlim=(4,22),xticks=[4,8,12,16,20],xlabel=r'Exploration $\varepsilon$ ($\times10^{-3}$)')
        a.tick_params(axis='both',pad=2)
    bx.axvspan(10,40/3,fc=BAND,ec='none',zorder=0)
    bx.vlines([10,40/3],-.09,1.17,color=LINE,ls=[RULE,DOT],lw=.62,zorder=1)
    bx.set(ylim=(-.09,1.17),yticks=[0,.25,.5,.75,1.0],yticklabels=['0','0.25','0.5','0.75','1'],
           ylabel=r'Equilibrium $w$')
    x=np.linspace(.010,.022,602)
    w,b,eligible=branch(x)
    bx.plot(x[eligible]*1000,w[eligible],color=GREEN,lw=1.55)
    bx.plot([4,40/3],[0,0],color=BLUE,lw=1.55)
    mark(bx,10,w[0],c=GREEN,open=True,ms=4.8,mew=1.2)
    mark(bx,40/3,0,c=BLUE,open=True,ms=4.8,mew=1.2)
    for t,m in zip(probes,['o','s','D']):
        mark(ax,t,10,m,INK,4.4,edge='white',mew=.5)
        ww,bb,valid=branch(t/1000)
        top=ww if valid else 0
        bx.vlines(t,0,top,ls=DOT,lw=.65,color=LINE)
        if t<40/3: mark(bx,t,0,m,BLUE,4.6,edge=INK,mew=.56)
        if valid: mark(bx,t,ww,m,GREEN,4.6,edge=INK,mew=.56)
    note(bx,6.9,.135,'Blind',ha='center',weight='bold',c=BLUE,size=8.3)
    note(bx,19.0,.545,'Exploiting',ha='center',weight='bold',c=GREEN,size=8.3)
    note(bx,11.65,1.028,'Both',ha='center',weight='bold',size=8.15)
    p.save('Fig7')
if __name__=='__main__':
    draw()

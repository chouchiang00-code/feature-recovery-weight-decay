"""Scalar benchmark from formula, linked slices and independent quadrature."""
import numpy as np
import matplotlib as mpl
from paths import DER, get
from model import budget
from style import (Plate, INK, MUTE, LINE, LIGHT, BLUE, ORANGE, GREEN, PLUM, GRID, DOT,
                   RULE, ZERO, mark, logticks, note, paperbox)

CUTS=[(.0075,BLUE,'o','-'),(.02,ORANGE,'s',RULE),(.06,PLUM,'D',ZERO)]

def draw():
    p=Plate(328)
    config=get(DER/'quantiles.csv')
    p.label(1.2,8,'a')
    p.txt(108,8,'Cost contours',ha='center',size=9,weight='bold')
    p.label(186,8,'b')
    p.txt(290,8,'Fixed decay rates',ha='center',size=9,weight='bold')
    for i,(lam,col,m,ls) in enumerate(CUTS):
        p.key(49+i*100,24,fr'$\lambda={lam:g}$',col,m,True,ls=ls,span=18)
    a=p.ax(36,38,136,119)
    b=p.ax(220,38,141,119,grid='y')
    for ax in (a,b):
        logticks(ax,'x',[.01,.02,.05,.1,.2],['0.01','0.02','0.05','0.1','0.2'])
        ax.set_xlim(.01,.22)
    a.set(ylim=(0,.116),yticks=[0,.02,.04,.06,.08,.1],
          yticklabels=['0','0.02','0.04','0.06','0.08','0.10'],ylabel=r'Decay $\lambda$')
    # A log axis keeps all nine *actual* coordinates yet separates the two
    # closely spaced settings at s0=0.15. The color scale in (a) stays linear.
    logticks(b,'y',[40,60,100,150,200,250])
    b.set(ylim=(38,280),ylabel='Nominal extra pulls (log)')
    for bottom,top in [(0,.006),(.1,.116)]:
        a.axvspan(.01,.22,bottom/.116,top/.116,hatch='////',fc=LIGHT,ec='#A7B4BD',lw=0)
    note(a,.047,.108,'Outside benchmark assumptions',ha='center',bbox=paperbox(pad=.7),
         size=8.05,c=INK)
    # The edges are strict. Approach from the interior. The top bin remains open-ended.
    s=np.geomspace(.01,.22,340)
    lam=np.unique(np.r_[np.linspace(.006000001,.095,230),.1-np.geomspace(1e-9,.005,110)])
    Z=budget(s[None,:],lam[:,None])
    levels=np.arange(0,501,50)
    shades=mpl.colormaps['cividis'].resampled(len(levels))
    norm=mpl.colors.BoundaryNorm(levels,len(levels),extend='max')
    cf=a.contourf(s,lam,Z,levels=levels,norm=norm,cmap=shades,extend='max',antialiased=False)
    a.contour(s,lam,Z,levels=levels[1:],colors=['#F7FAFC']*5+['#34414A']*5,linewidths=.38)
    for (decay,col,m,ls) in CUTS:
        cell=config[config.lam==decay]
        x=cell.s0.to_numpy()
        y=cell.Bstar.to_numpy()
        a.plot([.01,.22],[decay,decay],c='white',lw=2.0,zorder=3)
        a.plot([.01,.22],[decay,decay],c=col,lw=1.05,ls=ls,zorder=3)
        mark(a,x,decay+np.zeros_like(x),m,'white',ms=6.1,mew=.7,zorder=4)
        mark(a,x,decay+np.zeros_like(x),m,col,ms=4.55,open=True,mew=1.15,zorder=5)
        b.plot(s,budget(s,decay),c=col,ls=ls,lw=1.4)
        mark(b,x,y,m,col,ms=3.85,open=True,mew=.98)
    p.txt(198,180,r'Initial factor $s_0$ (log scale)',ha='center',size=8.8)
    cb=p.ax(36,193,136,6.75)
    cb.set(xlim=(0,525),ylim=(0,1),yticks=[])
    for j in range(len(levels)-1):
        cb.axvspan(levels[j],levels[j+1],color=shades(norm(levels[j]+2)),lw=0)
    cb.fill([500,525,500],[0,.5,1],color=shades(1.),lw=0)
    cb.set_xticks([0,100,200,300,400,500])
    cb.spines['left'].set_visible(False)
    cb.spines['bottom'].set_visible(False)
    cb.tick_params(labelsize=8.1,length=2,pad=2)
    p.txt(188,197,r'$B^{*}_{\mathrm{pull}}$  (nominal extra pulls)',size=8.65)
    p.txt(188,209,r'Target $w=0.5$',size=8.35,c=MUTE)
    p.rule(1,219,369)
    p.label(1.2,231,'c')
    p.txt(36,231,r'Target $w=0.25$',size=8.95,weight='bold')
    p.key(153,231,'Closed form',INK,m=None,ls='-',span=14)
    p.key(244,231,'Quadrature',GREEN,'o',open=True,span=10)
    d=p.ax(36,244,324,54,grid='y')
    u=np.geomspace(.0085,1,600)
    logticks(d,'x',[.01,.02,.05,.1,.2,.5,1])
    d.plot(u,budget(.1,.01,hi=u,wc=.25,eta=1),lw=1.45,c=INK)
    tab=get(DER/'quadrature.csv')
    tab=tab[tab.feasible]
    mark(d,tab.u,tab.quad,'o',GREEN,ms=4.8,mew=1.25,open=True)
    d.set(xlim=(.008,1.09),ylim=(.875,4),yticks=[1,2,3,4],
          ylabel='Mean-field cost',xlabel=r'Maximum sampling rate $\bar{u}$ (log scale)')
    p.save('Fig11')
if __name__=='__main__':
    draw()

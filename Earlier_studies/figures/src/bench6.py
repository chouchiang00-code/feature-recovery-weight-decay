"""Experiment 9. Exact event-time CDFs, repeated cutoffs and order statistics."""
import numpy as np
from paths import DER, DATA, get
from model import wilson
from style import (Plate, INK, BLACK, BLUE, PLUM, ORANGE, MUTE, GRID, LINE, LIGHT,
                   RULE, DOT, ZERO, mark, intervals, note, pct, paperbox)

SEEDS=(.02,.05,.15)
DECAY=(.0075,.02,.06)
AEST=[(BLUE,'o','-',False),(ORANGE,'s',RULE,True),(PLUM,'^',ZERO,False)]

def draw():
    times=get(DATA/'exp9_first_passage.csv')
    data=get(DER/'cutoffs.csv')
    stats=get(DER/'quantiles.csv')
    p=Plate(343)
    for j,s in enumerate(SEEDS):
        c,m,ls,hollow=AEST[j]
        p.key(60+j*92,7.6,fr'$s_0={s:g}$',c,m,hollow,ls=ls,span=18)
    for j,lam in enumerate(DECAY):
        left=34+114*j
        p.label(left-13,24,'abc'[j])
        p.txt(left+48,24,fr'$\lambda={lam:g}$',ha='center',size=9.1)
        a=p.ax(left,36,96,89)
        a.set(xlim=(.46,2.05),xticks=[.5,1,1.5,2],xticklabels=['0.5','1','1.5','2'],
              yticks=[0,.25,.5,.75,1],ylim=(-.048,1.05))
        if j==0:
            a.set_yticklabels(['0','25','50','75','100'])
            a.set_ylabel('Crossed by cutoff (%)',labelpad=3.5)
        else:
            a.set_yticklabels([])
        a.axvline(1,ls=RULE,lw=.85,c=INK)
        a.axhline(.9,ls=DOT,c=MUTE,lw=.95)
        if j==0:
            note(a,1.96,.817,'90%',c=MUTE,ha='right',size=8.1)
        for i,s in enumerate(SEEDS):
            c,m,ls,hollow=AEST[i]
            q=stats[(stats.lam==lam)&(stats.s0==s)].iloc[0]
            z=data[(data.s0==s)&(data.lam==lam)]
            ev=times[(times.s0==s)&(times['lambda']==lam)].first_cross_step.values
            assert (ev>0).all()
            # Tied events give one vertical jump. No between-cutoff smoothing.
            xx,nn=np.unique(ev*.096/q.Bstar,return_counts=True)
            a.step(np.r_[0,xx,2.0],np.r_[0,np.cumsum(nn)/len(ev),1],where='post',color=c,
                   lw=1.1,ls=ls,zorder=2)
            intervals(a,z.r.values,z.rate.values,z.lo.values,z.hi.values,c,m,'y',
                      ms=(3.65,3.45,3.15)[i],open=hollow,lw=.8,caps=1.1,mew=.68)
    p.txt(199,147,r'Budget multiple $r=B_{\mathrm{nom}}/B^*_{\mathrm{pull}}$',ha='center',size=9.0)
    p.rule(1,159,369)
    p.label(1.2,171,'d')
    p.key(49,171,r'$B_{50}$  (95% interval)',INK,'o',ls='-',span=14)
    p.key(158,171,r'$B_{90}$',INK,'D',open=True,span=11)
    p.txt(310,171,r'At $r=1$',ha='center',weight='bold',size=8.85)
    p.txt(18,188,r'$\lambda$',ha='center',size=8.9)
    p.txt(49,188,r'$s_0$',ha='center',size=8.9)
    p.txt(154,188,'Quantile / theory',ha='center',weight='bold',size=8.7)
    p.txt(311,188,'Crossed (%)',ha='center',weight='bold',size=8.7)
    y0=196;hh=128
    a=p.ax(69,y0,172,hh)
    b=p.ax(269,y0,63,hh)
    ys=np.array([0,1,2,3.38,4.38,5.38,6.76,7.76,8.76])
    def py(y):
        return y0+(y+.5)/9.76*hh
    for u in (a,b):
        u.set(ylim=(9.26,-.5),yticks=[])
        u.spines['left'].set_visible(False)
    a.set(xlim=(.89,1.253),xticks=[.90,1,1.1,1.2],xticklabels=['0.90','1.00','1.10','1.20'])
    a.axvline(1,c=INK,ls=RULE,lw=.85)
    a.grid(axis='x')
    b.set(xlim=(.445,.715),xticks=[.5,.6,.7],xticklabels=['50','60','70'])
    b.grid(axis='x')
    for j,lam in enumerate(DECAY):
        if j:
            p.rule(2,py(ys[3*j]-.69),368,c=GRID,lw=.55)
        p.txt(18,py(ys[j*3+1]),f'{lam:g}',weight='bold',ha='center',size=8.45)
        for i,s in enumerate(SEEDS):
            row=stats[(stats.lam==lam)&(stats.s0==s)].iloc[0]
            y=ys[3*j+i]
            p.txt(49,py(y),f'{s:.2f}',ha='center',size=8.4)
            c,m,ls,hollow=AEST[i]
            intervals(a,row.q50,y,row.q50lo,row.q50hi,c,'o',ms=3.7,caps=2.0,lw=1.1)
            mark(a,row.q90,y,'D',c,ms=4.15,open=True,mew=1.05)
            u=data[(data.lam==lam)&(data.s0==s)&(data.r==1)].iloc[0]
            intervals(b,u.rate,y,u.lo,u.hi,c,m,ms=3.7,open=hollow,caps=1.65)
            p.txt(365,py(y),f'{u.rate*100:.1f}',ha='right',size=8.4)
    p.save('Fig12')
if __name__=='__main__':
    draw()

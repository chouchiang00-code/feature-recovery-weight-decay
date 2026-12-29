"""Appendix figure 9. Same-seed decision diagnostics and matched-budget comparisons."""
import numpy as np
from paths import DER, get
from style import (Plate, INK, LINE, MUTE, BLUE, ORANGE, TEAL_PALE, GRID, LIGHT, GREEN,
                   STYLES, RULE, DOT, mark, intervals, pct, note, paperbox)

def background(a,xlim,ylim):
    x=np.linspace(0,1.5,1000)
    a.fill_between(x,-x,x,color='#E8F3EF',lw=0,zorder=0)
    a.plot(x,x,c=MUTE,lw=.85)
    a.plot(x,-x,c=MUTE,lw=1,ls=DOT)
    a.axvline(.5,color=INK,ls=RULE,lw=.93)
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)

def scatter(a,z,arm,ms=2.5):
    c,m,*_=STYLES[arm]
    for att in (1,0):
        r=z[z.W==att]
        assert (r.D==1).all(), 'The four-class display needs re-evaluation for new runs'
        mark(a,r.w,r.b,m,c,ms,open=(att==0),edge=INK if att else c,
             mew=.34 if att else .75,zorder=4 if att else 5)

def draw():
    raw=get(DER/'joint_states_replay.csv')
    info=get(DER/'schedules.csv')
    p=Plate(396)
    p.label(1.2,8,'a')
    p.label(191,8,'b')
    for j,arm in enumerate(['burst','uniform']):
        z=raw[(raw.budget==300)&(raw.schedule==arm)]
        r=info[(info.B==300)&(info.arm==arm)].iloc[0]
        left=34+j*178
        a=p.ax(left,20,150,104)
        c,m,*_=STYLES[arm]
        p.txt(left+75,8,arm.capitalize()+r'   $B=300$',weight='bold',ha='center',c=c,size=9.25)
        background(a,(0,1.5),(-.63,.82))
        a.set(xticks=[0,.5,1,1.5],xticklabels=['0','0.5','1','1.5'],yticks=[-.5,0,.5],
              yticklabels=['−0.5','0','0.5'])
        if j==0:
            a.set_ylabel(r'Bias $b_T$')
        scatter(a,z,arm,ms=2.5 if j==0 else 2.55)
        note(a,.165,.57,r'$b_T=w_T$',ha='center',size=8.05)
        note(a,.216,-.535,r'$b_T=-w_T$',ha='center',size=8.05)
        if not j:
            za=p.ax(left+89,66,57,42)
            background(za,(.42,.64),(.35,.57))
            scatter(za,z,arm,ms=2.4)
            za.set(xticks=[.5,.6],xticklabels=['0.5','0.6'],yticks=[.4,.5],yticklabels=['0.4','0.5'])
            za.tick_params(length=1.7,pad=1.5,labelsize=8.05)
            for spine in za.spines.values():
                spine.set_visible(True)
                spine.set_color(LINE)
            p.txt(left+117,59,'Detail',ha='center',size=8.1,c=MUTE)
        else:
            note(a,1.045,.414,'Both decisions correct',ha='center',size=8.2,c=GREEN)
        p.key(left-1,158,f"Both  {r.both}",c,m,span=8,size=8.3)
        p.key(left+69,158,f"Decision only  {r.decision_only}",c,m,open=True,span=8,size=8.3)
    p.txt(195,145,r'Effective coefficient $w_T$',ha='center',size=8.75)
    p.txt(195,171,'Coefficient only  0     ·     Neither  0     (both schedules)',ha='center',size=8.2,c=MUTE)
    p.rule(1,181,369)
    p.label(1.2,192,'c')
    p.key(37,192,'Burst',BLUE,'o',span=7)
    p.key(86,192,'Uniform',ORANGE,'s',span=7)
    p.txt(366,192,'Rate (%)   ·   count out of 300',ha='right',c=MUTE,size=8.3)
    p.txt(19,208,r'$B$',ha='center',weight='bold')
    tops=217
    h=76
    budgets=(75,150,300)
    offsets={'burst':-.191,'uniform':.191}
    for col,(k,title) in enumerate([('ever','Ever crossed'),('W',r'$w_T>0.5$'),('D','Both decisions correct')]):
        left=40+111.5*col
        p.txt(left+46.5,208,title,ha='center',weight='bold',size=8.55)
        a=p.ax(left,tops,79,h)
        pct(a,ticks=[0,.5,1],pad=.057)
        a.set(ylim=(2.48,-.48),yticks=[])
        a.spines['left'].set_visible(False)
        for j,B in enumerate(budgets):
            cy=tops+(j+.48)/2.96*h
            if col==0:
                p.txt(19,cy,str(B),ha='center',weight='bold',size=8.5)
            for arm in offsets:
                r=info[(info.B==B)&(info.arm==arm)].iloc[0]
                c,m,*_=STYLES[arm]
                intervals(a,r[k]/r.n,j+offsets[arm],r[k+'_lo'],r[k+'_hi'],c,m,ms=3.65,caps=1.8)
                p.txt(left+101,cy+offsets[arm]*h/2.96,f'{r[k]:d}',ha='right',c=c,size=8.2)
    p.label(1.2,317,'d')
    p.txt(42,317,'Cumulative regret over 30,000 steps',weight='bold',size=8.75)
    p.txt(366,317,'Mean ± SD',ha='right',c=MUTE,size=8.3)
    ax=p.ax(42,326,242,55,grid='x')
    ax.set(xlim=(0,18200),xticks=[0,5000,10000,15000],
           xticklabels=['0','5,000','10,000','15,000'],ylim=(2.5,-.5),yticks=[])
    ax.spines['left'].set_visible(False)
    for j,B in enumerate(budgets):
        cy=326+(j+.5)*55/3
        p.txt(19,cy,str(B),ha='center',weight='bold',size=8.5)
        for arm,dy in [('burst',-.233),('uniform',.233)]:
            r=info[(info.B==B)&(info.arm==arm)].iloc[0]
            c,m,*_=STYLES[arm]
            if B==75 and arm=='uniform':
                assert np.isclose(r.sd,87.48884585698251)
            intervals(ax,r.regret,j+dy,r.regret-r.sd,r.regret+r.sd,c,m,ms=3.7,caps=1.95)
            p.txt(366,cy+dy*55/3,f'{r.regret:,.0f} ± {r.sd:,.0f}',ha='right',c=c,size=8.1)
    p.save('Fig9')

if __name__=='__main__':
    draw()

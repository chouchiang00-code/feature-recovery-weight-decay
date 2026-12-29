"""Preserve complementary evidence without displacing the six primary comparisons."""
import numpy as np
from paths import DATA,DER,D,get
from style import (Plate,INK,MUTE,BLUE,ORANGE,GREEN,PLUM,LINE,GRID,LIGHT,TEAL_PALE,
                   RULE,DOT,ZERO,STYLES,logticks,pct,intervals,mark,note,paperbox)

def s1():
    p=Plate(295)
    p.label(1.2,8,'a')
    p.label(185,8,'b')
    p.txt(104,8,'Fixed sampling',ha='center',weight='bold',size=9)
    p.txt(292,8,'Scalar feedback',ha='center',weight='bold',size=9)
    a=p.ax(35,21,135,80,'y')
    u=np.unique(np.r_[np.linspace(.0001,.03,500),.01/1.5])
    a.plot(1000*u,np.maximum(0,1.5-.01/u),lw=1.5,c=INK)
    a.axvline(10/1.5,c=MUTE,lw=.9,ls=RULE)
    note(a,8,1.19,r'$u_c$',size=8.7)
    a.set(xlim=(0,30),ylim=(-.09,1.34),yticks=[0,.5,1],yticklabels=['0','0.5','1'],
          xlabel=r'Rate $u$ ($\times 10^{-3}$)',ylabel=r'Optimum $w^*$')
    b=p.ax(226,21,134,80)
    sc=np.sqrt(.5)
    def field(z,r):
        return ((1.5-z*z)*r-.01)*z*1000
    for lo,hi,rate,c in [(0,sc,.004,MUTE),(sc,1.18,.03,GREEN)]:
        z=np.linspace(lo,hi,300)
        b.plot(z,field(z,rate),c=c,lw=1.5)
    b.axhline(0,c=LINE,lw=.65)
    b.axvline(sc,ls=DOT,c=MUTE,lw=.85)
    mark(b,sc,field(sc,.004),c=MUTE,ms=5.3,open=True,mew=1.05)
    mark(b,sc,field(sc,.03),c=GREEN,ms=5.3)
    mark(b,[0,np.sqrt(1.5-.01/.03)],[0,0],c=INK,ms=4.2)
    note(b,sc-.05,13.9,r'$s_c$',ha='right')
    note(b,.32,3.6,r'$u_-$',ha='center')
    note(b,.95,13.7,r'$u_+$',ha='center',c=GREEN)
    b.set(xlim=(-.055,1.22),ylim=(-10,17.5),xticks=[0,.4,.8,1.2],xticklabels=['0','0.4','0.8','1.2'],
          yticks=[-10,0,10],xlabel=r'Factor $s$',ylabel=r'Drift $ds/dt$ ($\times 10^{-3}$)')
    p.rule(1,135,369)
    p.label(1.2,146,'c')
    p.txt(36,146,'First greedy trigger in the unpaired fixed-gate runs',weight='bold',size=9)
    t=get(DER/'first_preaction_trigger.csv')
    c=p.ax(36,162,213,103)
    u=np.linspace(0,.64,200)
    c.fill_between(u,-u,0,fc='#EFF5F8',lw=0)
    c.plot(u,-u,c=INK,lw=.9)
    c.axvline(.5,ls=RULE,c=INK,lw=.9)
    mark(c,t.w,t.b,'o',BLUE,ms=2.7,open=True,mew=.6)
    w_ridge=D['exp2_ablation']['fixed_gate_diagnostic']['blind_mean_field_ridge_w']
    mark(c,w_ridge,-.5,'D',INK,ms=4.9)
    c.set(xlim=(0,.64),ylim=(-.62,0),xticks=[0,.2,.4,.6],xticklabels=['0','0.2','0.4','0.6'],
          yticks=[-.6,-.4,-.2,0],yticklabels=['−0.6','−0.4','−0.2','0'],
          ylabel=r'Pre-action bias $b$',xlabel=r'Pre-action coefficient $w$')
    note(c,.285,-.065,r'$Q(+1)>0$',ha='center')
    note(c,.118,-.52,r'$Q(+1)\leq0$',ha='center')
    p.key(260,176,'Trigger state',BLUE,'o',open=True,span=10)
    p.key(260,192,'Ridge equilibrium',INK,'D',span=10)
    p.key(260,208,r'$w=0.5$',INK,None,ls=RULE,span=10)
    p.key(260,224,r'$b=-w$',INK,None,ls='-',span=10)
    p.txt(261,245,'288 of 300 runs',weight='bold',size=8.6)
    p.txt(261,257,r'triggered at $w<0.5$',size=8.5)
    p.save('S1')

def s2():
    z=get(DATA/'table3_commitment.csv')
    co=D['exp3_commitment']
    p=Plate(283)
    p.label(1.2,8,'a')
    p.txt(35,8,'Commitment and first crossing',weight='bold',size=9)
    a=p.ax(35,23,199,87,grid='y')
    sel=z.T0>0
    x=z.T0[sel].values/1000
    c0=co['ols_intercept_T0_ge_5000']/1000
    slope=co['ols_slope_T0_ge_5000']
    ref=co['theoretical_slope']
    a.plot(x,c0+slope*x,c=INK,lw=1.4)
    a.plot(x,z.recovery_time_median[1]/1000+ref*(x-5),c=ORANGE,lw=1.2,ls=RULE)
    for r in z.itertuples():
        intervals(a,r.T0/1000,r.recovery_time_median/1000,r.recovery_time_q25/1000,
                  r.recovery_time_q75/1000,BLUE,'o','y',open=r.T0==0,ms=4.2)
    a.set(xlim=(-1.7,42),ylim=(-.6,21),xticks=[0,5,10,20,30,40],yticks=[0,5,10,15,20],
          xlabel=r'Commitment $T_0$ (10³ steps)',ylabel='Time to cross (10³ steps)')
    p.key(246,32,'Median and IQR',BLUE,'o',span=13)
    p.key(246,47,'Excluded from fit',BLUE,'o',True,span=13)
    p.key(246,67,f'Fit  {slope:.3f}',INK,None,ls='-')
    p.key(246,82,f'Theory  {ref:.3f}',ORANGE,None,ls=RULE)
    p.txt(246,99,'Theory anchored',size=8.25,c=MUTE)
    p.txt(246,110,r'at $T_0=5{,}000$',size=8.25,c=MUTE)
    p.rule(1,144,369)
    p.label(1.2,157,'b')
    p.label(195,157,'c')
    p.txt(35,157,'B = 150',weight='bold',size=9)
    p.txt(226,157,'B = 300',weight='bold',size=9)
    p.key(81,157,'Burst',BLUE,'o',ls='-',span=13)
    p.key(130,157,'Uniform',ORANGE,'s',ls=RULE,span=13)
    p.key(270,157,'Burst',BLUE,'o',ls='-',span=13)
    p.key(319,157,'Uniform',ORANGE,'s',ls=RULE,span=13)
    sched=get(DER/'schedules.csv')
    for j,B in enumerate((150,300)):
        a=p.ax(35+j*180,180,146,71)
        off=int(sched[(sched.B==B)&(sched.arm=='burst')].n_off.iloc[0])
        a.axhline(.5,c=INK,lw=.72,ls=DOT,zorder=2)
        a.axvline(off/1000,c=LINE,lw=.88,ls=RULE,zorder=1)
        p.txt(35+j*180,171,f'Burst ends at step {off:,}',size=8.2,c=MUTE)
        for arm in ('burst','uniform'):
            t=D['exp4_schedules']['time_series'][f'B{B}_{arm}']
            x=np.array(t['steps'])
            c,m,ls,fill=STYLES[arm]
            for use in ((x<off,x>off) if arm=='burst' else (x>=0,)):
                a.fill_between(x[use]/1000,np.array(t['q25'])[use],np.array(t['q75'])[use],
                               facecolor=fill,lw=0)
                a.plot(x[use]/1000,np.array(t['q50'])[use],color=c,ls=ls,lw=1.2,
                       marker=m,ms=2.7,mew=.6,markevery=47,zorder=3)
        a.set(xlim=(-.3,30.4),ylim=(-.06,1.53),xticks=[0,10,20,30],yticks=[0,.5,1,1.5],
              yticklabels=['0','0.5','1','1.5'])
        if j==0: a.set_ylabel(r'Coefficient $w$')
    p.txt(197,273,'Steps since task switch (10³)',ha='center',size=8.8)
    p.save('S2')

def s3():
    p=Plate(288)
    p.label(1.2,8,'a')
    p.label(188,8,'b')
    p.txt(106,8,'Single action',ha='center',weight='bold',size=9)
    p.txt(290,8,'Unequal probing windows',ha='center',weight='bold',size=9)
    a=p.ax(40,40,133,77,'y')
    b=p.ax(224,40,137,77)
    f=get(DATA/'table5_multifeature.csv')
    ref=f.mf_crossing_steps.iloc[0]
    a.axhline(ref,ls=RULE,c=INK,lw=.9)
    logticks(a,'x',f.D.tolist(),[str(x) for x in f.D])
    intervals(a,f.D.values,f.crossing_time_median.values,f.crossing_time_q25.values,
              f.crossing_time_q75.values,BLUE,'o','y',caps=2.4)
    a.set(xlim=(.65,96),ylim=(920,1240),yticks=[950,1050,1150,1250],
          ylabel='Steps to crossing',xlabel=r'Feature dimension $D$ (log scale)')
    p.key(35,24,'Median',BLUE,'o',span=9)
    p.key(90,24,'Fixed rate',INK,None,ls=RULE,span=14)
    seq=get(DATA/'table6a_sequential_matched.csv')
    for i,(k,c,m) in enumerate([('fixed_1500',INK,'o'),('geometric_prop6',GREEN,'D')]):
        z=seq[seq.schedule==k]
        mark(b,z.position+(-.165 if i==0 else .165),z.crossed_rate,m,c,4.15,open=i==0,mew=1)
    pct(b,'y',ticks=(0,.25,.5,.75,1))
    b.set(xlim=(.5,8.5),xticks=[1,2,4,6,8],xlabel='Fault position',ylabel='Ever crossed (%)')
    p.key(215,24,'12,000',INK,'o',True,span=9)
    p.key(280,24,'13,801 steps',GREEN,'D',span=9)
    p.rule(1,151,369)
    p.label(1.2,164,'c')
    p.label(188,164,'d')
    p.txt(105,164,'Threshold scan',ha='center',weight='bold',size=9)
    p.txt(289,164,'Schedule comparison',ha='center',weight='bold',size=9)
    p.key(39,180,r'$0.6\,\varepsilon_c$',INK,'o',True,span=9)
    p.key(103,180,r'$1.6\,\varepsilon_c$',GREEN,'D',span=9)
    p.key(225,180,'Burst',BLUE,'o',span=9)
    p.key(289,180,'Uniform',ORANGE,'s',span=9)
    scan=get(DATA/'table8_sensitivity.csv')
    for i,keys in enumerate([('rec_below_eps_c','rec_above_eps_c'),('burst_ever_crossed','uniform_ever_crossed')]):
        ax=p.ax(40+184*i,194,133,64)
        pct(ax,pad=.07)
        for j,z in scan.iterrows():
            x,y=z[keys[0]],z[keys[1]]
            ax.plot([x,y],[j,j],color='#A9B6BE',lw=.7)
            mark(ax,x,j,'o',BLUE if i else INK,ms=4.0,open=(i==0),mew=.95)
            mark(ax,y,j,'s' if i else 'D',ORANGE if i else GREEN,4.0)
        ax.set(ylim=(3.52,-.52),yticks=[0,1,2,3],yticklabels=['Base','S1','S2','S3'],
               xlabel='Attained at T (%)' if not i else 'Ever crossed (%)')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
    p.save('S3')

def s4():
    p=Plate(358)
    p.label(1.2,8,'a')
    p.txt(25,8,r'Independent follow-up at $r=1$   (512 runs per row)',weight='bold',size=9)
    p.txt(16,27,r'$\lambda$',ha='center')
    p.txt(47,27,r'$s_0$',ha='center')
    f=get(DER/'followup_r1.csv').sort_values(['lam','s0']).reset_index(drop=True)
    rows=np.arange(9)+np.repeat([0,.4,.8],3)
    top=38; h=109
    def mapped(y):
        return top+h*(y+.5)/9.8
    for j in range(9):
        z=f.iloc[j]
        if j%3==1:
            p.txt(16,mapped(rows[j]),f'{z.lam:g}',ha='center',weight='bold',size=8.45)
        if j in (3,6):
            p.rule(2,mapped(rows[j]-.7),369,lw=.62)
        p.txt(47,mapped(rows[j]),f'{z.s0:g}',ha='center',size=8.3)
    for j,(column,word,c,m) in enumerate([('burst_count','By withdrawal',INK,'o'),
               ('horizon_count','By 30,000',BLUE,'D'),('final_count','Above at 30,000',PLUM,'s')]):
        left=66+j*89
        p.txt(left+38,27,word,ha='center',weight='bold',size=8.15)
        a=p.ax(left,top,54,h,'x')
        a.set(xlim=(0,512),xticks=[0,256,512],ylim=(9.3,-.5),yticks=[])
        a.spines['left'].set_visible(False)
        for i,y in enumerate(rows):
            v=int(f[column].iloc[i])
            a.plot([0,v],[y,y],lw=.75,color=LINE)
            mark(a,v,y,m,c,ms=3.8,open=j==0)
            p.txt(left+77,mapped(y),str(v),ha='right',size=8.2)
    p.txt(351,27,'Late',ha='center',weight='bold',size=8.15)
    for i,y in enumerate(rows):
        p.txt(351,mapped(y),f"+{int(f.late_only_count.iloc[i])}",ha='center',c=BLUE,size=8.2)
    p.txt(190,170,'Runs per setting',ha='center',size=8.6)
    p.rule(1,181,369)
    p.label(1.2,193,'b')
    p.txt(25,193,'Equal expected probes at step 15,000',weight='bold',size=8.85)
    p.key(198,193,'Fixed',INK,'o',True,span=9)
    p.key(262,193,'Geometric',GREEN,'D',span=10)
    pos=get(DER/'positions.csv')
    for j,(k,label) in enumerate([('by_horizon','Ever crossed'),('final','Above at step 15,000')]):
        left=35+j*185
        p.txt(left+70,212,label,ha='center',weight='bold',size=8.65)
        a=p.ax(left,223,139,105)
        a.set(ylim=(8.6,.4),yticks=np.arange(1,9))
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y',length=0)
        pct(a,ticks=(0,.25,.5,.75,1))
        for i,z in pos.iterrows():
            u=z['fixed_'+k]/200
            v=z['geometric_'+k]/200
            a.plot([u,v],[i+1,i+1],c=LINE,lw=.94)
            close=abs(u-v)<.035
            mark(a,u,i+1,'o',INK,6.5 if close else 4.3,open=True,mew=.9)
            mark(a,v,i+1,'D',GREEN,2.1 if close else 3.55,mew=.7)
            if close:
                note(a,u+.07,i+1,f'{100*u:g} / {100*v:g}',size=8.1,c=MUTE)
        if j==0: a.set_ylabel(r'Position $k$')
    p.txt(196,349,'Fraction of runs (%)',ha='center',size=8.65)
    p.save('S4')

def draw():
    for fn in (s1,s2,s3,s4):
        fn()
if __name__=='__main__':
    draw()


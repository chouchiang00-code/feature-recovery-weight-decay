"""Analytic dynamics, observed retention and first-order predictions."""
from article_style import *
def threshold():
    p=Page('Fig1',235,'Why sampling can fail to restore a feature',
      'Correction occurs on a pull; decay acts on every update. For the balanced depth-three example the maximum rate makes a factor grow above 0.05667 and shrink just below it. At 0.12 an early pulse retains all 512 histories. At 0.04 none of three schedules retains a history.')
    d=p.csv('product_certificates',MAIN).set_index('case')
    runs=p.csv('product_summary',MAIN)
    row=d.loc['d3']; small=d.loc['d3_small']; assert row.d==3 and row.u0==.00625 and row.u1==.1
    floor=brentq(lambda s:row.u1*s*(1.5-s**3)-row.lam,0,.15)
    assert abs(floor-row.seed_floor)<1.e-10 and small.seed_floor==row.seed_floor
    a0,b0=(small.w0**(1./3),row.w0**(1./3))
    p.heading(1,7,'a','How a decision changes the next update')
    # Diagram of the actual dependencies, not a simulated action trace.
    for x,w,txt,clr,ink in [(2,73,'Action scores',LIGHT,C),(98,71,'Choose action',LIGHT,C),
                            (198,76,'Reward error',ICE,B),(295,74,'Update weights',ICE,B)]:
        p.rect(x,28,w,21,clr)
        p.text(x+w/2,38.5,txt,ink,'center',8.25,True)
    for x,X in [(76,96),(170,196),(275,293)]:arrow(p.o,x,38.5,X,38.5,B if x>100 else M)
    p.text(237,20,'Only on a risky pull',B,'center',8.2)
    p.rule(182,26,182,33,B,.63)
    p.rule(182,25,290,25,B,.63)
    p.rule(290,25,290,33,B,.63)
    p.rule(332,49,332,70,M,.84);p.rule(332,70,38,70,M,.84)
    arrow(p.o,38,70,38,50,M,.84)
    p.text(88,60,'Next round',M,'center')
    p.text(223,60,'Weight decay on every round',R,'center',8.2,True)
    arrow(p.o,282,59,306,49.5,R,1,7)
    p.heading(1,88,'b','Growth while blind')
    p.heading(195,88,'c','Recovery at equal cost')
    p.key(4,103,'Maximum',B,None,'-',15)
    p.key(83,103,'Baseline',R,None,DASH,15)
    a=p.ax(36,115,139,90)
    a.set(xlim=(0,.15),ylim=(-.0096,.0158),xticks=[0,.04,.08,.12,.15],
          xticklabels=['0','.04','.08','.12','.15'],yticks=[-.008,0,.008],yticklabels=['−.008','0','.008'],xlabel='Common factor size',ylabel='Relative growth rate')
    a.axvspan(0,floor,fc=SAND,lw=0,zorder=-1);zero(a);a.axvline(floor,color=M,lw=.78,ls=DOT)
    x=np.unique(np.r_[np.linspace(0,.15,501),floor,a0,b0])
    rates={'factor':x}
    for k,u,c,l in [('maximum',row.u1,B,'-'),('baseline',row.u0,R,DASH)]:
        y=u*x*(1.5-x**3)-row.lam;rates[k]=y;curve(a,x,y,c,l,1.6)
    point(a,floor,0,C,'D',5.6)
    for u in [a0,b0]:point(a,u,row.u1*u*(1.5-u**3)-row.lam,B,'o',5.3,True)
    note(a,.004,.0128,'Threshold',M)
    note(a,.004,.0094,f'{floor:.5f}',C,bold=True)
    arrow(a,.036,.0076,floor-.0015,.001,M,.7,6)
    p.datafile('growth',rates)
    p.text(196,104,'Schedule',M,fs=8.1)
    for x,v in [(290,b0),(343,a0)]:p.text(x,104,f'Start {v:.2f}',M,'center',8.1)
    p.rule(195,113,369,113,M,.65)
    take=[]
    for i,k in enumerate(['early','late','uniform']):
        y=130+i*30; col,m,ls=STYLE[k]
        p.text(196,y,['Early','Late','Uniform'][i],C,fs=8.15)
        xx=231
        p.rule(xx,y+7,xx+29,y+7,M,.6);p.rule(xx,y+7,xx,y-7,M,.6)
        for j in range(2):
            high=i==j
            ht=7 if i==2 else 14 if high else 0
            X=xx+j*14.5
            if ht:p.rect(X,y+7-ht,14.5,ht,mix(col,.19))
            p.rule(X,y+7-ht,X+14.5,y+7-ht,col,1.35)
        if i<2:p.rule(xx+14.5,y-7,xx+14.5,y+7,col,1.15)
        for j,(case,x) in enumerate([('d3',290),('d3_small',343)]):
            t=runs[(runs.case==case)&(runs.arm==k)].iloc[0]
            assert t.n==512 and abs(t.cost-819.09375)<1e-6
            p.text(x,y,f'{int(t.hold_n)}/{int(t.n)}',B if t.hold_n else C,'center',8.8,t.hold_n>0)
            take.append(dict(case=case,start=d.loc[case].w0**(1/3),schedule=k,steps=int(t.window),cost=.01*t.cost,retained=int(t.hold_n),trials=int(t.n),wilson_low=t.hold_lo,wilson_high=t.hold_hi))
        if i<2:p.rule(195,y+15,369,y+15,GRID,.56)
    p.rule(195,206,369,206,M,.65)
    p.text(282,218,'Histories retaining both decisions',M,'center',8.2)
    p.datafile('retention',take);p.save()

def geometry():
    p=Page('Fig2',319,'Contact, withdrawal and the price of waiting',
           'The balanced two-factor trajectory first touches the decision line when the feature reaches 0.5841. The baseline after a small extension leads to the informative state. Waiting 120 time units raises contact cost from 1.691 to 1.781.')
    d=p.csv('policy_trajectories'); a=p.csv('policy_contact'); u=p.csv('waiting_contact')
    m=p.json(CHECK/'policy_numerics.json')['Fig1']; tc=m['t_star']; tf=m['fixed_time'];wc=m['w_star']
    p.datafile('paths',d);p.datafile('contact',a);p.datafile('wait',u)
    p.heading(1,7,'a','Two attracting policies');p.heading(194,7,'b','A moving target')
    p.key(2,22,'Baseline',R,None,DASH,14)
    p.key(67,22,'Maximum',B,None,'-',14)
    p.key(137,22,'After withdrawal',T,None,DD,14)
    p.key(239,22,'Contact',C,'D',None,10,False)
    p.key(301,22,'Fixed target',K,'o',None,10)
    ax=p.ax(38,35,139,92,None)
    ax.set(xlim=(-.055,1.2),ylim=(-.83,.44),xticks=[0,.3,.6,.9,1.2],xticklabels=['0','.3','.6','.9','1.2'],
           yticks=[-.6,-.3,0,.3],yticklabels=['−.6','−.3','0','.3'],xlabel=r'Feature coefficient $w$',ylabel=r'Intercept $b$')
    x=np.linspace(0,1.2,400)
    ax.fill_between(x,-.83,-x,where=x<=.83,color=SAND,lw=0)
    ax.fill_between(x,-x,x,color=MINT,lw=0)
    ax.fill_between(x,x,.44,where=x<=.44,color=LIGHT,lw=0)
    for s in (1,-1):curve(ax,x,s*x,M,DOT,.84)
    note(ax,.004,.377,'Both risky',M,fs=8)
    note(ax,.817,.335,'Correct',T,'center',8.25,True)
    note(ax,.28,-.715,'Blind',R,'center',8.25,True)
    note(ax,.432,-.286,r'$b=-w$',M,'center',8.1,rotation=-33)
    for k,c,l,pairs in [('baseline',R,DASH,[(35,135)]),('cap',B,'-',[(11.6,14.8)]),('active_limit',T,DD,[(.46,1.06),(20,65)])]:
        s=d[d.path==k]
        curve(ax,s.w,s.b,c,l,1.48)
        for t0,t1 in pairs:
            xs=np.interp([t0,t1],s.t_in_phase,s.w);ys=np.interp([t0,t1],s.t_in_phase,s.b)
            arrow(ax,xs[0],ys[0],xs[1],ys[1],c,.95,7.4)
    point(ax,.0064,-.25,C,'o',4.4);note(ax,.036,-.289,'Start',C)
    point(ax,0,-.65,R,'o',5.0);point(ax,m['active_w'],m['active_b'],T,'o',5.5)
    point(ax,wc,-wc,C,'D',5.3)
    a1=p.ax(221,35,142,92)
    a1.set_ylabel('Coefficient or target')
    a1.set(xlim=(0,21.1),ylim=(-.028,1.01),xticks=[0,5,10,15,20],
           yticks=[0,.3,.6,.9],yticklabels=['0','.3','.6','.9'],xlabel=r'Rescaled time $t$')
    a1.axhline(.65,color=M,ls=DOT,lw=.83)
    r1=a[a.t<=tc+1.e-10];r2=a[a.t>=tc-1.e-10]
    curve(a1,r1.t,r1.moving_boundary,C,lw=1.35)
    curve(a1,r1.t,r1.coefficient,B,lw=1.56)
    curve(a1,r2.t,r2.coefficient,B,DASH,1.15)
    point(a1,tc,wc,C,'D',5.2);point(a1,tf,.65,K,'o',4.75,True)
    note(a1,.4,.915,'Contact at 18.03',C,bold=True)
    note(a1,.4,.795,'Fixed at 18.72',M)
    note(a1,6.8,.37,r'$-b(t)$',C,'center')
    note(a1,6.4,.13,r'$w(t)$',B,'center')
    curve(a1,[tc,tc],[0,wc],M,DOT,.7)
    p.heading(1,169,'c','Loss at the original cost');p.heading(194,169,'d','Cost to restore contact')
    p.key(1.5,184,'Total',C,None,'-',15)
    p.key(56,184,'Feature',B,None,DASH,15)
    p.key(120,184,'Intercept',R,None,DD,15)
    p.text(284,184,'Pulse after a baseline wait',M,'center')
    a2=p.ax(38,197,139,89)
    a2.set(xlim=(0,120),ylim=(0,.100),yticks=[0,.03,.06,.09],yticklabels=['0','.03','.06','.09'],xticks=[0,30,60,90,120],xlabel='Time at baseline',ylabel='Loss in score')
    for k,c,l in [('score_gap',C,'-'),('w_gap',B,DASH),('b_gap',R,DD)]:curve(a2,u.wait,u[k],c,l,1.48)
    note(a2,118,.096,'0.088',C,'right',8.2,True)
    a3=p.ax(221,197,142,89)
    a3.set_ylabel('Contact cost')
    a3.set(xlim=(-3,123),ylim=(1.675,1.802),xticks=[0,30,60,90,120],yticks=[1.69,1.72,1.75,1.78],xlabel='Time at baseline')
    curve(a3,u.wait,u.cost,B,'-',1.6);point(a3,[0,120],u.cost.iloc[[0,-1]],B,'o',4.5)
    a3.axhline(u.cost.iloc[0],color=M,lw=.7,ls=DOT)
    note(a3,2,1.718,'1.691',C)
    note(a3,120,1.792,'1.781',B,'right',8.25,True)
    note(a3,5,1.778,'+5.33%',B,fs=9.15,bold=True)
    p.save()

def calibration():
    p=Page('Fig4',347,'Retention relative to target and to uniform exploration',
        'Each row shows observed retention minus the nominal level with a pointwise Wilson interval. At 90 percent, 15 of the 16 intervals cover the target. Paired gains over equal-cost uniform exploration are largest for the depth-three and depth-four products.')
    d=p.csv('policy_retention'); cal=p.csv('calibration',CTRL)
    assert len(d)==16 and len(cal)==36
    p.heading(1,7,'a','Error relative to target')
    p.heading(249,7,'b','Gain at 90%')
    p.text(2,24,'Model',M,fs=8.2,bold=True);p.text(61,24,'Step',M,'center',8.2,True)
    p.text(308,24,'Pulse minus uniform',M,'center',8.2,True)
    cols=[(103,.1),(159,.5),(215,.9)]
    for x,q in cols:p.text(x,24,f'{q:.0%}',C,'center',8.25,True)
    p.rule(1,32,369,32,M,.64)
    y=32;info=[]; rh=12.65; heights=[]
    for i,(family,g) in enumerate(d.groupby('family',sort=False)):
        p.rect(1,y,368,14,LIGHT)
        msg=['Product factors','Identical tanh units','Unequal tanh units  (extrapolation)'][i]
        p.text(3,y+7,msg,C,fs=8.22,bold=True);p.text(367,y+7,f'{int(g.n.iloc[0])} histories per setting',M,'right',8.05)
        y+=14;start=y
        for j,r in enumerate(g.itertuples()):
            Y=y+rh/2; y+=rh
            mn=r.model if family!='asymmetric' else 'rho_'+str(float(r.model))
            name={'d2':'d = 2','d2_unequal':'d = 2*','d3':'d = 3','d4':'d = 4','tanh16':'r = 16','tanh32':'r = 32'}.get(r.model)
            if i==2:name=fr'$\rho$ = {float(r.model):g}'
            p.text(2,Y,name,fs=8.15)
            p.text(75,Y,short(r.eta),M,'right',8.12)
            q=cal[(cal.protocol==family)&(cal.model==mn)&(cal.eta==r.eta)]
            assert len(q)==(1 if i==2 else 3) and q[q.p==.9].held.iloc[0]==r.pulse_n
            for x,nom in cols:
                sub=q[q.p==nom]
                if sub.empty:
                    p.text(x,Y,'–',M,'center',8.6)
                    continue
                a=sub.iloc[0]
                mid,lo,hi=100*(np.array([a.observed,a.lo,a.hi])-nom)
                inside=lo<=0<=hi
                col=B if inside else R
                def X(v):return x+v*2.72
                p.rule(X(lo),Y,X(hi),Y,col,1.08)
                for xv in (X(lo),X(hi)):p.rule(xv,Y-1.85,xv,Y+1.85,col,.85)
                point(p.o,X(mid),Y,col,'o' if inside else 'D',4.27 if inside else 5.18)
                info.append([family,mn,r.eta,nom,a.n,a.held,a.observed,lo,mid,hi,inside])
            def gain(z):return 254+.875*z
            lo,hi=r.net_pp-r.se_pp,r.net_pp+r.se_pp
            p.rule(gain(lo),Y,gain(hi),Y,T,1.14)
            for xv in (gain(lo),gain(hi)):p.rule(xv,Y-2.35,xv,Y+2.35,T,.9)
            point(p.o,gain(r.net_pp),Y,T,'s',3.4,True)
            p.text(368,Y,f'{r.net_pp:.2f}',T,'right',8.12,False)
            assert abs((r.only_A-r.only_B)/r.n*100-r.net_pp)<1.e-7
        for x,nom in cols:
            if i==2 and nom!=.9:continue
            for k in (-8,0,8):p.rule(x+2.72*k,start,x+2.72*k,y,GRID if k else G,.57 if k else .82,zorder=.15)
        for k in (0,30,60,90):p.rule(gain(k),start,gain(k),y,GRID if k else G,.6 if k else .78,zorder=.15)
        heights.append(y)
    p.rule(1,y,369,y,M,.63)
    for x,nom in cols:
        for k in (-8,0,8):p.text(x+2.72*k,y+8,['−8','0','8'][int(k/8+1)],M,'center',8)
    for k in (0,30,60,90):p.text(gain(k),y+8,str(k),M,'center',8)
    p.text(366,y+8,'pp',M,'right',8)
    p.text(159,y+21,'Observed minus target (percentage points)',C,'center',8.25)
    p.key(2,318,'95% Wilson interval',B,'o','-',15,False)
    p.key(107,318,'Target outside interval',R,'D',None,12,False)
    p.key(226,318,'Gain ± 1 paired SE',T,'s','-',14,True)
    p.text(1.5,337,'* Unequal factors',M)
    p.text(105,337,'–  Target not tested',M)
    p.text(226,337,'pp = percentage points',M)
    p.datafile('calibration',pd.DataFrame(info,columns=['family','model','step','p','n','retained','rate','lo_pp','observed_minus_target_pp','hi_pp','covered']))
    p.datafile('paired',d);p.save()

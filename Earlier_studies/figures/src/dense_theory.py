"""Boundary geometry, waiting and target calibration. Original model and paired runs."""
from dense_common import *
from scipy.optimize import brentq

def closed(w,b,u,t,lam=.01):
    a=u*1.5-lam
    x=np.exp(-2*a*t)
    return 1/(x/w+(u/a)*(1-x)), -.65+(b+.65)*np.exp(-u*t)
def waiting_table():
    # Same balanced trajectory as Figure 1a. The two nonnegative deficits add to -q.
    star=brentq(lambda t:sum(closed(.0064,-.25,.1,t)),0,40,xtol=1e-13)
    w0,b0=closed(.0064,-.25,.1,star)
    out=[]
    for wait in np.linspace(0,120,121):
        w,b=closed(.0064,-.25,.00625,wait)
        wc,bc=closed(w,b,.1,star)
        t=brentq(lambda h:sum(closed(w,b,.1,h)),0,40,xtol=1e-13)
        out.append(dict(wait=wait,pulse_time=t,w_gap=w0-wc,b_gap=b0-bc,score_gap=-wc-bc,
                        cost=.09375*t,additional_cost_pct=100*(t/star-1)))
    df=pd.DataFrame(out)
    assert np.allclose(df.score_gap,df.w_gap+df.b_gap) and np.all(np.diff(df.cost)>0)
    df.to_csv(DER/'waiting_contact.csv',index=False,float_format='%.13g',lineterminator='\n')
    return csv(DER,'waiting_contact')
def boundary():
    d=csv(DER,'policy_trajectories')
    cc=csv(DER,'policy_contact')
    u=waiting_table()
    meta=loadmeta(CHECK/'policy_numerics.json')['Fig1']
    tc=meta['t_star']; tf=meta['fixed_time']; x0=meta['w_star']
    assert abs(u.cost.iloc[0]-meta['cost'])<1.e-10
    p=Sheet(342)
    p.heading(1,6,'a','Greedy decisions')
    p.heading(195,6,'b','Moving and fixed targets')
    p.key(2,21,'Baseline',R,None,ls=RULE,span=13,size=8)
    p.key(60,21,'Cap',B,None,ls='-',span=13,size=8)
    p.key(101,21,'After release',G,None,ls=ZERO,span=13,size=8)
    p.key(201,21,'Target  −b',T,None,ls='-',span=13,size=8)
    p.key(276,21,'Slope  w',B,None,ls='-',span=13,size=8)
    ax=p.ax(33,33,146,113)
    ax.set(xlim=(-.055,1.19),ylim=(-.82,.435),xticks=[0,.3,.6,.9],
        yticks=[-.6,-.3,0,.3],xlabel=r'Feature coefficient $w$',ylabel=r'Intercept $b$')
    x=np.linspace(0,1.19,500)
    ax.fill_between(x,-.82,-x,color='#F8EFE7',lw=0)
    ax.fill_between(x,-x,x,color='#E2F1EB',lw=0)
    ax.fill_between(x,x,.435,color='#E7EDF2',lw=0)
    for s in (1,-1):curve(ax,x,s*x,M,ls=DOT,lw=.8)
    note(ax,.012,.371,'Both risky',c=M,size=7.7)
    note(ax,.807,.338,'Correct policy',c=G,weight='bold',size=8.05,ha='center')
    note(ax,.272,-.744,'Blind',c=R,weight='bold',size=8.1,ha='center')
    note(ax,.292,.211,r'$b=w$',c=M,rotation=38,size=7.55,ha='center')
    note(ax,.351,-.262,r'$b=-w$',rotation=-38,c=M,size=7.55,ha='center')
    for path,c,ls,pairs in [('baseline',R,RULE,[(99,206)]),('cap',B,'-',[(11.3,14.2)]),
                             ('active_limit',G,ZERO,[(.34,.90),(30,69)])]:
        sub=d[d.path==path]
        curve(ax,sub.w,sub.b,c,ls,1.42,zorder=3)
        def st(t):return tuple(np.interp(t,sub.t_in_phase,sub[k]) for k in ('w','b'))
        for s,h in pairs:arrow(ax,st(s),st(h),c,.96,6.7,zorder=4)
    for x,y,c,mk in [(.0064,-.25,T,'o'),(0,-.65,R,'s'),(x0,-x0,B,'D'),
                     (meta['active_w'],meta['active_b'],G,'s')]:
        mark(ax,x,y,mk,c,4.8,edge='white',mew=.60,zorder=6)
    note(ax,.052,-.298,'Start',weight='bold',size=7.9)
    note(ax,.061,-.628,'Trap',c=R,weight='bold',size=7.9)
    note(ax,.494,.036,'Stable policy',c=G,ha='center',size=8.1)
    curve(ax,[.581,.667],[.088,.124],G,lw=.68)
    note(ax,.798,-.699,'Contact',c=B,weight='bold',size=7.95)
    curve(ax,[x0+.034,.78],[-x0-.012,-.683],B,lw=.67)
    a=p.ax(222,33,146,113,grid='y')
    a.set(xlim=(0,21.4),ylim=(-.012,.995),xticks=[0,5,10,15,20],
          yticks=[0,.25,.5,.75,1],yticklabels=['0','.25','.50','.75','1'],xlabel=r'Rescaled time $t$')
    c1=cc[cc.t<=tc+1e-9];c2=cc[cc.t>=tc-1e-9]
    a.axhline(.65,c=M,ls=DOT,lw=.93)
    curve(a,c1.t,c1.moving_boundary,T,lw=1.3)
    curve(a,c1.t,c1.coefficient,B,lw=1.45)
    curve(a,c2.t,c2.coefficient,B,RULE,1.14)
    curve(a,[tc,tc],[0,x0],M,DOT,.73)
    mark(a,tc,x0,'D',B,4.75,edge='white',mew=.58,zorder=6)
    mark(a,tf,.65,'o',T,4.3,open=True,zorder=6)
    note(a,1,.697,r'$M=0.65$',size=7.65,c=M)
    note(a,1,.919,f'Fixed       {tf:.3f}',c=T,size=8)
    note(a,1,.828,f'Moving   {tc:.3f}',c=B,weight='bold',size=8)
    curve(a,[10.1,14.4,tf-.2],[.915,.915,.682],M,lw=.62)
    curve(a,[11.45,13.3,tc-.21],[.823,.823,x0+.035],B,lw=.67)
    note(a,5.6,.142,r'$w(t)$',size=7.9,c=B)
    note(a,3.6,.514,r'$-b(t)$',size=7.9)
    p.rule(1,177,W-1,c=RULELINE)
    p.heading(1,188,'c','Score loss at equal cost')
    p.heading(195,188,'d','Cost of restoring contact')
    p.block(5,200,7,6,B)
    p.num(16,203,'Slope loss',size=7.9,ha='left')
    p.block(80,200,7,6,'#D79058')
    p.num(91,203,'Intercept loss',size=7.9,ha='left')
    p.num(195,203,'Cap after waiting at baseline',size=7.95,c=M,ha='left')
    v=u.iloc[::20]
    a=p.ax(33,215,146,99,grid='y')
    a.bar(v.wait,v.w_gap,width=12.6,color=B,linewidth=0)
    a.bar(v.wait,v.b_gap,width=12.6,bottom=v.w_gap,color='#D79058',linewidth=0)
    for row in v.itertuples():
        note(a,row.wait,row.score_gap+.0065,'0' if not row.wait else minimal(row.score_gap,3),ha='center',size=7.55)
    a.set(xticks=v.wait,yticks=[0,.03,.06,.09],yticklabels=['0','.03','.06','.09'],
          xlim=(-10,130),ylim=(0,.104),xlabel='Wait before pulse',ylabel=r'Loss in $b+w$')
    a=p.ax(224,215,141,99,grid='y')
    a.set(xlim=(-3,125),ylim=(1.682,1.804),yticks=[1.69,1.72,1.75,1.78],xticks=v.wait,
          xlabel='Wait before pulse',ylabel=r'Cost at contact')
    curve(a,u.wait,u.cost,B,lw=1.38)
    a.fill_between(u.wait.to_numpy(),u.cost.to_numpy(),u.cost.iloc[0],color='#E5EFF5',lw=0,zorder=-1)
    a.scatter(v.wait,v.cost,s=11,color=B,edgecolor='white',lw=.45,zorder=3)
    a.axhline(u.cost.iloc[0],lw=.68,color=M,ls=RULE)
    note(a,4,1.785,'Extra at 120',c=M,size=7.85)
    note(a,4,1.771,f'+{u.additional_cost_pct.iloc[-1]:.2f}%',c=B,weight='bold',size=9.3)
    note(a,121,1.792,f'{u.cost.iloc[-1]:.3f}',ha='right',c=B,size=7.9,weight='bold')
    note(a,118,1.701,f'Immediate   {u.cost.iloc[0]:.3f}',ha='right',c=M,size=7.85)
    p.finish('Fig1',['LINE-0CE0F034E8','BENCH-97D9AF11EF','MULTI-D55F9088E9'],'Decision boundary, contact time and the cost of waiting')


def calibration():
    d=csv(DER,'policy_retention')
    cal=csv(AC,'calibration')
    titles=['Products','Identical tanh units','Distinct tanh units, width 16']
    names={'d2':'2 equal','d2_unequal':'2 unequal','d3':'Depth 3','d4':'Depth 4','tanh16':'Width 16','tanh32':'Width 32'}
    p=Sheet(373)
    p.heading(1,6,'a','Retention across target levels (%)')
    p.heading(205,6,'b','Paired results at 90%')
    p.head(120,20,'Pulse target',c=B)
    p.rule(78,26,161,c=B,lw=.64)
    p.num(188,20,'At 90%',c=M,size=7.75)
    p.rule(163,26,212,c=GRAY,lw=.64)
    p.head(257,20,'Pulse − uniform',c=T)
    p.rule(216,26,299,c=GRAY,lw=.64)
    p.head(337,20,'Only one held')
    p.rule(303,26,369,c=GRAY,lw=.64)
    p.head(2,33,'Model',ha='left')
    for x,s in [(63,r'$\eta$'),(92,'10%'),(120,'50%'),(148,'90%'),(175,'Unif.'),(201,'Cost'),
                (257,'Gain ± SE (pp)'),(319,'Pulse'),(352,'Unif.')]:
        p.head(x,33,s,size=7.8,c=B if x in (92,120,148,319) else (R if x in (175,352) else M))
    y=39; rh=12.5
    def axis(v):return 217+80*max(v,0)/95
    scales=[]
    for gi,(fam,a) in enumerate(d.groupby('family',sort=False)):
        p.group(y+6.4,titles[gi],f'{int(a.n.iloc[0])} paired runs per setting',height=12.4)
        y+=12.9
        for j,r in enumerate(a.itertuples()):
            yc=y+rh/2
            model=names.get(r.model,fr'$\rho={r.model}$')
            if fam=='asymmetric':model=fr'$\rho={float(r.model):g}$'
            p.num(2,yc,model,ha='left',size=7.95)
            p.num(75,yc,minimal(r.eta),M,7.85,ha='right')
            mn=r.model if fam!='asymmetric' else 'rho_'+str(float(r.model))
            rows=cal[(cal.protocol==fam)&(cal.model==mn)&(cal.eta==r.eta)]
            assert len(rows)==(1 if fam=='asymmetric' else 3)
            for x,q in zip((92,120,148),(.1,.5,.9)):
                z=rows.loc[rows.p==q]
                if z.empty:
                    p.cell(x,yc,28,rh,'–',PALE)
                    continue
                rec=z.iloc[0]
                if q==.9:assert int(rec.held)==r.pulse_n
                delta=100*(rec.observed-q)
                bg=shade(abs(delta)/5,B if delta>0 else R)
                p.cell(x,yc,28,rh,f'{rec.observed*100:.1f}',bg,7.95,bold=q==.9)
            p.num(175,yc,smallfmt(r.uniform*100),R,7.95)
            p.num(211,yc,f'{r.charge:.2f}',T,7.85,ha='right')
            # Line length encodes the difference, while labels retain uncertainty at small effects.
            p.block(217,yc-5.1,80,10.2,'#F2F6F8')
            p.block(217,yc-5.1,axis(r.net_pp)-217,10.2,'#A5CDDF')
            p.num(257,yc,f'{signed(r.net_pp,2)} ± {r.se_pp:.2f}',T,7.8)
            p.num(319,yc,str(r.only_A),B)
            p.num(352,yc,str(r.only_B),R)
            assert abs((r.only_A-r.only_B)/r.n*100-r.net_pp)<1e-7
            scales.append(r)
            if j<len(a)-1:
                p.rule(1,y+rh,76,c='#DCE6EB',lw=.42)
                p.rule(163,y+rh,W-2,c='#DCE6EB',lw=.42)
            y+=rh
        y+=1.25
    p.rule(1,y,W-1,c=RULELINE)
    p.num(3,y+8,'Pulse minus target (pp)',M,7.8,ha='left')
    p.grad(101,y+5.5,60,'−5','0','+5')
    p.num(184,y+8,'–   Target not tested',M,7.8,ha='left')
    p.num(368,y+8,'Bar scale  0–95 pp',M,7.8,ha='right')
    p.heading(1,306,'c','Pulse retention and 95% Wilson intervals')
    p.num(367,306,'Target 90%',M,7.9,ha='right')
    # Each interval aligns with the corresponding row in the table, in reading order.
    ax=p.ax(32,318,333,41,grid=None)
    ax.set(ylim=(83.6,95.2),xlim=(.45,16.55),yticks=[84,90,95],yticklabels=['84%','90%','95%'],xticks=[])
    ax.spines['bottom'].set_visible(False)
    ax.axhline(90,c=M,ls=RULE,lw=.86)
    for v in (6.5,10.5):ax.axvline(v,c=RULELINE,lw=.63)
    for j,r in enumerate(scales):
        c=B if r.pulse_lo<=.90<=r.pulse_hi else R
        ax.errorbar(j+1,100*r.pulse,yerr=[[100*(r.pulse-r.pulse_lo)],[100*(r.pulse_hi-r.pulse)]],
                    color=c,marker='o' if c==B else 'D',markersize=3.6,lw=.97,capsize=2.45,capthick=.78)
    for v,s in [(3.5,'Products'),(8.5,'Identical tanh'),(13.5,'Distinct tanh')]:
        p.num(32+333*(v-.45)/16.10,366.3,s,M,7.8)
    p.finish('Fig4',['HEAT-2BEFC736E2','BENCH-FEA01A89E7','BENCH-F72491922E'],'Retention across target probabilities and paired model comparisons')


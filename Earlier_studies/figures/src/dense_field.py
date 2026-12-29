"""Paired comparison and time courses from the observed-feedback records."""
from dense_common import *
def field():
    d=csv(RF,'contrasts');j=csv(RF,'jester_runs');z=csv(RF,'digits_runs')
    p=Sheet(378)
    p.heading(1,6,'a','Jester rating difference from an alarm pulse')
    p.num(W-2,6,'Pulse − comparator',M,7.95,ha='right')
    p.head(1,20,'Comparator',ha='left')
    arms=[('base','Unchanged'),('early','Early pulse'),('uniform','Uniform extra'),
          ('swapped','Exchanged times'),('pause','Pause at alarm'),
          ('release','Reduce at alarm'),('both','Both at alarm'),('lower','Lower decay'),
          ('off','No decay'),('linucb','LinUCB')]
    def row(i):return 33+11.5*i+(2 if i>=4 else 0)+(2 if i>=7 else 0)+(2 if i>=9 else 0)
    for i,(k,label) in enumerate(arms):
        p.num(1.3,row(i),label,ha='left',size=8)
    for i in (4,7,9):p.rule(1,row(i)-6.75,369,c=RULELINE,lw=.43)
    for mi,(m,lab) in enumerate([('fixed','File 1 · fixed'),('shuffle','File 1 · shuffled'),('second','File 2 · fixed')]):
        l=78+mi*98;w=61
        p.head(l+45,20,lab,T,8.1)
        p.rule(l-1,26,l+94,c=RULELINE,lw=.65)
        def xx(t):return l+w*(t+.35)/.55
        for v in (-.3,-.15,0,.15):
            X=xx(v)
            p.rule(X,28,X,147,c=GRAY if v==0 else '#D7E1E6',lw=.73 if v==0 else .43)
        for i,(k,label) in enumerate(arms):
            rev=k=='linucb'
            t=d[(d['mode']==m)&(d.left==(k if rev else 'monitor'))&(d.right==('monitor' if rev else k))]
            assert len(t)==1
            v=t.iloc[0]
            mid,lo,hi=(-v['mean'],-v.hi,-v.lo) if rev else (v['mean'],v.lo,v.hi)
            direct=j[(j['mode']==m)&(j.arm=='monitor')]['mean'].mean()-j[(j['mode']==m)&(j.arm==k)]['mean'].mean()
            assert abs(mid-direct)<1e-9 and -.35<=lo<mid<hi<=.20
            c=B if mid>=0 else R
            y=row(i)
            p.rule(xx(lo),y,xx(hi),c=c,lw=1.23)
            for q in [lo,hi]:p.rule(xx(q),y-1.85,xx(q),y+1.85,c=c,lw=.83)
            mark(p.layer,xx(mid),y,'o' if mid>=0 else 's',c,2.64,open=lo<=0<=hi,mew=.88)
            p.num(l+95,y,signed(mid,3),c,8,ha='right')
        p.tickrow(l,148,w,[-.3,0,.15],[-.35,.2],['−.30','0','+.15'])
    p.num(1,156,'Rating units',M,7.8,ha='left')
    p.key(1,169,'Pulse higher',B,'o',size=7.9,span=10,ms=3.7)
    p.key(75,169,'Pulse lower',R,'s',size=7.9,span=10,ms=3.4)
    p.key(153,169,'Open marker if 95% interval includes zero',M,'o',open=True,size=7.9,span=10,ms=3.6)
    p.rule(1,178,W-1,c=RULELINE)
    p.heading(1,188,'b','Digits recovery across 256 paired histories')
    p.num(368,188,'Follow-up of 5,001 states',M,7.8,ha='right')
    p.head(1,202,'Intervention',ha='left')
    p.head(147,202,'Fraction per run (%)')
    for x,s in [(222,'Mean'),(254,'All'),(286,'Final'),(340,'Reward')]:
        p.head(x,202,s)
    a=[('base','Unchanged'),('early','Early pulse'),('late','Late pulse'),('uniform','Uniform extra'),
       ('lower','Lower decay'),('off','No decay'),('monitor','Alarm pulse'),('pause','Alarm pause'),
       ('release','Alarm reduction'),('both','Alarm, both'),('error','Error pulse'),('error_release','Error reduction')]
    def yy(i):return 215+i*12+(1.8 if i>=6 else 0)+(1.8 if i>=10 else 0)
    for i in (6,10):p.rule(1,yy(i)-6.9,W-1,c=RULELINE,lw=.47)
    def scale(x):return 91+111*x
    for x in (0,.25,.5,.75,1):p.rule(scale(x),209,scale(x),356,c='#D9E3E8',lw=.57)
    for i,(k,lab) in enumerate(a):
        run=z[z.arm==k]
        assert len(run)==256
        y=yy(i)
        p.num(1,y,lab,ha='left',size=8.05)
        q=run.fraction.to_numpy()
        l,a1,m,a3,h=np.quantile(q,[.1,.25,.5,.75,.9])
        p.rule(scale(l),y,scale(h),c=GRAY,lw=1)
        p.rule(scale(a1),y,scale(a3),c='#6697B1',lw=4.15)
        mark(p.layer,scale(m),y,'D',T,4.4,edge='white',mew=.55,zorder=4)
        for x,v in [(222,q.mean()),(254,run.all_states.mean()),(286,run['last'].mean())]:
            p.cell(x,y,32,12,smallfmt(v*100),shade(v,B,maximum=.96),fs=8)
        reward=run.total.mean()
        p.block(309,y-4.95,61,9.9,'#F3F6F6')
        p.block(311 if reward>0 else 309.6,y-4.95,abs(reward)/6600*59,9.9,'#B7D9CE' if reward>0 else '#EBC4AF')
        p.num(366,y,f'{reward:,.0f}'.replace('-','−'),T,8.05,ha='right')
    p.tickrow(91,357,111,[0,25,50,75,100],[0,100])
    p.num(2,365,'Percentiles',M,7.85,ha='left')
    p.num(254,365,'Percent',M,7.8)
    p.num(339,365,'Total payoff',M,7.8)
    # A compact graphical key for between-run quantiles.
    p.rule(3,374,21,c=GRAY,lw=.95)
    p.num(25,374,'10th–90th',M,7.65,ha='left')
    p.rule(81,374,97,c='#6697B1',lw=4.0)
    p.num(102,374,'25th–75th',M,7.65,ha='left')
    mark(p.layer,162,374,'D',T,4.3,edge='white',mew=.45)
    p.num(170,374,'Median',M,7.65,ha='left')
    p.num(368,374,'All = uninterrupted qualification',M,7.65,ha='right')
    p.finish('Field',['BENCH-F72491922E','HEAT-2BEFC736E2','BENCH-FEA01A89E7'],'Rating contrasts, per-run distributions and retention at two assessment criteria')


def trajectories():
    j=csv(RF,'jester_curve');d=csv(RF,'digits_curve')
    a=j[j['mode']=='fixed'].pivot(index='t',columns='arm',values='mean')
    v=d.groupby(['metric','arm','t'])['mean'].mean().unstack('arm')
    t=a.index.to_numpy();x=v.loc['half_gap'].index.to_numpy()
    assert t[-1]==19181 and np.array_equal(x,np.arange(0,17001,250))
    p=Sheet(415)
    fine=(0,(1.3,1.7));wide=(0,(5,2.6));dash=(0,(4,1.9,1.1,1.9))
    js=[('base','Unchanged',M,'o',fine),('monitor','Pulse',B,'o','-'),
        ('release','Reduce',R,'s',wide),('off','No decay',G,'^',dash),
        ('linucb','LinUCB',P,'D','-')]
    ds=[('early','Early pulse',B,'o','-'),('uniform','Uniform',R,'s',wide),
        ('off','No decay',G,'^',dash),('both','Both at alarm',P,'D',fine)]
    p.heading(1,6,'a','Jester shortfall (thousands)')
    p.heading(190,6,'b','Rating gain per user')
    for i,(_,lab,c,m,ls) in enumerate(js):
        p.key((2,83,140,210,294)[i],20,lab,c,m,open=i in (0,2,4),ls=ls,ms=3.6,span=17,size=7.95)
    def series(ax,xx,yy,c,m,ls,i):
        curve(ax,xx,yy,c,ls,lw=1.23,marker=m,mec=c,mfc='white' if i%2==0 else c,
              mew=.78,markevery=(2+i*2,12),ms=3.1)
    for l in (0,1):
        ax=p.ax((25,215)[l],31,145,85)
        ax.set(xlim=(0,19.181),xticks=[0,5,10,15,19.181],xticklabels=['0','5','10','15','19.18'])
        if l:
            ax.set(ylim=(-.025,.48),yticks=[0,.1,.2,.3,.4])
            ax.axhline(0,c=GRAY,lw=.76)
        else:ax.set(ylim=(0,75),yticks=[0,15,30,45,60,75])
        for i,(k,lab,c,m,ls) in enumerate(js):
            if l==1 and k=='base':continue
            times=t/1000 if l else np.r_[0,t]/1000
            y=(a['base']-a[k]).to_numpy()/t if l else np.r_[0,a[k]]/1000
            series(ax,times,y,c,m,ls,i)
    p.num(W/2,138,'Users (thousands)   ·   File 1, fixed items   ·   128 runs',M,8.0)
    p.rule(1,147,W-1,c=RULELINE,lw=.66)
    p.group(157,'Digits', '256 runs per policy   ·   Shading marks follow-up',height=14)
    for i,(_,lab,c,m,ls) in enumerate(ds):
        p.key((2,94,178,264)[i],174,lab,c,m,open=i%2==0,ls=ls,ms=3.6,span=17,size=8)
    panels=[
      ('c','Half score gap','half_gap',(-.045,1.32),[0,.3,.6,.9,1.2],1),
      ('d','Qualifying runs (%)','pass',(-3,104),[0,25,50,75,100],100),
      ('e','False-positive rate (%)','fp',(-.22,6.1),[0,2,4,6],100),
      ('f','Payoff (thousands)','cum',(-.24,6.65),[0,2,4,6],.001)]
    pass_rates={}
    for k,*_ in ds:
        values=[]
        for b in (0,1):
            path=ROOT/'field'/'digits'/f'{b}_{k}.npz'
            SOURCE[path.relative_to(ROOT).as_posix()]=digest(path)
            with np.load(path) as run:
                vals=run['traces'][:,2,:]
                assert vals.shape==(len(x),128)
                assert np.array_equal(vals[48:]>=.9-1e-12,run['ok'][::250].astype(bool))
                values.append(vals)
        values=np.concatenate(values,axis=1)
        assert np.allclose(values.mean(axis=1),v.loc['ratio'][k],atol=1e-10,rtol=0)
        pass_rates[k]=(values>=.9-1e-12).mean(axis=1)
    for l,(letter,lab,metric,lims,yticks,factor) in enumerate(panels):
        left,top=(1+189*(l%2),190+112*(l//2))
        p.heading(left,top,letter,lab,8.95)
        ax=p.ax(left+24,top+11,145,76)
        ax.set(xlim=(0,17),xticks=[0,3,6,9,12,15,17],ylim=lims,yticks=yticks)
        ax.axvspan(12,17,fc='#F8EACB',alpha=.76,lw=0,zorder=0)
        ax.axvline(12,c='#A08B5B',ls=RULE,lw=.65)
        for i,(k,_,c,m,ls) in enumerate(ds):
            y=pass_rates[k] if metric=='pass' else v.loc[metric][k].to_numpy()
            series(ax,x*.001,y*factor,c,m,ls,i)
    p.num(W/2,410,'Updates since the change (thousands)',M,8)
    p.finish('Trajectories',['LINE-0CE0F034E8','LINE-CEB0556031','LINE-9FB961AD83'],'Shortfall, rating gain and four diagnostics of retention on digits')


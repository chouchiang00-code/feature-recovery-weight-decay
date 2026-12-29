"""Checks on sign stability, entry times, the critical window and assessment clocks."""
from article_style import *
def width():
    p=Page('FigS1',332,'A correct endpoint can hide interruptions',
      'The stationary sign margin changes sign between widths 3 and 4. At width 4 and step 0.01 all 256 histories finish correctly, but only 114 stay correct throughout. Matching the conditional mean of decay produces the same retention count at both tested widths.')
    v=p.csv('width_policy'); w=p.csv('width_runs',MAIN); d=p.csv('decay_summary',CTRL)
    x=np.sort(v.width.unique()); rec=[]
    p.heading(1,7,'a','Stationary sign margin')
    p.heading(192,7,'b','Uninterrupted retention')
    p.key(2,23,'Fails',R,'X',None,10,False);p.key(54,23,'Passes',T,'o',None,10,False)
    p.key(194,23,r'$\eta = 0.01$',B,'o','-',14,False);p.key(273,23,r'$\eta = 0.0025$',R,'s',DASH,14)
    p.heading(1,170,'c','Frequency of wrong decisions')
    a=p.ax(38,35,137,94);b=p.ax(227,35,136,94);c=p.ax(37,189,138,106)
    for ax in [a,b,c]:
        ax.set_xscale('log',base=2); ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(.85,37),xticks=x,xticklabels=list(map(str,x)),xlabel='Hidden units (log base 2)')
        ax.axvspan(4,37,facecolor='#F0F7F5',lw=0,zorder=-3)
    a.set(ylim=(-.28,.17),yticks=[-.2,-.1,0,.1],yticklabels=['−.2','−.1','0','.1'],ylabel=r'Margin $-Q(-1)$')
    zero(a);v0=v[v.eta==.01].sort_values('width')
    curve(a,x,v0.stationary_margin,M,lw=1.02)
    for r in v0.itertuples():
        ok=r.stationary_margin>0
        point(a,r.width,r.stationary_margin,T if ok else R,'o' if ok else 'X',5.5)
    note(a,6.1,-.126,'Width 4',T,fs=8.3,bold=True)
    arrow(a,6.65,-.101,4.1,-.007,T)
    b.set(ylim=(0,100),yticks=[0,25,50,75,100],ylabel='All states correct (%)')
    c.set(ylim=(-.1,20),yticks=[0,5,10,15,20],ylabel='Misses per 10,000 states')
    for i,(eta,col,m,l) in enumerate([(.01,B,'o','-'),(.0025,R,'s',DASH)]):
        part=v[v.eta==eta].sort_values('width'); mean=[];se=[]
        for r in part.itertuples():
            raw=w[(w.width==r.width)&(w.eta==r.eta)&(w.arm=='pulse')]
            assert len(raw)==r.n==256 and raw.hold.sum()==r.hold_n and raw.final.sum()==r.final_n
            loss=(1-raw.share)*1e4;mean.append(loss.mean());se.append(loss.sem())
            rec.append([r.width,eta,r.n,r.stationary_margin,r.final_n,r.hold_n,r.hold_lo,r.hold_hi,mean[-1],se[-1]])
        interval(b,x,100*part.hold,100*part.hold_lo,100*part.hold_hi,col,m,False,i==1,3.25,1.26,ls=l,lw=1.05)
        interval(c,x,mean,np.subtract(mean,se),np.add(mean,se),col,m,False,i==1,3.25,1.26,ls=l,lw=1.05)
    p.heading(190,170,'d','Changing decay at baseline')
    p.text(191,187,'Rule',M,fs=8.1,bold=True)
    for u,label in [(268,'Decay'),(307,'Pulls'),(350,'Held')]:p.text(u,187,label,M,'center',8.1,True)
    for j,num in enumerate([4,16]):
        y=194+j*68
        p.rect(190,y,179,13,LIGHT);p.text(192,y+6.5,f'Width {num}',C,fs=8.05,bold=True)
        for i,(key,label) in enumerate([('baseline','Every step'),('normalized_pull','Scaled pull'),('pull_only','Pull only'),('rate_weighted_round','Rate-scaled')]):
            r=d[(d.width==num)&(d.arm==key)].iloc[0];Y=y+20+i*12.85
            p.text(191,Y,label,C,fs=8.05)
            p.text(268,Y,f'{r.mean_decay:.3f}',C,'center',8.15)
            p.text(307,Y,f'{r.mean_pulls:,.0f}',C,'center',8.15)
            p.text(350,Y,f'{r.hold:.0f}/256',T if r.hold else M,'center',8.05,True)
            if i==1:p.rule(191,Y+6.42,369,Y+6.42,G,.52)
    p.datafile('width',pd.DataFrame(rec,columns=['width','step','n','margin','final_n','hold_n','hold_lo','hold_hi','miss_per_10000','miss_se']))
    p.datafile('decay',d);p.save()

def passage():
    p=Page('FigS2',313,'First entry relative to the normal approximation',
     'All ten empirical entry distributions are compared with a standard normal. A second row uses probability coordinates to expose deviations. The smaller step sizes reduce the 90th percentile error without ordering all distribution errors.')
    e=p.csv('entry_ecdf'); d=p.csv('entry_deadlines')
    steps=sorted(e.eta.unique(),reverse=True);assert len(e)==10240
    p.heading(1,7,'a','Entry distributions')
    p.key(147,7,r'$b_0 = -0.25$',B,'o','-',14,False)
    p.key(227,7,r'$b_0 = -0.65$',R,'s',DASH,14);p.key(306,7,'Normal',C,None,DOT,14)
    p.heading(1,103,'b','Departure from the normal reference')
    p.text(369,103,'Percentage points',M,'right',8.1)
    p.heading(1,207,'c','90th-percentile error')
    p.heading(189,207,'d','Entry by the deadline')
    ax1=p.ax(67,225,105,57,'x');ax2=p.ax(229,225,135,57,'x')
    for ax in [ax1,ax2]:
        ax.set(yticks=[],ylim=(4.52,-.52))
        ax.spines['left'].set_visible(False)
    ax1.set(xlim=(-.05,.66),xticks=[0,.2,.4,.6],xticklabels=['0','.2','.4','.6'],xlabel='Error (rescaled time)')
    ax2.set(xlim=(83.25,94.1),xticks=[84,86,88,90,92,94],xlabel='Entry rate (%)')
    base(ax1,0);base(ax2,90)
    summary=[];residuals=[]
    for j,eta in enumerate(steps):
        X=25+j*69.7
        label=f'{eta:.7f}'.rstrip('0').lstrip('0')
        p.text(X+31,23,r'$\eta$ = '+label,C,'center',8.05,True)
        a=p.ax(X,31,61,42);b=p.ax(X,116,61,47)
        a.set(ylim=(-.035,1.035),xlim=(-6.75,4),xticks=[-6,-3,0,3],yticks=[0,.5,1],yticklabels=['0','.5','1'] if j==0 else [])
        b.set(ylim=(-6.3,4.5),xlim=(0,1),xticks=[0,.5,1],xticklabels=['0','.5','1'],yticks=[-5,0,4],yticklabels=['−5','0','4'] if j==0 else [])
        if j:
            a.tick_params(axis='y',length=0);b.tick_params(axis='y',length=0)
        xx=np.linspace(-6.75,4,501)
        curve(a,xx,ndtr(xx),C,DOT,.95,zorder=4);zero(b)
        p.text(3,225+(j+.52)*57/5.04,label,M,fs=8.08)
        p.text(186,225+(j+.52)*57/5.04,label,M,fs=8.08)
        for i,(bias,col,m,line) in enumerate([(-.25,B,'o','-'),(-.65,R,'s',(0,(2.4,1.6)))]):
            v=e[(e.bias==bias)&(e.eta==eta)].sort_values('rank');r=d[(d.bias==bias)&(d.eta==eta)].iloc[0]
            z=v.z.to_numpy(); assert len(v)==1024 and np.all(np.diff(z)>=0)
            vals,cnt=np.unique(z,return_counts=True);ec=cnt.cumsum()/len(v)
            absc=np.repeat(vals,2); f=np.column_stack([ec-cnt/len(v),ec]).ravel()
            prob=ndtr(absc);res=100*(f-prob);D=np.max(abs(res))
            assert res.min()>-6.3 and res.max()<4.5
            q=np.quantile(v.time.to_numpy(),[.1,.5,.9],method='inverted_cdf')
            assert abs(r.q90-q[2])<1e-7
            curve(a,np.r_[-7,absc,5],np.r_[0,f,1],col,line,1.13)
            curve(b,np.r_[0,prob,1],np.r_[0,res,0],col,line,.69)
            Y=j+(-.168 if not i else .168)
            point(ax1,r.gap,Y,col,m,4.3,i==1)
            interval(ax2,100*r.at90,Y,100*r.at90_lo,100*r.at90_hi,col,m,True,i==1,3.2,1.35)
            summary.append([bias,eta,*q,r.pred_q90,r.gap,D,r.at90_n,r.n,r.at90,r.at90_lo,r.at90_hi])
            residuals.extend(zip([bias]*len(f),[eta]*len(f),absc,prob,f,res))
    p.text(191,91,r'Standardized entry time $z$',C,'center',8.25)
    p.text(191,187,r'Normal probability $\Phi(z)$',C,'center',8.35)
    p.datafile('error',pd.DataFrame(residuals,columns=['bias','step','z','Phi','ecdf','difference_pp']))
    p.datafile('quantiles',pd.DataFrame(summary,columns=['bias','step','q10','median','q90','prediction','gap','D_pp','entered','n','rate','lo','hi']))
    p.save()

def critical():
    p=Page('FigS3',393,'A finite cutoff in training duration and a different probability limit',
         'Depths three and four lose reachability at different training durations. Binned by step, all 96 signed errors compare empirical entry with the limiting probability. A separate midpoint experiment evaluates retention after withdrawal.')
    a=p.csv('critical_cost');f=p.csv('critical_frequencies');m=p.csv('midpoint_summary',CTRL);er=p.csv('critical_errors')
    p.heading(1,7,'a','Cost of first contact')
    p.heading(191,7,'b','Midpoint retention')
    for i,(dep,x,c,l,mark) in enumerate([(2,2,K,DOT,'D'),(3,65,B,'-','o'),(4,128,R,DASH,'s')]):
        p.key(x,22,f'd = {dep}',c,None,l,14)
    p.key(192,22,'d = 3',B,'o',None,9,False);p.key(239,22,'d = 4',R,'s',None,9,True);p.key(290,22,'50% limit',M,None,DOT,15)
    ax=p.ax(31,36,142,81)
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],ylim=(0,90),yticks=[0,20,40,60,80],xlabel='Prior training time',ylabel='Contact cost')
    for dep,c,l in [(2,K,DOT),(3,B,'-'),(4,R,DASH)]:
        t=a[a.depth==dep]
        curve(ax,t.prior_time,t.charge,c,l,1.55)
        if dep>2:
            tc=t.cutoff.iloc[0]
            ax.axvline(tc,color=c,lw=.72,ls=DOT,zorder=0)
            note(ax,tc-2,80,f'{tc:.2f}',c,'right',8.05,True)
    bx=p.ax(228,36,135,81)
    steps=[.01,.0025,.000625]
    bx.set(xlim=(-.35,2.35),xticks=[0,1,2],xticklabels=['.01','.0025','.000625'],xlabel='Step size',ylim=(46.1,51.1),yticks=[47,48,49,50,51],ylabel='Retained (%)')
    bx.axhline(50,color=M,ls=DOT,lw=.95)
    for i,(dep,c,mk,l) in enumerate([(3,B,'o','-'),(4,R,'s',DASH)]):
        t=m[m.d==dep].set_index('eta').loc[steps];xx=np.arange(3)+(i-.5)*.195
        interval(bx,xx,t.rate*100,t.low*100,t.high*100,c,mk,False,bool(i),3.52,1.9,ls=l,lw=1.1)
    p.heading(1,156,'c','Entry probability at the finest step')
    p.key(193,156,'d = 3',B,'o',None,9,False);p.key(242,156,'d = 4',R,'s',None,9);p.key(297,156,'Limit',K,None,'-',14)
    deadlines=[2,1,.5,.25]
    for j,w in enumerate(deadlines):
        a0=p.ax(28+86*j,180,76,49)
        a0.set(xlim=(-1.33,2.33),ylim=(-.055,1.055),xticks=[-1,0,1,2],yticks=[0,.5,1],yticklabels=['0','.5','1'] if j==0 else [])
        if j:a0.tick_params(axis='y',length=0)
        else:a0.set_ylabel('Entry')
        p.text(66+86*j,170,fr'$\omega_x$ = {w:g}',C,'center',8.24,True)
        x=np.linspace(-1.32,2.32,301);curve(a0,x,ndtr(x-w),K,lw=1.05)
        for i,(case,col,mk) in enumerate([('d3',B,'o'),('d4',R,'s')]):
            r=f[(f.case==case)&(f.eta==steps[-1])&(f.omega==w)]
            interval(a0,r.z+(i-.5)*.23,r.entry,r.entry_lo,r.entry_hi,col,mk,False,i==1,3.05,1.35)
    p.text(195,251,r'Standardized training offset $z$',C,'center',8.28)
    p.heading(1,269,'d','Observed entry minus limit')
    p.text(368,269,'Percentage points',M,'right',8.2)
    # All six matrices use the same signed scale. The printed value supplies direction in grayscale.
    for j,eta in enumerate(steps):
        X=51+j*106
        err=abs(f[f.eta==eta].error_pp)
        assert abs(err.mean()-er[er.eta==eta]['mean'].iloc[0])<1e-7
        p.text(X+50,283,r'$\eta$ = '+short(eta),C,'center',8.23,True)
        for k,w in enumerate(deadlines):
            p.text(X+12.6+25.3*k,295,f'{w:g}',M,'center',8.05)
        for i,dep in enumerate(['d3','d4']):
            for ix,z in enumerate([-1,0,1,2]):
                y=306.7+ix*11.2+46*i
                if j==0:
                    p.text(43,y,str(z).replace('-','−'),M,'center',8.1)
                    if ix==0:p.text(1,y+16.8,'d = '+dep[-1],C,fs=8.1,bold=True)
                for k,w in enumerate(deadlines):
                    r=f[(f.case==dep)&(f.eta==eta)&(f.z==z)&(f.omega==w)].iloc[0]
                    v=r.error_pp
                    assert r.n==512 and abs(v-100*(r.entry_n/512-ndtr(z-w)))<1e-7
                    bg=mix(B if v>0 else R,.055+.47*abs(v)/6)
                    p.rect(X+25.3*k,y-5.3,24.75,10.6,bg)
                    p.text(X+12.35+25.3*k,y,signed(v,1),C,'center',8.01)
    p.text(6,295,r'$\omega_x$',M,'left');p.text(43,295,r'$z$',M,'center')
    p.datafile('cost',a);p.datafile('entry',f);p.datafile('midpoint',m);p.datafile('error_summary',er);p.save()


def transfer():
    p=Page('FigS4',375,'Ranking the same histories under different checks',
      'Original tasks are compared on duration above threshold, final qualification, four assessment grids, and batch variation. In a separate two-stage study, the 21-check advantage of late over early exploration depends on when follow-up starts.')
    q=p.csv('checkpoint_pairs',CTRL); a=p.csv('checkpoint_summary',CTRL);h=p.csv('holdout_summary',CTRL)
    q['fraction']=100*(1-q.bad_steps/5001)
    assert q[q.arm=='baseline'].fraction.max()==0
    tasks=[('bit','First bit'),('majority','Majority'),('parity','Parity'),('digits','Digits'),('branch','Two stages')]
    rules=['early','late','uniform','off'];rows=[]
    p.heading(1,7,'a','How often does a history qualify?')
    p.keys(rules,[2,90,181,267],22,15)
    p.heading(1,121,'b','Percentage of histories passing every check')
    p.text(369,121,'Pooled batches',M,'right',8.05)
    p.heading(1,217,'c','Mean fraction, repeat minus first batch (pp)')
    p.text(368,217,'pp = percentage points',M,'right',8.05)
    for i,(key,lab) in enumerate(tasks):
        x=27.5+i*69
        p.text(x+30,38,lab,C,'center',8.16,True)
        a1=p.ax(x,46,60,44)
        a2=p.ax(x,134,62,46)
        a3=p.ax(x,230,60,30,None)
        for ax in (a1,a2):
            ax.set(ylim=(-7,107),yticks=[0,50,100],yticklabels=['0','50','100'] if i==0 else [])
            if i:ax.tick_params(axis='y',length=0)
        a1.set(xticks=[0,1],xticklabels=['Mean','Final'],xlim=(-.32,1.32))
        a2.set(xticks=[0,.91,1.91,3.07],xticklabels=['21','101','501','5001'],xlim=(-.34,3.34))
        a3.set(ylim=(-9,9),xlim=(-.55,3.55),xticks=[],yticks=[-8,0,8],yticklabels=['−8','0','8'] if not i else [])
        a3.spines['bottom'].set_visible(False)
        if i:a3.tick_params(axis='y',length=0)
        zero(a3)
        for j,k in enumerate(rules):
            raw='no_decay' if k=='off' else k
            s=q[(q.env==key)&(q.arm==raw)];v=a[(a.env==key)&(a.arm==raw)]
            n=len(s);assert len(v)==2 and v.n.sum()==n and not s.duplicated(['batch','pair']).any()
            assert s['last'].sum()==v.final.sum() and s.hold21.sum()==v.hold21.sum() and s.hold5001.sum()==v.hold5001.sum()
            vals=v[['final','hold21','hold101','hold501','hold5001']].sum().to_numpy()*100/n
            assert np.all(np.diff(vals)<=1.e-10)
            means=s.groupby('batch').fraction.mean()
            diff=means[1]-means[0]
            rows.append([key,k,n,s.fraction.mean(),*vals,means[0],means[1],diff])
            col,m,l=STYLE[k]
            for ax,yy in [(a1,[s.fraction.mean(),vals[0]]),(a2,vals[1:])]:
                dx=(j-1.5)*(.113 if ax is a1 else .151)
                grid=np.array([0,.91,1.91,3.07]) if ax is a2 else np.arange(len(yy))
                ax.plot(grid+dx,yy,ls=l,color=col,marker=m,ms=3.05,lw=1.13,mec=col,mew=.74,mfc='white' if j%2 else col)
            curve(a3,[j,j],[0,diff],col,lw=1.24)
            point(a3,j,diff,col,m,4.35,j%2==1)
    p.text(191,202,'Number of checks per history',M,'center',8.2)
    p.heading(1,276,'d','Late minus early in 1,024 new pairs')
    p.text(369,276,'Difference ± 1 SE (pp)',M,'right',8.16)
    outcomes=[('time_fraction','Mean fraction'),('final','Final'),('ok99','At least 99%'),('ok21','All 21'),('ok5001','All 5,001')]
    for i,(_,label) in enumerate(outcomes):
        p.text(2,303+11.88*i,label,fs=8.11)
    for j,(clock,label) in enumerate([('common','Common deadline'),('withdrawal','From withdrawal')]):
        x=72+150*j
        p.text(x+67,291,label,C,'center',8.12,True)
        a4=p.ax(x,297.06,78,59.4,None)
        a4.set(xlim=(-6,64),ylim=(4.5,-.5),xticks=[],yticks=[])
        for v in a4.spines.values():v.set_visible(False)
        base(a4,0,M)
        for t in [20,40,60]:a4.axvline(t,color=GRID,lw=.53)
        for t in [0,20,40,60]:p.text(x+(t+6)*78/70,365,str(t),M,'center',8)
        for i,(key,_) in enumerate(outcomes):
            r=h[(h.clock==clock)&(h.metric==key)].iloc[0]
            assert r.n==1024 and abs(r.late_mean-r.early_mean-r['diff'])<1e-9
            v=100*r['diff'];s=100*r.paired_se;col=B if not j else R
            interval(a4,v,i,v-s,v+s,col,'s' if j else 'o',True,bool(j),3.15,1.85)
            p.text(x+144,303+11.88*i,f'{signed(v,2)} ± {s:.2f}',col,'right',8.03)
    p.datafile('tasks',pd.DataFrame(rows,columns=['task','arm','n','mean_F_pct','final_pct','all21_pct','all101_pct','all501_pct','all5001_pct','batch1','batch2','diff_pp']))
    p.datafile('new_pairs',h);p.save()


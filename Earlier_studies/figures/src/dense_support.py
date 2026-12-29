"""Supplementary figures from the original controlled studies."""
from dense_common import *
from scipy.special import ndtr
def width():
    a=csv(DER,'width_policy');w=csv(MAIN,'width_runs')
    decay=csv(AC,'decay_summary')
    x=a.width.unique();v=a[a.eta==.01]
    p=Sheet(364)
    p.heading(1,6,'a','Stationary sign margin')
    p.heading(192,6,'b','Uninterrupted retention')
    p.key(3,21,'Fails sign test',R,'X',span=9,size=7.85)
    p.key(87,21,'Passes',G,'o',span=9,size=7.85)
    p.key(197,21,r'$\eta=0.01$',B,'o',ls='-',span=14,size=7.9,ms=3.6)
    p.key(270,21,r'$\eta=0.0025$',R,'s',open=True,ls=RULE,span=14,size=7.9,ms=3.55)
    for i in [0,1]:
        ax=p.ax((35,224)[i],31,141,100,grid='y')
        ax.set_xscale('log',base=2)
        ax.set(xticks=x,xticklabels=[str(t) for t in x],xlim=(.85,36),xlabel='Hidden units (log scale)')
        ax.axvspan(3.55,36,facecolor='#EAF3F0',zorder=-2)
        ax.xaxis.set_minor_locator(NullLocator())
        if not i:
            ax.set(ylim=(-.27,.164),yticks=[-.2,-.1,0,.1],yticklabels=['−.2','−.1','0','.1'],ylabel=r'$w-|b|$')
            ax.axhline(0,c=M,lw=.75,ls=RULE)
            curve(ax,x,v.stationary_margin,M,lw=1.1)
            for r in v.itertuples():
                ok=r.stationary_margin>0
                mark(ax,r.width,r.stationary_margin,'o' if ok else 'X',G if ok else R,4.8,edge='white',mew=.52)
            curve(ax,[4,6,6.9],[.001,-.061,-.061],G,lw=.65)
            note(ax,7.2,-.064,'Width 4',c=G,size=7.9,weight='bold')
            note(ax,7.2,-.109,'+0.0072',c=G,size=7.95)
        else:
            ax.set(ylim=(-.023,1.01),yticks=[0,.25,.5,.75,1],yticklabels=['0','25','50','75','100'],ylabel='Histories (%)')
            for t,c,mk,off,ls in [(.01,B,'o',.963,'-'),(.0025,R,'s',1.037,RULE)]:
                s=a[a.eta==t]
                ax.errorbar(s.width*off,s.hold,yerr=[s.hold-s.hold_lo,s.hold_hi-s.hold],c=c,ls=ls,lw=1.1,
                    fmt=mk,capsize=1.7,capthick=.72,markersize=3.1,elinewidth=.82,mfc=c if mk=='o' else 'white')
    p.rule(1,161,W-1,c=RULELINE)
    p.heading(1,171,'c','Final decisions and missed states')
    p.num(W-2,171,'256 histories per setting',M,7.9,ha='right')
    for k,t in enumerate(['Metric',r'$\eta$']):
        p.head([2,83][k],185,t,ha=['left','center'][k])
    for j,r in enumerate(x):p.head(118+j*33.3,185,str(r))
    p.rule(1,191,W-1,c=RULELINE)
    labels=['Final (count)','All (count)','Misses / 10k']
    for i,lab in enumerate(labels):
        y=198+25*i
        p.num(1.5,y+5.9,lab,T,7.9,ha='left')
        for k,t in enumerate((.01,.0025)):
            p.num(83,y+11.7*k,minimal(t),B if k==0 else R,7.9)
            for j,r in enumerate(x):
                r0=a[(a.width==r)&(a.eta==t)].iloc[0]
                raw=w[(w.width==r)&(w.arm=='pulse')&(w.eta==t)]
                assert len(raw)==r0.n and raw.hold.sum()==r0.hold_n and raw.final.sum()==r0.final_n
                v0=[r0.final_n,r0.hold_n,1.e4*(1-raw.share.mean())][i]
                if i<2:
                    bg=shade(v0/r0.n,B,start='#F2F6F8',maximum=.95)
                    label=f'{v0:.0f}'
                else:
                    bg=shade(v0/20,R,start='#FBF6F2',maximum=.85)
                    label=f'{v0:.1f}'
                p.cell(118+j*33.3,y+11.7*k,33.3,11.7,label,bg,7.95)
        p.rule(1,y+18.25,W-1,c=RULELINE,lw=.48)
    p.heading(1,277,'d','Matched decay rules at baseline exploration')
    p.num(369,277,r'$\eta=0.01$',M,7.95,ha='right')
    p.head(2,291,'Decay coefficient',ha='left')
    for xx,s in [(163,'Width 4'),(302,'Width 16')]:
        p.head(xx,291,s,c=T)
        p.rule(xx-64,297,xx+64,c=RULELINE)
        for x2,head in zip([xx-44,xx,xx+44],['Decay','Pulls','All / 256']):p.head(x2,304,head,size=7.8)
    p.rule(1,310,W-1,c=RULELINE)
    for k,(name,eq) in enumerate([('baseline',r'$\lambda$'),('normalized_pull',r'$\lambda I_j/\bar p_j$'),
                 ('pull_only',r'$\lambda I_j$'),('rate_weighted_round',r'$\lambda \bar p_j$')]):
        y=317+12.6*k
        if k==2:p.rule(1,y-6.3,W-1,c=RULELINE)
        p.num(2.5,y,eq,T,8.15,ha='left')
        for x2,r in [(163,4),(302,16)]:
            rec=decay[(decay.width==r)&(decay.arm==name)].iloc[0]
            p.num(x2-44,y,f'{rec.mean_decay:.3f}',T,7.95)
            p.num(x2,y,f'{rec.mean_pulls:,.0f}',T,7.95)
            p.cell(x2+44,y,39,12.5,str(int(rec.hold)),shade(rec.hold/256,G,maximum=.89),7.98,bold=True)
    p.finish('Fig2',['HEAT-2BEFC736E2','MULTI-2DCCE28D70','BENCH-F72491922E'],'Width, margin, interruption frequency and conditional decay')


def passage():
    e=csv(DER,'entry_ecdf'); td=csv(DER,'entry_deadlines')
    steps=sorted(e.eta.unique(),reverse=True); biases=[-.25,-.65]
    assert len(steps)==5 and len(e)==10240
    p=Sheet(328)
    p.heading(1,6,'a','First-entry distributions')
    p.key(145,6,r'$b_0=-0.25$',B,None,ls='-',size=7.9,span=14)
    p.key(223,6,r'$b_0=-0.65$',R,None,ls=RULE,size=7.9,span=14)
    p.key(298,6,'Normal',T,None,ls=DOT,size=8.0,span=14)
    p.heading(1,96,'b','Empirical CDF minus the normal limit')
    p.num(368,96,'Percentage points',M,7.9,ha='right')
    stats={}
    for j,step in enumerate(steps):
        x=26+69.5*j
        p.head(x+31.5,21,fr'$\eta={minimal(step,7)}$',T,7.85)
        for i in [0,1]:
            ax=p.ax(x,29 if i==0 else 106,63,53 if i==0 else 50,grid='y')
            xx=np.linspace(-3.2,3.2,801)
            ax.set_xlim(-3.1,3.1)
            if i==0:
                ax.set(ylim=(-.02,1.03),yticks=[0,.5,1],yticklabels=['0','50','100%'] if j==0 else [],xticks=[])
                curve(ax,xx,ndtr(xx),T,DOT,.92,zorder=5)
            else:
                ax.set(ylim=(-6.0,4.5),xticks=[-2,0,2],yticks=[-5,0,4],yticklabels=['−5','0','4'] if j==0 else [])
                ax.axhline(0,c=M,lw=.65)
            if j>0:ax.tick_params(axis='y',length=0)
            for bi,bias in enumerate(biases):
                v=e[(e.eta==step)&(e.bias==bias)].sort_values('rank')
                z=v.z.to_numpy()
                assert len(z)==1024 and np.all(np.diff(z)>=0)
                vals,cnt=np.unique(z,return_counts=True)
                ec=np.cumsum(cnt)/len(z)
                dist=max(abs(ec-ndtr(vals)).max(),abs(ec-cnt/len(z)-ndtr(vals)).max())
                t=td[(td.eta==step)&(td.bias==bias)].iloc[0]
                assert abs(t.q90-v.time.to_numpy()[921])<1e-8
                stats[(bias,step)]=(t,100*dist,np.quantile(v.time.to_numpy(),[.1,.5,.9],method='inverted_cdf'))
                # Include both limits at a jump; do not interpolate across ties.
                zz=np.repeat(vals,2);ff=np.column_stack([ec-cnt/len(z),ec]).ravel()
                yy=ff if i==0 else 100*(ff-ndtr(zz))
                curve(ax,zz,yy,[B,R][bi],['-',(0,(2.0,1.2))][bi],1.04 if i==0 else .72,alpha=.94)
    p.num(195,173,r'Standardized entry time  $(\eta\tau-t_*)/(\sqrt{\eta}\,s_\tau)$',T,8.0)
    p.rule(1,182,W-1,c=RULELINE)
    p.heading(1,192,'c','Observed times and predicted deadlines')
    p.num(369,192,'1,024 runs per row',M,7.8,ha='right')
    # Shared keys, 10 rows in two groups. Time estimates stay in the original units.
    for x,label in [(14,r'$b_0$'),(52,r'$\eta$'),(89,'10th'),(124,'Median'),(157,'90th'),(190,'Error'),
                    (222,r'$D$ (pp)'),(282,'Entry by cutoff'),(350,'Rate')]:
        p.head(x,204,label,size=7.8)
    p.rule(1,210,W-1,c=RULELINE)
    yl=211;dy=10.15
    def fx(a):return 244+(a-82)/14*78
    for num in [85,90,95]:
        p.rule(fx(num),yl,fx(num),315,c=M if num==90 else RULELINE,ls=RULE if num==90 else '-',lw=.67)
    for i,(b,c,mk) in enumerate(zip(biases,(B,R),('o','s'))):
        for k,s in enumerate(steps):
            r,D,q=stats[(b,s)]
            y=yl+dy*(k+5*i+.5)+2.4*i
            p.num(14,y,f'{b:.2f}'.replace('-','−'),c,7.75)
            p.num(72,y,minimal(s,7),M,7.75,ha='right')
            for x,v in zip((89,124,157),q):p.num(x,y,f'{v:.3f}',T,7.65)
            p.cell(190,y,32,dy,signed(r.gap,3),shade(abs(r.gap)/.63,R if r.gap>0 else B,maximum=.8),7.65)
            p.cell(222,y,30,dy,f'{D:.2f}',shade(D/6,B,maximum=.75),7.65)
            p.rule(fx(100*r.at90_lo),y,fx(100*r.at90_hi),c=c,lw=.97)
            for u in [r.at90_lo,r.at90_hi]:p.rule(fx(100*u),y-1.6,fx(100*u),y+1.6,c=c,lw=.76)
            mark(p.layer,fx(r.at90*100),y,mk,c,3.32,open=i==1,mew=.88)
            p.num(350,y,f'{r.at90*100:.1f}%',c,7.95)
        if i==0:p.rule(1,yl+5*dy+1.1,W-1,c=RULELINE,lw=.65)
    p.tickrow(244,316,78,[85,90,95],[82,96],['85%','90%','95%'])
    p.num(1.5,322,'Error = observed 90th percentile − prediction',M,7.75,ha='left')
    p.finish('Fig3',['MULTI-D55F9088E9','LINE-0CE0F034E8','HEAT-2BEFC736E2'],'Distributions, deviations and deadline calibration for ten cap-entry settings')


def critical():
    c=csv(DER,'critical_cost');f=csv(DER,'critical_frequencies')
    er=csv(DER,'critical_errors');mid=csv(AC,'midpoint_summary')
    steps=[.01,.0025,.000625];oset=(2.,1.,.5,.25)
    assert len(f)==96 and len(mid)==6
    p=Sheet(399)
    p.heading(1,6,'a','Cost before the cutoff')
    p.heading(189,6,'b','Retention at the 50% target')
    ax=p.ax(28,19,144,89,grid='y')
    ax.set(xlim=(-1,100),ylim=(-1.5,80),xticks=[0,25,50,75,100],yticks=[0,20,40,60,80],
           xlabel=r'Prior training $T_0$',ylabel=r'Contact cost $B_*$')
    for d,col,ls in [(2,G,ZERO),(3,B,'-'),(4,R,RULE)]:
        g=c[c.depth==d]
        curve(ax,g.prior_time,g.charge,col,ls,1.38)
        if d>2:
            tc=g.cutoff.iloc[0]
            ax.axvline(tc,color=col,lw=.77,ls=DOT,zorder=0)
            note(ax,tc-2.8,71,f'{tc:.2f}',ha='right',size=7.8,c=col,weight='bold')
            note(ax,tc-6,41,fr'$d={d}$',ha='right',size=8.25,c=col)
        else:note(ax,67,9.2,r'$d=2$',ha='center',size=8.25,c=col)
    p.key(190,20,r'$d=3$',B,'o',span=10,ms=3.6,size=7.95)
    p.key(236,20,r'$d=4$',R,'s',open=True,span=10,ms=3.6,size=7.95)
    p.num(369,20,'16,384 runs / row',M,7.85,ha='right')
    p.head(210,34,r'$\eta$')
    p.head(278,34,'Rate and 95% interval',size=7.7)
    p.head(353,34,'Held')
    def x(v):return 238+91*(100*v-46.25)/4.7
    for k in (47,48,49,50):p.rule(x(.01*k),40,x(.01*k),113,c=M if k==50 else RULELINE,ls=RULE if k==50 else '-',lw=.6)
    for si,s in enumerate(steps):
        y0=45+25*si
        p.num(209,y0+6,minimal(s,6),M,7.85)
        for i,dep in enumerate([3,4]):
            y=y0+11.5*i;col=[B,R][i]
            rec=mid[(mid.d==dep)&(mid.eta==s)].iloc[0]
            assert rec.n==16384
            p.rule(x(rec.low),y,x(rec.high),c=col,lw=1.12)
            for u in (rec.low,rec.high):p.rule(x(u),y-1.78,x(u),y+1.78,c=col,lw=.78)
            mark(p.layer,x(rec.rate),y,['o','s'][i],col,3.65,open=bool(i))
            p.num(353,y,f'{int(rec.hold):,}',col,7.95)
        if si<2:p.rule(190,y0+18,368,c=RULELINE,lw=.38)
    p.tickrow(238,113,91,[47,48,49,50],[46.25,50.95],['47','48','49','50%'])
    p.rule(1,137,W-1,c=RULELINE)
    p.heading(1,147,'c','Entry rate minus limit (percentage points)')
    p.grad(234,142,64,'−6','0','+6',R,B)
    p.num(338,147,r'Columns $\omega_x$',M,7.8)
    p.head(11,171,r'$d$')
    p.head(33,171,r'$z$')
    def cell_x(si,oi):return 56.3+si*110+oi*26.4
    for si,s in enumerate(steps):
        center=cell_x(si,1.5)
        p.head(center,158,fr'$\eta={minimal(s,6)}$',T,8.05)
        p.rule(center-52,164,center+52,c=RULELINE,lw=.58)
        for oi,o in enumerate(oset):
            p.num(cell_x(si,oi),171,f'{o:g}',M,7.85)
    for ii,dep in enumerate([3,4]):
        for zi,z in enumerate([-1,0,1,2]):
            y=182+ii*47.1+zi*11.3
            p.num(11,y,str(dep),[B,R][ii],7.85,bold=True)
            p.num(33,y,str(z).replace('-','−'),T,7.9)
            for si,step in enumerate(steps):
                for oi,o in enumerate(oset):
                    row=f[(f.case==f'd{dep}')&(f.eta==step)&(f.omega==o)&(f.z==z)].iloc[0]
                    v=100*(row.entry_n/row.n-ndtr(z-o))
                    assert abs(v-row.error_pp)<1.e-7 and row.n==512
                    p.cell(cell_x(si,oi),y,26.4,11.3,signed(v),shade(abs(v)/6,B if v>0 else R),7.92)
        if ii==0:p.rule(1,y+6.6,W-1,c=RULELINE,lw=.53)
    p.num(1.5,276,'MAE / max',M,7.7,ha='left')
    for i,s in enumerate(steps):
        h=er[er.eta==s].iloc[0]
        q=abs(f[f.eta==s].error_pp)
        assert np.allclose([q.mean(),q.max()],[h['mean'],h['max']])
        p.num(cell_x(i,1.5),276,f"{h['mean']:.2f}  /  {h['max']:.2f}",T,7.9,bold=True)
    p.rule(1,284,W-1,c=RULELINE)
    p.heading(1,294,'d','Entry at the smallest step')
    p.key(166,294,r'$d=3$',B,'o',span=9,ms=3.8,size=7.8)
    p.key(215,294,r'$d=4$',R,'s',open=True,ms=3.6,span=9,size=7.8)
    p.key(265,294,r'$\Phi(z-\omega_x)$',T,None,ls='-',span=14,size=8)
    for j,o in enumerate(oset):
        l=32+85.1*j
        p.num(l+37,308,fr'$\omega_x={o:g}$',T,8.05)
        ax=p.ax(l,318,75,52,grid='y')
        ax.set(xlim=(-1.32,2.32),ylim=(-.06,1.065),xticks=[-1,0,1,2],yticks=[0,.5,1],
                 yticklabels=['0','50','100'] if j==0 else [])
        if j==0:ax.set_ylabel('Entered (%)')
        else:ax.tick_params(axis='y',length=0)
        t=np.linspace(-1.2,2.2,161)
        curve(ax,t,ndtr(t-o),T,lw=1.08)
        for case,col,m,dx in [('d3',B,'o',-.104),('d4',R,'s',.104)]:
            g=f[(f.eta==steps[-1])&(f.case==case)&(f.omega==o)]
            intervals(ax,g.z+dx,g.entry,g.entry_lo,g.entry_hi,col,m,'y',ms=3,open=m=='s',lw=.84,caps=1.14)
    p.num(195,392,r'Standardized training offset $z$',T,8.15)
    p.finish('Fig5',['HEAT-E31F01F413','HEAT-00F398D0DA','MULTI-D55F9088E9'],'Critical training duration, 96 signed errors and an independent midpoint check')


def transfer():
    q=csv(AC,'checkpoint_pairs')
    a=csv(AC,'checkpoint_summary')
    h=csv(AC,'holdout_summary')
    q['fraction']=100*(1-q.bad_steps/5001)
    p=Sheet(410)
    p.heading(1,6,'a','Policy quality')
    p.heading(154,6,'b','All checks pass')
    p.heading(280,6,'c','Repeat − first',8.9)
    p.head(2,22,'Task',ha='left')
    p.head(46,22,'Policy',ha='left')
    p.head(103,22,'Mean F',B)
    p.head(136,22,'Final')
    for x,v in zip((169,199,229,259),('21','101','501','5,001')):
        p.head(x,22,v)
    p.num(302,22,'−8      0      +8',M,7.8)
    p.head(354,22,'F (pp)')
    p.rule(1,29,369,c=RULELINE)
    assert q[q.arm=='baseline'].fraction.max()==0
    for i,(env,label) in enumerate([('bit','Bit'),('majority','Majority'),('parity','Parity'),('digits','Digits'),('branch','Two-stage')]):
        top=30+i*51
        pairs=q[(q.env==env)&(q.arm=='early')]
        n=len(pairs)
        p.head(1.6,top+18,label,T,7.9,ha='left')
        p.num(1.6,top+31,f'n = {n}',M,7.75,ha='left')
        p.rule(302,top+1,302,top+48,c=GRAY,lw=.61)
        for x in (279,325):p.rule(x,top+1,x,top+48,c=RULELINE,lw=.45)
        for j,(k,title) in enumerate([('early','Early'),('late','Late'),('uniform','Uniform'),('no_decay','Decay off')]):
            y=top+6.25+j*12.25
            arm=q[(q.env==env)&(q.arm==k)]
            s=a[(a.env==env)&(a.arm==k)]
            assert len(arm)==s.n.sum()==n and s.n.nunique()==1 and len(s)==2
            assert not arm.duplicated(['batch','pair']).any()
            assert arm['last'].sum()==s.final.sum()
            for x in ['hold21','hold5001']:assert arm[x].sum()==s[x].sum()
            p.num(46,y,title,ha='left')
            vals=[s[t].sum()*100/n for t in ('final','hold21','hold101','hold501','hold5001')]
            assert np.all(np.diff(vals)<=1e-12)
            for l,(x,v) in enumerate(zip((103,136,169,199,229,259),[arm.fraction.mean()]+vals)):
                p.cell(x,y,35 if l==0 else 30,12.25,smallfmt(v),shade(v/100,B),fs=7.8,bold=(l==0))
            m=arm.groupby('batch').fraction.mean()
            diff=m[1]-m[0];assert abs(diff)<=8
            c=R if diff<-.005 else (B if diff>.005 else M)
            if abs(diff)>=.005:
                p.block(302+min(diff,0)*23/8,y-2.8,abs(diff)*23/8,5.6,c)
            else:mark(p.layer,302,y,'o',M,1.9,mew=.4)
            p.num(367.6,y,signed(diff,2),c,7.95,ha='right')
        p.rule(1,top+50,369,c=RULELINE,lw=.52)
    p.num(2,292,'Pooled rates (%)',M,7.9,ha='left')
    for k,v in enumerate((0,25,50,75,100)):
        p.cell(77+24*k,292,24,11.8,str(v),shade(v/100),7.8)
    p.num(368,292,'Two equal batches per task',M,7.9,ha='right')
    p.heading(1,309,'d','Late minus early on 1,024 new two-stage pairs')
    p.num(369,309,'Difference ± SE (pp)',M,7.8,ha='right')
    p.block(65,318,147,12.5,MIST);p.block(218,318,151,12.5,MIST)
    for j,(clock,label) in enumerate((('common','Common deadline'),('withdrawal','From withdrawal'))):
        l=65+153*j
        p.head(l+74,324.25,label,T,8.05)
        for x,t in [(16,'Early %'),(51,'Late %'),(112,'Δ ± SE')]:p.head(l+x,338,t)
        p.rule(l,344,l+147,c=RULELINE,lw=.5)
        for i,(k,name) in enumerate([('time_fraction','Mean F'),('final','Final'),('ok99','F ≥ 99%'),('ok21','All 21'),('ok5001','All 5,001')]):
            r=h[(h.clock==clock)&(h.metric==k)].iloc[0]
            assert r.n==1024 and abs(r.late_mean-r.early_mean-r['diff'])<1e-10
            y=351+12.8*i
            if i%2==0:p.block(l,y-6,147,12,PALE)
            if j==0:p.num(2,y,name,T,8.05,ha='left')
            for x,v in [(16,r.early_mean),(51,r.late_mean)]:p.num(l+x,y,f'{100*v:.2f}')
            v=100*r['diff']
            p.num(l+110,y,f'{signed(v,2)} ± {100*r.paired_se:.2f}',B if v>0 else R,7.95)
    p.finish('Fig6',['HEAT-00F398D0DA','BENCH-97D9AF11EF','MULTI-2DCCE28D70'],'Policy quality, checkpoint density, replication and alignment of follow-up')


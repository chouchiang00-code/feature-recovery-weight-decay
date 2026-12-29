"""Matched alarms, offline ratings and the separate simulated digits study."""
from article_style import *
def alarms():
    p=Page('Fig5',305,'When the change time is hidden',
        'The detector uses prediction errors on risky pulls. In the first pair, exchanging start times changes the second run\'s lag from +342 to -1,668 updates. Exchanging starts within pairs preserves their total cost. The own schedule starts before the change 122 times, the swapped one 1,451 times. Both have 7 misses. Their mean fractions of correct states are 95.91 and 69.92 percent.')
    df=p.csv('unknown_runs',FIELD); dif=p.csv('unknown_contrasts',FIELD)
    def rows(k):return df[df.arm==k].set_index('run').sort_index()
    own=rows('error'); swap=rows('swapped')
    assert np.array_equal(own.onset,swap.onset) and np.array_equal(own.alarm.to_numpy()[np.arange(4096)^1],swap.alarm)
    assert np.array_equal(own.cost.to_numpy().reshape(-1,2).sum(1),swap.cost.to_numpy().reshape(-1,2).sum(1))
    paired=(own.fraction-swap.fraction).to_numpy().reshape(-1,2).mean(1)
    gain=dif[(dif.metric=='fraction')&(dif.arm=='swapped')].iloc[0]
    assert np.allclose([paired.mean(),paired.std(ddof=1)/np.sqrt(len(paired))],[gain.error_minus,gain.se])
    cm=mc.LinearSegmentedColormap.from_list('hist',['#FFFFFF','#B3D4EA','#6AA0C0','#236994','#103958'],N=256)
    nm=mc.PowerNorm(gamma=.5,vmin=0,vmax=36);hist=[];lagout=[];stats=[]
    p.heading(1,7,'b','Own alarm')
    p.text(161,7,'122 early',M,'right',8.15)
    p.heading(174,7,'c','Swapped start')
    p.text(319,7,'1,451 early',M,'right',8.15)
    xa=np.arange(5000,11001,250); ya=np.arange(0,14001,250)
    for i,(key,d) in enumerate([('error',own),('swapped',swap)]):
        ok=d[d.alarm>=0];dt=(ok.alarm-ok.onset).to_numpy()
        n,xe,ye=np.histogram2d(ok.onset,ok.alarm,bins=[xa,ya])
        assert len(d)==4096 and int(n.sum())==len(dt)==4089 and n.max()<=36
        assert np.sum(dt<0)==[122,1451][i]
        assert np.array_equal(np.percentile(dt,[25,50,75]),[[587,998,1469],[-920,1000,2833]][i])
        for ix,iy in np.ndindex(n.shape):hist.append([key,xa[ix],xa[ix+1],ya[iy],ya[iy+1],int(n[ix,iy])])
        yy=np.arange(1,len(dt)+1)/len(dt)*100
        lagout.extend(zip([key]*len(dt),np.sort(dt),yy))
        stats.append([key,len(d),len(d)-len(ok),int(sum(dt<0)),*np.percentile(dt,[25,50,75]),d.cost.mean(),d.fraction.mean()])
        a=p.ax([33,190][i],20,128,94,None)
        a.pcolormesh(xe/1000,ye/1000,n.T,cmap=cm,norm=nm,shading='flat',rasterized=False,edgecolors='face',linewidth=.1)
        a.set(xticks=[5,6,7,8,9,10,11],yticks=[0,3,6,9,12,14],xlabel='Change time (thousands)')
        if not i:a.set_ylabel('Start time (thousands)')
        curve(a,[5,11],[5,11],R,DASH,1.16)
        # All bins remain unobscured.
    p.text(346,7,'Runs',M,'center',8.1)
    ca=p.ax(333,21,6,93,None)
    ca.pcolormesh([0,1],np.linspace(0,6,73),np.square(np.linspace(1/24,6-1/24,72))[:,None],cmap=cm,norm=nm,edgecolors='face',linewidth=.08)
    ca.yaxis.tick_right();ca.set(xticks=[],yticks=[0,1,2,3,4,5,6],yticklabels=['0','1','4','9','16','25','36'])
    for v in ca.spines.values():v.set_visible(True);v.set_linewidth(.45)
    p.heading(1,159,'d','Time from change to start')
    p.keys(['error','swapped'],[2,93],174,span=14)
    ax=p.ax(33,187,142,88)
    ax.set(xlim=(-9,9),ylim=(-2,102),xticks=[-8,-4,0,4,8],yticks=[0,25,50,75,100],xlabel='Lag (thousands of updates)',ylabel='Cumulative share (%)')
    base(ax,0,M)
    for i,(key,d) in enumerate([('error',own),('swapped',swap)]):
        v=d[d.alarm>=0]
        x=np.sort((v.alarm-v.onset).to_numpy())/1000
        y=np.arange(1,len(x)+1)/len(x)*100
        curve(ax,np.r_[-9,x,9],np.r_[0,y,100],STYLE[key][0],STYLE[key][2],1.44,drawstyle='steps-post')
        ids=np.ceil(np.array([.25,.75])*len(x)).astype(int)-1
        point(ax,x[ids],y[ids],STYLE[key][0],STYLE[key][1],4.2,True)
    note(ax,-8.6,88,'Early',M)
    p.heading(188,159,'e','Correct follow-up states')
    p.text(189,174,'Rule',M,fs=8.2);p.text(367,174,'Mean (%)',M,'right',8.2)
    ax=p.ax(255,183,80,92,'x')
    ax.set(ylim=(6.5,-.5));dotaxis(ax,[0,50,100],(-3,103))
    values=[]
    for i,(key,label) in enumerate([('known','Known time'),('error','Own alarm'),('swapped','Swapped'),('uniform','Uniform'),('early','Fixed early'),('release','Less decay'),('base','Unchanged')]):
        a=rows(key); m=100*a.fraction.mean();y=183+(i+.5)*92/7
        col=STYLE[key][0] if 1<=i<=2 else M
        p.text(189,y,label,col,fs=8.12,bold=1<=i<=2)
        p.text(368,y,f'{m:.2f}',col,'right',8.22,1<=i<=2)
        curve(ax,[0,m],[i,i],mix(col,.53),lw=1.5)
        point(ax,m,i,col,'o' if i!=2 else 's',5.6)
        values.append([key,len(a),a.cost.mean(),m,100*a.strict.mean()])
    p.text(296,297,'Mean fraction (%)',C,'center',8.4)
    p.datafile('counts',pd.DataFrame(hist,columns=['arm','change_lo','change_hi','start_lo','start_hi','runs']))
    p.datafile('lag',pd.DataFrame(lagout,columns=['arm','lag_updates','ecdf_percent']))
    p.datafile('timing',pd.DataFrame(stats,columns=['arm','n','not_triggered','early','q25','median','q75','cost','fraction']))
    p.datafile('outcomes',pd.DataFrame(values,columns=['arm','n','mean_cost','fraction_pct','strict_pct']))
    from article_protocol import prepend
    prepend(p,own,swap)
    p.save()

def ratings():
    p=Page('Fig6',365,'Does a pulse improve the selected rating?',
      'Across three Jester designs, a concentration-triggered pulse gains over unchanged training. Reducing weight decay at that same alarm is competitive or better. LinUCB obtains higher average ratings. Bottom panels use the fixed items from the first file.')
    d=p.csv('contrasts',FIELD); j=p.csv('jester_runs',FIELD); traces=p.csv('jester_curve',FIELD)
    p.heading(1,7,'a','Selected ratings on Jester')
    p.text(369,7,'Pulse minus comparator',M,'right',8.15)
    p.key(2,22,'Pulse higher',B,'o',None,9,False)
    p.key(87,22,'Pulse lower',R,'s',None,9,False)
    p.key(169,22,'Open if 95% interval includes zero',M,'o','-',15,True)
    arms=[('base','Unchanged'),('swapped','Swapped time'),('early','Early pulse'),('uniform','Uniform'),
          ('pause','Pause decay'),('release','Reduce decay'),('both','Both at alarm'),
          ('lower','Low throughout'),('off','No decay'),('linucb','LinUCB')]
    y0=46; step=13.2; hh=step*10
    p.text(2,36,'Comparator',M,fs=8.28,bold=True)
    for i,(k,name) in enumerate(arms):
        p.text(2,y0+step*(i+.5),name,C,fs=8.07,bold=k=='release')
    contrasts=[]
    for mi,(mode,title) in enumerate([('fixed','File 1, fixed'),('shuffle','File 1, shuffled'),('second','File 2, fixed')]):
        x=76+100*mi
        p.text(x+46,36,title,C,'center',8.38,True)
        a=p.ax(x,y0,89,hh,'x')
        a.set(ylim=(9.5,-.5))
        dotaxis(a,[-.3,-.15,0,.15],(-.352,.204),['−.30','−.15','0','+.15'])
        a.axvspan(-.352,0,color='#FBF5F0',lw=0,zorder=-3);a.axvspan(0,.204,color='#F1F7FB',lw=0,zorder=-3)
        base(a,0,K)
        for y in [3.5,6.5,8.5]:a.axhline(y,color=G,lw=.6,zorder=1)
        for i,(k,label) in enumerate(arms):
            rev=k=='linucb'
            q=d[(d['mode']==mode)&(d.left==(k if rev else 'monitor'))&(d.right==('monitor' if rev else k))&(d.metric=='mean')]
            assert len(q)==1
            z=q.iloc[0];m,lo,hi=(-z['mean'],-z.hi,-z.lo) if rev else (z['mean'],z.lo,z.hi)
            s=j[j['mode']==mode].pivot(index='run',columns='arm',values='mean')
            assert len(s)==128 and abs((s.monitor-s[k]).mean()-m)<1e-8
            assert -.352<=lo<=m<=hi<=.204
            color=B if m>=0 else R
            interval(a,m,i,lo,hi,color,'o' if m>=0 else 's',True,lo<=0<=hi,3.82,2)
            contrasts.append([mode,k,m,lo,hi,int(z.units)])
    p.rule(1,44,W-2,44,M,.65)
    for y in [4,7,9]:p.rule(1,y0+step*y,71,y0+step*y,G,.58)
    p.text(221,200,'Difference in rating points',C,'center',8.45)
    p.heading(1,222,'b','Cumulative shortfall')
    p.heading(193,222,'c','Gain over unchanged')
    keys=['base','monitor','release','off','linucb']
    p.keys(keys,[1,83,160,237,311],238,14,{'release':'Less decay'})
    v=traces[traces['mode']=='fixed'].pivot(index='t',columns='arm',values='mean')
    t=v.index.to_numpy();assert t[-1]==19181
    tracks=[]
    for i in range(2):
        ax=p.ax([33,221][i],250,138,85)
        ax.set(xlim=(0,19.45),xticks=[0,5,10,15,19.181],xticklabels=['0','5','10','15','19.18'],xlabel='Users (thousands)')
        if i:
            ax.set(ylim=(-.015,.47),yticks=[0,.1,.2,.3,.4],yticklabels=['0','.1','.2','.3','.4'],ylabel='Gain per user')
            zero(ax)
        else:ax.set(ylim=(0,75),yticks=[0,15,30,45,60,75],ylabel='Points (thousands)')
        for h,k in enumerate(keys):
            if i and k=='base':continue
            gain=(v['base']-v[k])/t
            if not i:tracks.extend(zip([k]*len(t),t,v[k],gain))
            x=t/1e3 if i else np.r_[0,t]/1e3
            y=gain if i else np.r_[0,v[k]]/1000
            series(ax,x,y,k,h,13,1,3.1,lw=1.2)
    p.datafile('contrasts',pd.DataFrame(contrasts,columns=['design','comparator','pulse_minus_comparator','low','high','units']))
    p.datafile('time',pd.DataFrame(tracks,columns=['arm','users','shortfall','relative_gain_per_user']))
    p.save()

def digits():
    p=Page('FigS5',384,'Why endpoint, duration and reward rank policies differently on digits',
      'The first two rows track class separation, qualifying histories, false positives and reward on real inputs with simulated rewards. The bottom panels show the fraction of histories meeting each duration requirement. Uniform exploration leads no decay at 50 percent, but trails it at 99 percent.')
    d=p.csv('digits_runs',FIELD)
    dd=p.csv('digits_curve',FIELD)
    keys=['early','uniform','off','both'];t=np.arange(0,17001,250)
    p.keys(keys,[2,89,171,260],8,15)
    panels=[('a','Half score gap','half_gap',(-.05,1.34),[0,.3,.6,.9,1.2],1),
            ('b','Qualifying histories (%)','pass',(-4,104),[0,25,50,75,100],100),
            ('c','False-positive rate (%)','fp',(-.2,6.14),[0,2,4,6],100),
            ('d','Reward (thousands)','cum',(-.26,6.58),[0,2,4,6],.001)]
    out={};times=[];profiles=[];summary=[]
    for arm,raw in d.groupby('arm'):
        v=raw.fraction.to_numpy();assert len(v)==256
        t0=np.unique(np.r_[0,v,.5,.90,.99,1])
        counts=(v[:,None]>=t0).sum(axis=0)
        lo,hi=wilson(counts,len(v))
        assert counts[-1]==raw.all_states.sum()
        profiles.extend(zip([arm]*len(t0),t0,counts,counts/len(v),lo,hi))
        summary.append([arm,len(v),v.mean(),*np.quantile(v,[.1,.25,.5,.75,.9]),*(int((v>=t1).sum()) for t1 in [.5,.9,.99,1]),raw['last'].sum(),raw.total.mean()])
        if arm not in keys:continue
        parts=[]
        for batch in [0,1]:
            f=p.track(ROOT/'field'/'digits'/f'{batch}_{arm}.npz')
            with np.load(f) as inp:
                z=inp['traces'];ok=inp['ok']
                assert z.shape==(69,6,128) and ok.shape==(5001,128)
                assert np.array_equal(z[48:,2,:]>=.9-1.e-12,ok[::250].astype(bool))
                assert np.allclose(ok.mean(0),raw[raw.batch==batch].sort_values('run').fraction,atol=1.e-10)
                parts.append(z)
        z=np.concatenate(parts,axis=2)
        tr={'pass':(z[:,2,:]>=.9-1e-12).astype(float),'fp':z[:,4,:],'half_gap':z[:,1,:],'cum':z[:,5,:]}
        base_d=dd[dd.arm==arm].groupby(['metric','t'])['mean'].mean()
        for metric,a in tr.items():
            if metric!='pass':assert np.allclose(a.mean(1),base_d.loc[metric].to_numpy(),atol=1e-7)
            times.extend(zip([arm]*len(t),[metric]*len(t),t,a.mean(1),a.std(1,ddof=1)/16))
        out[arm]=(tr,t0,counts/len(v),lo,hi)
    for j,(letter,title,k,lim,ticks,mul) in enumerate(panels):
        X=1+189*(j%2);Y=26+(j//2)*103
        p.heading(X,Y,letter,title)
        ax=p.ax(X+26,Y+12,145,72)
        ax.set(xlim=(0,17.22),xticks=[0,3,6,9,12,15,17],ylim=lim,yticks=ticks)
        if j<2:ax.tick_params(axis='x',labelbottom=False)
        if j==0:ax.set_yticklabels(['0','.3','.6','.9','1.2'])
        ax.axvspan(12,17,facecolor='#F3EDE1',lw=0,zorder=-2)
        ax.axvline(12,color='#796C55',ls=DOT,lw=.68)
        for i,arm in enumerate(keys):
            z=out[arm][0][k]*mul;y=z.mean(1);se=z.std(1,ddof=1)/16
            assert y.min()>=lim[0] and y.max()<=lim[1]
            series(ax,t/1000,y,arm,i,11,1,3.1,lw=1.25)
    p.text(184,235,'Updates since change (thousands)    ·    Shading marks follow-up',M,'center',8.12)
    p.heading(1,254,'e','Duration requirement')
    p.heading(192,254,'f','Detail at 90–100%')
    for j in range(2):
        ax=p.ax(34+188*j,267,142,85)
        ax.set(ylim=(-2,102),yticks=[0,25,50,75,100],ylabel='Histories (%)' if j==0 else '',
               xlim=(90,100.18) if j else (0,100.8),xticks=[90,92,94,96,98,100] if j else [0,25,50,75,100])
        ax.set_xlabel('Required fraction (%)')
        if j==0:
            ax.axvspan(90,100,facecolor=LIGHT,zorder=-3)
            ax.axvline(90,color=M,ls=DOT,lw=.74)
        for i,k in enumerate(['uniform','off']):
            _,x,y,lo,hi=out[k];c,m,l=STYLE[k]
            ax.fill_between(100*x,100*lo,100*hi,step='pre',color=c,alpha=.14,lw=0)
            curve(ax,100*x,100*y,c,l,lw=1.34,drawstyle='steps-pre')
            for target in ([.5,.9] if not j else [.9,.99,1.]):
                idx=np.flatnonzero(x==target)[0]
                point(ax,x[idx]*100,y[idx]*100,c,m,4.0,True,clip_on=False)
    p.datafile('profile',pd.DataFrame(profiles,columns=['arm','required_fraction','count','share','wilson_lo','wilson_hi']))
    p.datafile('summary',pd.DataFrame(summary,columns=['arm','n','mean','p10','p25','p50','p75','p90','at50','at90','at99','all','final','reward']))
    p.datafile('learning',pd.DataFrame(times,columns=['arm','metric','update','mean','se']))
    p.save()

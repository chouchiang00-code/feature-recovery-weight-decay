"""New main figures. Summary CSVs are plotted without fitting curves to rates."""
from plotting import *
def map_depth():
    t=csv('E3_rates.csv')
    p=csv('E5_midpoints.csv')
    g=fig(364)
    head(g,1,8,'a','Crossing by time 120')
    head(g,246,8,'b','Slice at decay 0.0085')
    cmap=LinearSegmentedColormap.from_list('rate',['#F5F8FB','#CBE3EC','#78B8CB','#217FA2','#003B60'])
    a=ax(g,42,36,187,125)
    z=t.pivot(index='lam',columns='s0',values='contact_mean')
    assert (t.contact_count==t.retained_count).all()
    xedges=np.arange(32)*.005+.0175
    yedges=np.arange(26)*.0005+.00375
    pc=a.pcolormesh(xedges,yedges*1000,z.to_numpy()*100,shading='flat',vmin=0,vmax=100,cmap=cmap,edgecolors='face',linewidth=.39)
    th=t.drop_duplicates('lam')
    for field,col,ls in [('s_infinite',R,(0,(4,2))),('s_T',INK,'-')]:
        a.plot(th[field],th.lam*1000,c=col,ls=ls,lw=1.4,path_effects=[pe.Stroke(linewidth=2.8,foreground='white'),pe.Normal()])
    a.axhline(8.5,c='#6E7883',ls=(0,(1.3,1.8)),lw=1.,path_effects=[pe.Stroke(linewidth=2.,foreground='white'),pe.Normal()])
    a.set(xticks=[.02,.05,.08,.11,.14,.17],yticks=[4,7,10,13,16],xlabel='Initial factor size',ylabel=r'Decay  ($\times 10^{-3}$)')
    a.tick_params(labelsize=8.3)
    cax=ax(g,48,20,81,6)
    cb=g.colorbar(pc,cax=cax,orientation='horizontal',ticks=[0,50,100])
    cb.ax.tick_params(labelsize=7.6,length=1.3,pad=.8)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.outline.set_visible(False)
    txt(g,137,23,'Crossing rate (%)',8.4)
    b=ax(g,279,36,160,125)
    sl=t[np.isclose(t.lam,.0085)]
    for sval,col,ls in ((sl.s_infinite.iloc[0],R,(0,(4,2))),(sl.s_T.iloc[0],INK,'-')):
        b.axvline(sval,color=col,ls=ls,lw=1.2)
    b.set(xlim=(.043,.127),xticks=[.05,.07,.09,.11],ylim=(-4,104),yticks=[0,25,50,75,100],xlabel='Initial factor size',ylabel='Crossing rate (%)')
    b.grid(axis='y')
    b.errorbar(sl.s0,sl.contact_mean*100,yerr=100*np.maximum(0,np.stack([sl.contact_mean-sl.contact_low,sl.contact_high-sl.contact_mean])),fmt='o',c=B,mec='white',mew=.45,ms=4.7,elinewidth=1.05,capsize=1.5,clip_on=True)
    def rate_label(value):
        cell=sl[np.isclose(sl.s0,value)]
        assert len(cell)==1
        return f'{int(cell.contact_count.iloc[0])}/{int(cell.n.iloc[0])}'
    b.text(.090,69,rate_label(.090),fontsize=8.7,color=B,va='top')
    b.text(.081,29,rate_label(.085),fontsize=8.7,color=B,ha='right')
    for x,lab,ls,col in [(47,'Threshold for growth',(0,(4,2)),R),(251,'Contact at time 120','-',INK)]:
        g.add_artist(Line2D([x/W,(x+17)/W],[1-201/g.H]*2,color=col,lw=1.4,ls=ls,transform=g.transFigure))
        txt(g,x+21,201,lab,9)
    line(g,1,447,213)
    head(g,1,226,'c','Two factors')
    head(g,215,226,'d','Three to six factors')
    txt(g,22,244,'Step size',8.9,MUTED)
    stepkey(g,244,76)
    txt(g,443,244,'Different horizontal scales',8.4,MUTED,ha='right')
    for idx,(ds,xx,ww) in enumerate([([2],54,120),([3,4,5,6],251,186)]):
        a=ax(g,xx,256,ww,76)
        a.axvline(0,color='#475C6B',lw=.9,ls='--')
        a.grid(axis='x')
        for j,d in enumerate(ds):
            rows=p[(p.d==d)&(p.support==('extended' if d==2 else 'planned'))]
            for r in rows.itertuples():
                k=STEPS.index(r.eta)
                y=(k if d==2 else j+(k-1)*.244)
                vx=100*(r.ratio-1.)
                a.plot(100*(np.array([r.ratio_lo,r.ratio_hi])-1.),[y,y],lw=1.,c=CL[k])
                a.plot(vx,y,marker=MS[k],color=CL[k],ms=4.2,ls='none',mfc='white' if (d==2 and k==0) else CL[k],mew=.85)
        if not idx:
            a.set(xlim=(-3,26),xticks=[0,10,20],yticks=range(3),yticklabels=['0.01','0.0025','0.000625'],ylim=(2.52,-.52))
        else:
            a.set(xlim=(-.45,.45),xticks=[-.4,-.2,0,.2,.4],yticks=np.arange(4),yticklabels=['3','4','5','6'],ylim=(3.5,-.5),ylabel='Factors')
        a.set_xlabel('Midpoint error (%)')
        a.tick_params(axis='y',length=0)
    end(g,'Fig5',['tables/E3_rates.csv','tables/E5_midpoints.csv'],'Finite-time crossing and the dependence on product depth')

def policies():
    z=csv('E1_all.csv')
    v=csv('E1_validation.csv')
    t=csv('E1_predictions.csv')
    g=fig(387)
    for d,x in [(2,68),(3,271)]:
        head(g,2 if d==2 else 241,8,'a' if d==2 else 'b','Two factors' if d==2 else 'Three factors')
        a=ax(g,x,42,163,131)
        a.set(ylim=(8.65,-.65),xlim=(-3.,103.),xticks=[0,25,50,75,100],xlabel='Retention (%)')
        a.grid(axis='x')
        a.axvline(90,c=MUTED,ls=(0,(2,2)),lw=.9,zorder=1)
        a.axhspan(2.5,5.5,fc=BG,zorder=-10)
        a.set_yticks(range(9),['Fixed','200','800']*3)
        a.tick_params(axis='y',length=0,labelsize=8.4)
        for k in range(3):
            if d==2:
                a.text(-35,3*k+1,chr(65+k),va='center',ha='center',weight='bold',color=MUTED,fontsize=9.7,clip_on=False)
            for l,(pulse,spread) in enumerate([('fixed','fixed_spread'),('fit200','spread200'),('fit800','spread800')]):
                y=3*k+l
                sub=z[(z.d==d)&(z.world==k)].set_index('arm')
                dots=[sub.loc[arm] for arm in [spread,pulse]]
                a.plot([100*q.retained_mean for q in dots],[y]*2,lw=1.2,c='#97A9B4')
                for n,(row,c,m) in enumerate(zip(dots,(R,B),('s','o'))):
                    a.plot([row.retained_low*100,row.retained_high*100],[y,y],c=c,lw=1.4,zorder=3)
                    a.plot(row.retained_mean*100,y,marker=m,markersize=4.4,mec=c,mew=1.0,mfc=c if n else 'white',zorder=4,ls='none')
    mark(g,7,25,B,'o','Pulse')
    mark(g,59,25,R,'s','Spread',open=True)
    txt(g,124,25,'Fixed, or fitted after 200 or 800 updates',8.8)
    txt(g,445,25,'Dashed line at 90%',8.5,MUTED,ha='right')
    line(g,1,447,212)
    head(g,2,225,'c','Two factors, setting B')
    head(g,233,225,'d','Three factors, setting B')
    mark(g,7,243,B,'o','Plain, 2')
    mark(g,69,243,B,'s','Plain, 8',open=True)
    mark(g,133,243,T,'o','Adjusted, 2')
    mark(g,211,243,T,'s','Adjusted, 8',open=True)
    txt(g,444,243,'Pilot duration in rescaled time',8.55,MUTED,ha='right')
    x0=np.arange(3)
    for i,d in enumerate([2,3]):
        a=ax(g,[35,267][i],260,176,93)
        a.set(xlim=(-.40,2.4),ylim=(64,96),yticks=[65,75,85,90,95],xticks=x0,xticklabels=['0.01','0.0025','0.000625'],xlabel='Step size',ylabel='Retention (%)')
        a.grid(axis='y',lw=.43)
        for j,(rule,c,sym,pilot,offset) in enumerate([('plain',B,'o',2,-.215),('plain',B,'s',8,-.075),('adjusted',T,'o',2,.075),('adjusted',T,'s',8,.215)]):
            y=v[(v.d==d)&(v.world==1)&(v.rule==rule)&(v.a==pilot)].sort_values('eta',ascending=False)
            pred=t[(t.d==d)&(t.world==1)&(t.a==pilot)]['limit_'+rule].iloc[0]
            if rule=='plain' or pilot==2:
                a.axhline(pred*100,c=c,lw=.88,ls=(0,(3,2)),zorder=1)
            a.errorbar(x0+offset,y.retained_mean*100,yerr=100*np.array([y.retained_mean-y.retained_low,y.retained_high-y.retained_mean]),color=c,fmt=sym,mfc='white' if pilot==8 else c,ms=4.,mew=.85,elinewidth=.9,capsize=1.5,ls='none')
        a.tick_params(labelsize=8.4)
    end(g,'Fig6',['tables/E1_all.csv','tables/E1_validation.csv','tables/E1_predictions.csv'],'Concentration of a fitted budget and allowance for estimation noise')

def network():
    t=csv('E2_pooled.csv')
    c=csv('E2_contrasts.csv')
    g=fig(358)
    head(g,2,8,'a','5,000 updates before the change')
    head(g,240,8,'b','15,000 updates before the change')
    items=[('early','Early',B,'o'),('late','Late',P,'^'),('uniform','Uniform',R,'s'),('weaker','Reduced decay',T,'D'),('base','Unchanged',K,'x')]
    for (arm,lab,col,m),x in zip(items,[14,82,146,229,349]):
        mark(g,x,27,col,m,lab,9.25,open=(arm in ('late','uniform','weaker')))
    rows=[(j,k) for j in ('tanh','relu') for k in [1,2,3]]
    for j,pre in enumerate((5000,15000)):
        a=ax(g,[53,278][j],41,165,166)
        a.set(xlim=(-4,104),xticks=[0,25,50,75,100],yticks=np.arange(6),yticklabels=['tanh 1','tanh 2','tanh 3','ReLU 1','ReLU 2','ReLU 3'],ylim=(5.53,-.53),xlabel='Mean fraction of checks passed (%)')
        a.grid(axis='x')
        a.tick_params(axis='y',length=0,pad=5)
        for i,(act,L) in enumerate(rows):
            if i%2==1:a.axhspan(i-.5,i+.5,color=BG,zorder=-9)
            if i==2:a.axhline(2.5,color='#98AFBF',lw=.75)
            for k,(arm,_,col,m) in enumerate(items):
                row=t[(t.pre==pre)&(t.hidden==L)&(t.activation==act)&(t.arm==arm)].iloc[0]
                y=i+(k-2)*.18
                a.plot(row.value90_mean*100,y,marker=m,color=col,ms=3.28 if m!='x' else 3.7,mfc=col if arm=='early' else 'white',mew=.86,ls='none')
    line(g,1,447,243)
    head(g,2,256,'c','Early minus uniform, 5,000 updates')
    head(g,240,256,'d','Early minus uniform, 15,000 updates')
    for j,pre in enumerate((5000,15000)):
        a=ax(g,[53,278][j],269,165,57)
        a.set(xlim=(-6,72),xticks=[0,20,40,60],yticks=np.arange(6),yticklabels=['1','2','3','1','2','3'],ylim=(5.53,-.53),xlabel='Paired difference (percentage points)')
        a.tick_params(axis='y',length=0,labelsize=7.9)
        a.axvline(0,c=MUTED,lw=.83,ls=(0,(3,1.5)))
        a.grid(axis='x')
        a.axhspan(2.5,5.5,fc=BG,zorder=-10)
        for i,(act,L) in enumerate(rows):
            h=c[(c.pre==pre)&(c.hidden==L)&(c.activation==act)&(c.right=='uniform')].iloc[0]
            color=B if i<3 else P
            a.plot([h.low*100,h.high*100],[i,i],c=color,lw=1.2)
            a.plot(h['mean']*100,i,marker='o' if i<3 else '^',ms=3.4,mfc='white' if h.degenerate else color,mew=.85,mec=color,ls='none')
        for i,ss in enumerate(('tanh','ReLU')):
            a.text(-17.0,i*3+1,ss,va='center',fontsize=8.5,ha='center')
    end(g,'Fig8',['tables/E2_pooled.csv','tables/E2_contrasts.csv'],'Exploration schedules in fully connected networks on the digit task')
if __name__=='__main__':
    with mpl.rc_context(RC):
        map_depth()
        policies()
        network()

"""Supplemental figures: full depth curves and distributions of duration."""
from plotting import *
def depth():
    t=csv('E5_rates.csv')
    g=fig(402)
    txt(g,16,8,'Step size',9.,MUTED)
    stepkey(g,8,78)
    txt(g,443,8,'512 histories per point',8.75,MUTED,ha='right')
    for i,d in enumerate(range(2,7)):
        x=38+(i%2)*228
        y=45+(i//2)*127
        a=ax(g,x,y,171,78)
        head(g,x-36,y-16,chr(97+i),['Two','Three','Four','Five','Six'][i]+' factors')
        r=t[(t.d==d)&(t.grid_id!=13)]
        if d==2:
            a.axvspan(.85,1.15,fc='#EDF3F7')
            a.set(xlim=(.46,2.04),xticks=[.5,.75,1.,1.25,1.5,1.75,2.])
        else:
            a.set(xlim=(.842,1.158),xticks=[.85,.90,.95,1.,1.05,1.10,1.15])
        a.set(yticks=[0,25,50,75,100],ylim=(-6,106),ylabel='Crossing (%)',xlabel=r'Initial size / predicted size')
        a.tick_params(axis='x',labelsize=8.1)
        a.grid(axis='y')
        a.axvline(1,lw=.9,c=MUTED,ls=(0,(3,2)))
        for j in (0,1,2):
            h=r[r.eta==STEPS[j]].sort_values('s0')
            a.plot(h.ratio,h.contact_mean*100,ls=['-',(0,(4,2)),(0,(1,1.8))][j],lw=1.,c=CL[j],marker=MS[j],ms=[4.35,3.3,2.4][j],mfc='white' if j<2 else CL[j],mew=.75)
    head(g,230,283,'f','Common and threshold slopes')
    # Absolute log slopes avoid conflating a similar factor with a similar initial score.
    a=ax(g,268,299,169,78)
    v=t[(t.eta==.01)&(t.grid_id==13)].sort_values('d')
    a.set_yscale('log')
    a.set(ylim=(1.e-16,1),yticks=[1.e-15,1.e-10,1.e-5,1.],xticks=range(2,7),xlim=(1.7,6.3),ylabel='Initial slope',xlabel='Number of factors')
    a.grid(axis='y')
    a.axhline(.001,color=R,lw=1.1,ls='--')
    a.plot(v.d,v.w_T,marker='o',lw=0.,ms=4.2,c=B)
    a.text(2.02,.005,'Fixed at 0.001',color=R,fontsize=8.1)
    a.text(3.24,2.e-11,r'Predicted $s_T^d$',color=B,fontsize=8.8)
    end(g,'FigS6',['tables/E5_rates.csv'],'Full set of finite-horizon crossing curves and slopes')
def ecdf():
    g=fig(317)
    r=csv('E1_unknown.csv.gz',True)
    w=csv('E4_clock.csv.gz',True)
    items=[('fit200','200 pilot steps',B,'-'),('fit800','800 pilot steps',R,(0,(4,1.8))),('informed','Known rewards',K,(0,(2,2))),('margin','Stop at margin',T,(0,(5,1,1.5,1)))]
    for (arm,title,c,ls),x in zip(items,[8,117,230,348]):
        g.add_artist(Line2D([x/W,(x+16)/W],[1-26/g.H]*2,color=c,ls=ls,transform=g.transFigure))
        txt(g,x+20,26,title,8.85)
    for i,d in enumerate([2,3]):
        x=40+224*i
        head(g,x-38,8,chr(97+i),'Pulse cost, '+str(d)+' factors')
        a=ax(g,x,41,172,87)
        for arm,lab,c,ls in items:
            values=r[(r.d==d)&(r.world==1)&(r.arm==arm)].cost.to_numpy()
            lo,hi=(0.,3.35) if d==2 else (0.,12.5)
            v=np.r_[lo,np.sort(values),hi]
            a.step(v,np.r_[0.,100*np.arange(1,len(values)+1)/len(values),100.],c=c,ls=ls,lw=1.2,where='post')
        a.set(xlim=(lo,hi),ylim=(-2,102),yticks=[0,25,50,75,100],ylabel='Cumulative (%)',xlabel='Exploration cost')
        a.grid(axis='y')
        head(g,x-38,177,chr(99+i),'Decay timing, '+str(d)+' factors')
        a=ax(g,x,197,172,87)
        sub=w[w.d==d]
        pair=sub.pivot(index='seed',columns='clock',values='first_q')
        diff=pair.round_scaled-pair.on_pull
        assert (pair.round_scaled>0).all() and (pair.on_pull>0).all()
        k=1000 if d==2 else 2000
        a.set(xlim=(-1.05*k,k*1.05),xticks=[-k,-.5*k,0,.5*k,k],ylim=(-2,102),yticks=[0,25,50,75,100],ylabel='Cumulative (%)',xlabel='Paired difference in crossing step')
        a.tick_params(axis='x',labelsize=8.25)
        a.grid(axis='y')
        a.axvline(0,c=K,lw=.82,ls='--')
        a.step(np.r_[-1.05*k,np.sort(diff),1.05*k],np.r_[0.,np.arange(1,len(diff)+1)*100/len(diff),100.],where='post',lw=1.32,c=B)
        a.text(.05,.75,str((diff==0).sum())+'/1,024\ntied',va='center',transform=a.transAxes,color=B,fontsize=8.65)
    line(g,1,447,164)
    end(g,'FigS7',['raw/E1_unknown.csv.gz','raw/E4_clock.csv.gz'],'Distributions of exploration cost and paired differences in crossing time')
if __name__=='__main__':
    with mpl.rc_context(RC):
        depth()
        ecdf()

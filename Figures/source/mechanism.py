"""Figure 1. The two feedback routes, deterministic growth, and counted histories."""
from layout import *
def draw(output):
    P=Plate('Fig1',269,'Action-dependent correction and recovery at equal exploration cost')
    model=json.loads((DATA/'model.json').read_text(encoding='utf-8'))
    growth=read('growth')
    case=read('retention')
    # The left return arrow always leaves the update. It does not carry reward.
    P.heading(2,9,'a','How the weights change')
    P.line(188,3,188,264,PALE,.65)
    x=96.
    P.block(26,27,140,38,FILL)
    P.center(x,38,'Score both actions',INK,9.9,True,bg=FILL)
    P.center(x,53,r'$0$  and  $Q(x)=b+wx$',INK,10.5,bg=FILL)
    P.line(x,65,x,73,MUTED,1.)
    P.center(x,81,'Choose an action',INK,9.5,True)
    P.line(x,89,x,97,MUTED,1.)
    for j,(mid,name,op,sym,color) in enumerate([
        (50,r'Safe  $(I=0)$','No correction',r'$\delta=0$',MUTED),
        (141,r'Risky  $(I=1)$','Prediction error',r'$\delta=\mathcal{R}-Q(x)$',BLUE)]):
        P.arrow([(x,97),(mid,97),(mid,110)],color,1.)
        P.center(mid,119,name,color,10,True)
        P.center(mid,134,op,INK,9.05)
        P.center(mid,149,sym,color,10.65)
        P.path([(mid,159),(mid,170),(x,170)],color,1.)
    P.arrow([(x,170),(x,182)],MUTED,1.)
    P.block(15.5,182.5,161,51.5,SKY)
    P.center(x,193,'Update the factors',INK,9.9,True,bg=SKY)
    P.txt(22,208,r'$z^{+}=$',INK,10.5,bg=SKY)
    P.center(68,208,r'$(1-\eta\lambda)\,z$',INK,10.8,bg=SKY)
    P.center(101,208,'+',INK,10.75,bg=SKY)
    P.center(138,208,r'$\eta I\delta x\,\nabla w(z)$',BLUE,10.65,bg=SKY)
    P.line(43,215.3,93,215.3,MUTED,.64)
    P.line(109,215.3,167,215.3,BLUE,.74)
    P.center(65,224,'Decay every step',MUTED,8.5,bg=SKY)
    P.center(138,224,'Risky pulls only',DARK,8.5,True,bg=SKY)
    P.line(x,234,x,245,MUTED,.93)
    P.center(x,253,'Next round',MUTED,9.05)
    P.arrow([(67,253),(4,253),(4,46),(25,46)],MUTED,.94)
    # The analytic curves and their marked starts are taken from the verified CSV.
    P.heading(201,9,'b','Growth while the policy is blind')
    x0,x1=252,442
    bottom,top=119,26
    X=lambda s:x0+s/.15*(x1-x0)
    Y=lambda r:bottom-(r+.010)/.025*(bottom-top)
    th=model['threshold']
    P.block(x0,top,X(th)-x0,bottom-top,'#FAF0E9')
    for tick in [-.008,0,.008]:
        yy=Y(tick)
        P.line(x0,yy,x1,yy,EDGE if tick==0 else PALE,.81 if tick==0 else .55)
        P.line(x0-3.2,yy,x0,yy,MUTED,.67)
        P.right(x0-5.4,yy,'0' if not tick else f'{tick:.3f}'.replace('-','−'),INK,8.78)
    P.center(207,(bottom+top)/2,'Relative growth rate',INK,9.23,rot=90)
    P.line(x0,top,x0,bottom,MUTED,.72)
    P.line(x0,bottom,x1,bottom,MUTED,.72)
    P.line(X(th),top,X(th),bottom,MUTED,.79,(0,(2.2,2.2)))
    for v in (0,.04,.08,.12,.15):
        P.line(X(v),bottom,X(v),bottom+3.2,MUTED,.7)
        P.center(X(v),bottom+10,'0' if not v else f'{v:.2f}',INK,8.84)
    P.center((x0+x1)/2,bottom+23,'Common factor size',INK,9.16)
    points={k:np.asarray([float(e[k]) for e in growth]) for k in ('factor','maximum','baseline')}
    for k,c,ls in [('maximum',BLUE,'-'),('baseline',RED,(0,(4.2,2.5)))]:
        P.path(list(zip(X(points['factor']),Y(points[k]))),c,1.65,ls)
    P.center(287.5,33.5,'Threshold',MUTED,8.93,bg='#FAF0E9')
    P.center(287.5,44.7,f'{th:.5f}',INK,9.65,True,bg='#FAF0E9')
    P.arrow([(302,51),(X(th)-3.5,Y(0)-3)],MUTED,.84,L=4.35,h=2.2)
    P.dot(X(th),Y(0),INK,'D',4.85,INK)
    for s in sorted(set(float(r['start']) for r in case)):
        i=np.argmin(abs(points['factor']-s))
        assert abs(points['factor'][i]-s)<1.e-8
        P.dot(X(s),Y(points['maximum'][i]),WHITE,'o',5.8,BLUE,1.42)
    P.txt(348,39,'Maximum',BLUE,9.18,True)
    P.right(x1-2,100.3,'Baseline',RED,9.12,True)
    # Schedule glyphs encode a common time window. The order of starts matches b.
    P.heading(201,163,'c','Retention at equal cost')
    P.right(453,163,'512 histories',MUTED,8.95)
    P.txt(202,183,'Schedule',MUTED,8.88,True)
    P.center(290,183,'Extra rate',MUTED,8.88,True)
    for x,v in [(356,.04),(423,.12)]:P.center(x,183,f'Start {v:.2f}',MUTED,8.88,True)
    P.line(201,192,454,192,MUTED,.73)
    for i,(key,color) in enumerate(zip(['early','late','uniform'],[BLUE,LAV,RED])):
        y=204+23*i
        P.txt(202,y,key.title(),INK,9.34)
        s=266
        e=314
        mid=(e+s)/2
        base=y+5.6
        height=11.2
        P.line(s,base,e,base,EDGE,.68)
        heights=(height,0) if i==0 else ((0,height) if i==1 else (height/2,height/2))
        for ll,rr,hh in zip([s,mid],[mid,e],heights):
            P.block(ll,base-hh,rr-ll,hh,[SKY,'#F2ECF7',WARM][i])
        P.path([(s,base),(s,base-heights[0]),(mid,base-heights[0]),(mid,base-heights[1]),(e,base-heights[1]),(e,base)],color,1.37)
        for xx,val in [(356,.04),(423,.12)]:
            r,=[a for a in case if a['schedule']==key and float(a['start'])==val]
            v=int(r['retained'])
            if v:P.block(xx-29,y-9.25,58,18.5,SKY)
            P.center(xx,y,f"{v} / {r['trials']}",DARK if v else INK,9.47,True if v else False,bg=SKY if v else WHITE)
        if i<2:P.line(201,y+11.5,454,y+11.5,PALE,.56)
    P.line(201,262,454,262,MUTED,.72)
    return P.save(output)
if __name__=='__main__':
    import sys
    with mpl.rc_context(STYLE):draw(Path(sys.argv[1]))

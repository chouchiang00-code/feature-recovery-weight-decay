"""Vector protocol for Fig. 5a and standalone exports.

The example is the first adjacent pair in unknown_runs.csv. All displayed
starts count completed updates. Its pulse begins at the following update.
"""
from article_style import *
from matplotlib.patches import Polygon, Circle
from matplotlib.font_manager import FontProperties
from matplotlib import font_manager as fm

BODY=156.
HEADER=BODY+9.
FOOT=27.
TITLE='Alarm rule and exchange of start times'
def records(own,swap):
    """Validate the full allocation, then retain the first pair in run order."""
    n=len(own)
    assert n==4096 and np.array_equal(own.index.values,np.arange(n))
    assert np.array_equal(own.onset.to_numpy(),swap.onset.to_numpy())
    take=own.alarm.to_numpy()
    received=swap.alarm.to_numpy()
    assert np.array_equal(received,take[np.arange(n)^1])
    assert ((take==-1)|(take<=14000)).all() and (take==-1).sum()==7
    assert np.allclose(own.cost.to_numpy().reshape(-1,2).sum(axis=1),
                       swap.cost.to_numpy().reshape(-1,2).sum(axis=1))
    first=own.loc[[0,1]]
    example=pd.DataFrame({'run':[0,1],'display':['A','B'],'onset':first.onset,
           'own_start':first.alarm,'swapped_start':swap.loc[[0,1]].alarm,
           'own_cost':first.cost,'swapped_cost':swap.loc[[0,1]].cost})
    for u in ('own','swapped'):
        example[u+'_lag']=example[u+'_start']-example.onset
    assert (example.own_lag>0).all() and example.swapped_lag[1]<0
    return example
def scene(pair,zh=False,letter=True):
    """A shared geometry for Matplotlib, SVG and the Draw working file.
    All distances are physical PDF points. Time has one linear mapping for
    the two columns. Each history retains its own change time.
    """
    shapes=[]
    def shape(kind,**kw):
        shapes.append(dict(kind=kind,**kw))
    def tx(x,y,en,cn='',col=C,z=8.2,align='center',bold=False):
        shape('text',x=x,y=y,s=cn if zh and cn else en,col=col,fs=z,ha=align,
              bold=bold,font='Microsoft YaHei' if zh and cn else FONT)
    def line(x,y,X,Y,col=M,lw=.75):
        shape('line',x=x,y=y,X=X,Y=Y,col=col,lw=lw)
    def box(x,y,w,h,col):
        shape('rect',x=x,y=y,w=w,h=h,col=col)
    def poly(xy,col,stroke=None,lw=.7):
        shape('poly',xy=xy,col=col,stroke=stroke,lw=lw)
    def tip(x,y,X,Y,col=M,lw=.88,length=4.05):
        u,v=X-x,Y-y
        rr=math.hypot(u,v)
        assert rr>length
        u*=length/rr;v*=length/rr
        line(x,y,X-u*.83,Y-v*.83,col,lw)
        poly([(X,Y),(X-u+.47*v,Y-v-.47*u),(X-u-.47*v,Y-v+.47*u)],col)
    def mark(x,y,j):
        if j==0:shape('dot',x=x,y=y,r=2.43,col=B)
        elif j==1:box(x-2.19,y-2.19,4.38,4.38,R)
        else:line(x,y-3.6,x,y+3.6,C,1.36)
    def block(x,w,label,sub,lzh,szh,fill,textcol):
        box(x,17,w,29,fill)
        tx(x+w/2,26,label,lzh,textcol,8.18,bold=True)
        tx(x+w/2,37,sub,szh,C,8.1)
    if letter:tx(1,7,'a',col=C,z=11.6,align='left',bold=True)
    tx(14.3 if letter else 1,7,TITLE,'报警规则与启动时刻互换',z=9.05,align='left',bold=True)
    tx(W-1,7,'4,096 runs in 2,048 pairs','4,096 次训练，共 2,048 对',M,8.12,'right')
    block(1,80,'First 16 risky pulls','Reference MSE','前 16 次风险动作','计算基准均方误差',LIGHT,C)
    block(94,78,'Next 8 risky pulls','Block MSE','每 8 次风险动作','计算组内均方误差',LIGHT,C)
    tip(81.3,31.5,93.5,31.5);tip(172.3,31.5,185.2,31.5)
    poly([(186,31.5),(195,17),(260,17),(269,31.5),(260,46),(195,46)],'#FFFFFF',M,.78)
    tx(227.5,26,'Block MSE >','组内均方误差',C,8.26,bold=True)
    tx(227.5,37,'4 × reference?','超过基准的 4 倍？',C,8.14,bold=True)
    tip(269.5,31.5,297.5,31.5,B,.92)
    tx(283.5,24,'Yes','是',B,8.12,bold=True)
    block(298,W-299,'Pulse next step','3,000 updates','下一步启动探索','持续 3,000 步',ICE,B)
    line(227.5,46.2,227.5,60.7);line(227.9,60.7,132.6,60.7);tip(133,60.7,133,46.6)
    tx(180,53.4,'No, test next block','否，检验下一组',M,8.06)
    tx(W-1,55.1,'No alarm by 14,000 → no pulse','到第 14,000 步仍未报警则不启动',M,8.03,'right')
    tx(1,55.1,'MSE = mean squared error','仅计入所选风险动作的误差',M,8.04,'left')
    line(1,67,W-1,67,G,.54)
    # The two columns show the first pair over the same window.
    L=[32.,234.];span=124.
    def pos(t,side):
        assert 5000<=t<=9000
        return L[side]+span*(t-5000)/4000.
    mark(49,76.8,0);tx(55,76.8,'Own start','依自身报警启动',B,8.25,'left',True)
    mark(155,76.8,2);tx(161,76.8,'Hidden change','未告知的变化时刻',C,8.15,'left')
    mark(264,76.8,1);tx(270,76.8,'Swapped start','互换后启动',R,8.25,'left',True)
    y0,y1=95.2,122.8
    for j,(key,col) in enumerate([('own_start',B),('swapped_start',R)]):
        origin=L[j]
        for i,row in enumerate(pair.itertuples()):
            y=[y0,y1][i]
            change,start=int(row.onset),int(getattr(row,key))
            xc,xs=pos(change,j),pos(start,j)
            tx(origin-31,y,'Run '+row.display,'训练 '+row.display,C,8.12,'left')
            line(origin,y,origin+span,y,G,.85)
            line(xc,y,xs,y,mix(col,.68),1.8)
            mark(xc,y,2)
            mark(xs,y,j)
            tx(xs,y-8.45,f'{start:,}',col=col,z=8.16,bold=True)
            tx(xc,y+8.45,f'{change:,}',col=C,z=8.0)
        # Identical scales, including the tick spacing and the end ticks.
        line(origin,138.6,origin+span,138.6,M,.6)
        for k in range(5000,9001,1000):
            x=pos(k,j)
            line(x,138.6,x,141.,M,.62)
            tx(x,147.3,f'{k:,}',col=M,z=8)
    # The crossing has an air gap to distinguish an exchange from a join.
    tip(166,y0,195,y1,M,1.,4.2)
    line(176.8,112.52,184.2,105.48,'#FFFFFF',3.8)
    tip(166,y1,195,y0,M,1.,4.2)
    tx(195,147.3,'Updates','更新步数',M,8.04)
    if not letter:
        line(1,156,W-1,156,G,.55)
        r=pair.loc[1]
        late=int(r.own_lag);early=-int(r.swapped_lag)
        tx(W/2,165.5,f'In the first pair, run B’s pulse moves from {late:,} updates after the change to {early:,} updates before it.',
           f'第一对中，训练 B 原本比环境变化晚 {late:,} 步启动探索脉冲，互换后比变化早 {early:,} 步。',C,8.1)
        tx(W/2,177,'Times count completed updates. Each pair keeps the same two schedules and total cost.',
           '时刻均按已完成的更新步数计。每对训练只互换启动时刻，总探索成本不变。',M,8.03)
    return shapes
def panel(fig,pair,frac=(0,0,1,1),zh=False,letter=True):
    pad=0 if letter else 6
    hh=BODY+2*pad+(0 if letter else FOOT)
    a=fig.add_axes(frac,zorder=25,frameon=False)
    a.set(xlim=(-pad,W+pad),ylim=(hh-pad,-pad))
    a.set_axis_off()
    for i,d in enumerate(scene(pair,zh,letter)):
        k=d['kind'];c=d['col'];z=2+i/100
        x,y=d.get('x'),d.get('y')
        if k=='text':
            a.text(x,y,d['s'],color=c,ha=d['ha'],va='center',fontsize=d['fs'],
                   fontweight='bold' if d['bold'] else 'normal',zorder=z,family=d['font'])
        elif k=='poly':
            a.add_patch(Polygon(d['xy'],closed=True,facecolor=c,edgecolor=d['stroke'] or 'none',lw=d['lw'],zorder=z))
        elif k=='line':
            a.plot([x,d['X']],[y,d['Y']],lw=d['lw'],solid_capstyle='butt',zorder=z,color=c)
        elif k=='rect':
            a.add_patch(Rectangle((x,y),d['w'],d['h'],fc=c,ec='none',zorder=z))
        elif k=='dot':
            a.add_patch(Circle((x,y),d['r'],fc=c,ec='none',zorder=z))
        else: raise ValueError(k)
    return a

def prepend(p,own,swap):
    pair=records(own,swap)
    old=p.h
    p.h=old+HEADER
    p.f.set_size_inches(W/72,p.h/72,forward=True)
    for ax in list(p.f.axes):
        x,y,w,h=ax.get_position(original=True).bounds
        ax.set_position([x,y*old/p.h,w,h*old/p.h])
    panel(p.f,pair,(0,1-BODY/p.h,1,BODY/p.h))
def export(folder,zh=False,dpi=600):
    """Save an editable standalone copy. Chinese labels need Microsoft YaHei."""
    if zh:fm.findfont(FontProperties(family='Microsoft YaHei'),fallback_to_default=False)
    folder=Path(folder); folder.mkdir(exist_ok=True,parents=True)
    mpl.rcParams.update(RC)
    df=pd.read_csv(FIELD/'unknown_runs.csv',float_precision='round_trip')
    rows=lambda key:df.loc[df.arm==key].set_index('run').sort_index()
    pair=records(rows('error'),rows('swapped'))
    pair.to_csv(folder/'first_pair.csv',index=False,lineterminator='\n',float_format='%.15g')
    fig=plt.figure(figsize=((W+12)/72,(BODY+12+FOOT)/72),dpi=144)
    panel(fig,pair,zh=zh,letter=False)
    fig.canvas.draw()
    rr=fig.canvas.get_renderer()
    boxes=[]
    for tx in fig.findobj(Text):
        if not tx.get_visible() or not tx.get_text().strip():continue
        box=tx.get_window_extent(rr)
        if box.width<.1:continue
        assert min(box.x0,box.y0,fig.bbox.width-box.x1,fig.bbox.height-box.y1)>1,tx.get_text()
        for b,t in boxes:
            assert min(b.x1,box.x1)-max(b.x0,box.x0)<1.3 or min(b.y1,box.y1)-max(b.y0,box.y0)<2,(t,tx.get_text())
        boxes.append((box,tx.get_text()))
    name='Fig5a_zh' if zh else 'Fig5a'
    title='报警规则与启动时刻互换' if zh else TITLE
    opts={'pdf':{'Title':title,'CreationDate':None,'ModDate':None},'svg':{'Title':title,'Date':None},'png':{'Title':title}}
    for ext,meta in opts.items():
        fig.savefig(folder/(name+'.'+ext),metadata=meta,dpi=dpi)
    print(name,len(boxes),'labels. No overlapping or clipped text.')
    plt.close(fig)
if __name__=='__main__':
    import argparse
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--export',type=Path,default=Path('protocol'))
    pa.add_argument('--zh',action='store_true',help='Include Chinese copy. Requires Microsoft YaHei.')
    pa.add_argument('--dpi',type=int,default=600)
    opt=pa.parse_args()
    export(opt.export,False,opt.dpi)
    if opt.zh:export(opt.export,True,opt.dpi)

"""Exploration scan (Experiment 1) and paired continuation (not Table 2's unpaired cohort)."""
from matplotlib.patches import Rectangle
from paths import DATA, DER, get
from model import wilson
from style import (Plate, mark, intervals, logticks, note, pct, RULE, INK, GRID, MUTE,
                   LINE, BAND, TEAL_PALE, GREEN, BLUE, LIGHT, PLUM, PALE_BLUE)

def draw():
    z=get(DATA/'table1_threshold.csv')
    table=get(DER/'gate_pairs.csv')
    p=Plate(315)
    p.label(1.2,8,'a')
    p.txt(41,8,'Terminal coefficient attainment',weight='bold',size=9.05)
    p.txt(316,8,'Near the boundary',ha='center',weight='bold',size=8.65)
    p.label(1.2,112,'b')
    p.txt(41,112,'Terminal coefficient',weight='bold',size=9.05)
    p.txt(316,112,'Linear weight scale',ha='center',weight='bold',size=8.65)
    a=p.ax(41,21,184,61)
    b=p.ax(41,124,184,61)
    az=p.ax(270,21,92,61)
    bz=p.ax(270,124,92,61)
    for ax in (a,b,az,bz):
        if ax in (a,b):
            logticks(ax,'x',[4,8,12,16,20,30,50,100])
            ax.set_xlim(3.72,108)
        elif ax==az:
            logticks(ax,'x',[12,14,16])
            ax.set_xlim(11.55,16.65)
        else:
            logticks(ax,'x',[14,20,30,50,100])
            ax.set_xlim(12.7,108)
        ax.axvspan(10,40/3,fc=BAND,ec='none')
        ax.axvline(40/3,ls=RULE,lw=.95,c=INK)
        if ax in (a,az):
            pct(ax,'y',ticks=[0,.5,1],pad=.075)
            use=z if ax==a else z[z.eps.between(.012,.016)]
            intervals(ax,use.eps.values*1000,use.recovered_rate.values,
                        use.recovered_ci95_low.values,use.recovered_ci95_high.values,
                        BLUE,'o','y',ms=3.75 if ax==a else 4.0,caps=2.1,lw=1)
        else:
            if ax==b:
                logticks(ax,'y',[1e-40,1e-30,1e-20,1e-10,1],
                         [r'$10^{-40}$',r'$10^{-30}$',r'$10^{-20}$',r'$10^{-10}$','1'])
                ax.set_ylim(1e-43,150)
                use=z
            else:
                ax.set(ylim=(-.10,1.62),yticks=[0,.5,1,1.5],yticklabels=['0','0.5','1','1.5'])
                use=z[z.eps>=.014]
                ax.axhline(.5,c=MUTE,ls=RULE,lw=.7)
            ax.grid(axis='y')
            intervals(ax,use.eps.values*1000,use.final_w_median.values,use.final_w_q25.values,
                      use.final_w_q75.values,GREEN,'D','y',ms=3.55,caps=1.95,lw=1.05)
    a.set_ylabel('Attained (%)')
    b.set_ylabel(r'Median $w_T$',labelpad=1.5)
    note(a,37,.505,'95% Wilson intervals',ha='center',size=8.3,
         bbox=dict(facecolor='white',edgecolor='none',pad=1.3))
    note(b,38,1e-21,'Interquartile range',ha='center',size=8.3,
         bbox=dict(facecolor='white',edgecolor='none',pad=1.3))
    note(az,14.28,.368,'47/300',ha='center',c=BLUE,size=8.15,weight='bold')
    p.txt(197,207,r'Exploration $\varepsilon$ ($\times10^{-3}$, log scale)',ha='center',size=8.65)
    p.rule(1,218,369)
    p.label(1.2,230,'c')
    p.txt(25,230,r'Identical predictions at the switch, $\varepsilon=0.008$',weight='bold',size=9.0)
    p.txt(309,230,'300 pairs',ha='center',size=8.55,weight='bold')
    ax=p.ax(50,247,117,40)
    pct(ax,pad=.055)
    ax.spines['left'].set_visible(False)
    ax.set(ylim=(-.5,1.5),yticks=[0,1],yticklabels=['Learned','Fixed'],xlabel='Attained (%)')
    ax.tick_params(axis='y',length=0)
    ge=[int(table.fixed_pass.sum()),int(table.iloc[1,1:].sum())]
    for j,k in enumerate(ge):
        col,m=(GREEN,'D') if j==0 else (INK,'o')
        lo,hi=wilson(k,300)
        intervals(ax,k/300,1-j,lo,hi,col,m,open=(j==1),caps=2.65,ms=4.5)
        note(ax,.77 if j==0 else .25,1-j,f'{k}/300',ha='center',c=col,weight='bold',size=8.5)
    p.rule(187,243,187,307,c=GRID)
    p.txt(307,246,'Fixed gate',weight='bold',ha='center',size=8.55)
    p.txt(226,260,'Learned gate',weight='bold',ha='center',size=8.55)
    for i,name in enumerate([r'$w_T\leq0.5$',r'$w_T>0.5$']):
        p.txt(282+53*i,260,name,ha='center',size=8.05)
        p.txt(226,277+i*20,name,ha='center',size=8.05)
        for j in range(2):
            v=int(table.iloc[i,j+1])
            p.layer.add_patch(Rectangle(
                  (257+53*j,268+20*i),50,18,fc=TEAL_PALE if v>10 else LIGHT,ec='none'))
            p.txt(282+53*j,277+20*i,str(v),ha='center',weight='bold' if v>0 else 'normal',
                  c=INK if v>0 else MUTE,size=9.3)
    p.save('Fig8')
if __name__=='__main__':
    draw()

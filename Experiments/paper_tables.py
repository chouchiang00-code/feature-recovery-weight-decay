"""Regenerate the exact LaTeX bodies used in the new article and supplement tables."""
from common import *
OUT=TAB/'tex'
OUT.mkdir(exist_ok=True)
def read(name,raw=False):
    return pd.read_csv((RAW if raw else TAB)/(name+'.csv'),float_precision='round_trip')
def make(name,rows):
    (OUT/(name+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf8',newline='\n')
def line(*args):return ' & '.join(map(str,args))+r'\\'
def dur(r):
    return f'{r.retained_mean*100:.1f} ({r.cost_mean:.3f})'
def scientific(x):
    mantissa, power = f'{x:.3e}'.split("e")
    return '$'+mantissa+r'\times 10^{'+str(int(power))+'}$'
def main():
    z=read('E4_rates').set_index(['d','clock'])
    rows=[]
    for kind,rule,level in [('round',r'$\lambda$',r'$\lambda$'),('on_pull_scaled',r'$\lambda I/\bar p$',r'$\lambda$'),('on_pull',r'$\lambda I$',r'$\lambda\bar p$'),('round_scaled',r'$\lambda\bar p$',r'$\lambda\bar p$')]:
        if kind=='on_pull':rows.append(r'\addlinespace[2pt]')
        vals=[]
        for d in (2,3):
            q=z.loc[d,kind]
            vals.extend([f'{q.shrink_integral_mean:.3f}',f'{q.t_or_censored_mean:,.0f}' if q.contact_mean==1. else '--',int(q.retained_count)])
        rows.append(line(rule,level,*vals))
    make('clock',rows)
    v=read('E1_all').set_index(['d','world','arm'])
    rows=[]
    for arm,lab in [('base','No intervention'),('fixed','Fixed pulse'),('fixed_spread','Fixed, spread'),('fit200','Fitted pulse, 200'),('spread200','Fitted spread, 200'),('fit800','Fitted pulse, 800'),('spread800','Fitted spread, 800'),('informed','Known parameters'),('margin','Stop at margin')]:
        if arm in ['fit200','fit800','informed']:rows.append(r'\addlinespace[1.8pt]')
        vals=[]
        for d in (2,3):
            row=v.loc[d,1,arm]
            vals.extend([int(row.retained_count),f'{row.cost_mean:.3f}',f'{row.cost_maximum:.3f}'])
        rows.append(line(lab,*vals))
    make('pilotcost',rows)
    e=read('E5_midpoints')
    th=read('E5_thresholds',True)
    rows=[]
    for r in th.itertuples():
        d=r.d
        p=e[(e.d==d)&(e.support==('planned' if d!=2 else 'extended'))].sort_values('eta',ascending=False)
        vals=[f'{w.ratio:.4f}' for w in p.itertuples()]
        rows.append(line(d,f'{r.s_infinite:.5f}' if d!=2 else '--',f'{r.s_T:.5f}' if d!=2 else scientific(r.s_T),f'{r.w_T:.6f}' if d!=2 else scientific(r.w_T),*vals))
    make('sdepth',rows)
    rows=[]
    diff=read('E1_contrasts').query("measure=='retained'").set_index(['d','world','left','right'])
    for d in (2,3):
        for j in range(3):
            if rows:rows.append(r'\addlinespace[2pt]')
            for idx,(a,b,rule) in enumerate([('fixed','fixed_spread','Fixed'),('fit200','spread200','200'),('fit800','spread800','800')]):
                x,y=v.loc[d,j,a],v.loc[d,j,b]
                q=diff.loc[d,j,a,b]
                rows.append(line(d if idx==0 else '',chr(65+j) if idx==0 else '',rule,f'{x.cost_mean:.3f}',int(x.retained_count),int(y.retained_count),f'{100*q["mean"]:.2f}',f'[{100*q.low:.2f}, {100*q.high:.2f}]'))
    make('sfitted',rows)
    val=read('E1_validation').set_index(['d','world','eta','a','rule'])
    pred=read('E1_predictions').set_index(['d','world','a'])
    av=read('E1_validation_contrasts').query("measure=='retained'").set_index(['d','world','eta','a'])
    rows=[]
    for d in (2,3):
        for j in range(3):
            if rows:rows.append(r'\addlinespace[2pt]')
            for a in (2,8):
                p=pred.loc[d,j,a]
                u=val.loc[d,j,.01,a,'plain']
                r=val.loc[d,j,.01,a,'adjusted']
                co=av.loc[d,j,.01,a]
                rows.append(line(d if a==2 else '',chr(65+j) if a==2 else '',a,f'{p.sigma_future:.2f}',f'{p.sigma_fit:.2f}',f'{p.limit_plain*100:.1f}',dur(u),dur(r),f'[{100*co.low:.1f}, {100*co.high:.1f}]'))
    make('spilot',rows)
    rows=[]
    ctrl=read('E1_exchange').set_index(['d','world','eta','a','rule'])
    for d in (2,3):
        for a in (2,8):
            if rows:rows.append(r'\addlinespace[2pt]')
            for eta in (.01,.0025,.000625):
                p=val.loc[d,1,eta,a,'plain']
                q=val.loc[d,1,eta,a,'adjusted']
                h=ctrl.loc[d,1,eta,a,'adjusted']
                rows.append(line(d if eta==.01 else '',a if eta==.01 else '',str(eta),dur(p),dur(q),f'{100*h.exchange:.2f}',f'{100*h["diff"]:.2f}',f'$[{100*h.lo:.2f}, {100*h.hi:.2f}]$'))
    make('scheck',rows)
    rows=[]
    allowance=read('E1_allowance').sort_values(['batch','d','world','eta','a'],ascending=[False,True,True,False,True])
    last=None
    for x in allowance.itertuples():
        key=(x.batch,x.d,x.world)
        if last is not None and last!=key:rows.append(r'\addlinespace[2pt]')
        f=x.pairs*2
        rates=[f'{100*v/f:.2f}' for v in (x.hold_direct,x.hold_adjusted,x.hold_equal)]
        ci=f'$[{-100*x.hi if x.hi else 0:.2f}, {-100*x.lo:.2f}]$' if x.se>0 else '--'
        label=chr(65+x.world) if x.batch=='validation' else r'B$^*$'
        rows.append(line(x.d if last!=key else '',label if last!=key else '',str(x.eta) if x.a==2 else '',x.a,f'{x.cost_shared:.3f}',*rates,f'{-100*x.diff_adj_equal if x.diff_adj_equal else 0:.2f}',ci))
        last=key
    make('sallow',rows)
    rows=[]
    r=read('E2_pooled').set_index(['pre','activation','hidden','arm'])
    c=read('E2_contrasts').query("right=='uniform'").set_index(['pre','activation','hidden'])
    for pre in [5000,15000]:
        for act in ['tanh','relu']:
            if rows:rows.append(r'\addlinespace[2pt]')
            for L in (1,2,3):
                vals=[]
                for arm in ('base','early','late','uniform','weaker'):
                    q=r.loc[pre,act,L,arm]
                    vals.append(f'{q.value90_mean*100:.2f}')
                h=c.loc[pre,act,L]
                ci=f'$[{100*h.low:.2f}, {100*h.high:.2f}]$' if not h.degenerate else '--'
                rows.append(line(f'{pre:,}' if L==1 else '',('ReLU' if act=='relu' else 'tanh') if L==1 else '',L,*vals,ci))
    make('smlp',rows)
    print('Produced',len(list(OUT.glob('*.tex'))),'LaTeX table bodies.')
if __name__=='__main__':main()

# Historical v1.0.0 layout only. For the current drawing use Figures/source/pulse.py.
"""Export the flowchart as labelled SVG layers and native Draw objects.
The press master is PulseFlow.pdf produced by typeset.py. No raster import."""
from layout_flow import *
from html import escape as E
import sys,re,os,math
from PIL import ImageFont
from functools import lru_cache

def mm(x):return f'{x*25.4/72:.5f}mm'
def px(x):return round(x*1000)
def color(s):return '#'+s if s else 'none'
def pad(s):return s.replace('   ·   ','\u2002·\u2002').replace('  ','\u00a0 ')
def runs(s):
    for tok in re.split(r'([_^]\{[^}]+\})',pad(s)):
        if not tok:continue
        if tok.startswith(('_','^')):
            yield (tok[2:-1].replace('*','∗'),'sub' if tok[0]=='_' else 'sup')
        else:yield (tok,'normal')

@lru_cache(maxsize=80)
def face(zh,b,sz):
    file=('msyhbd.ttc' if b else 'msyh.ttc') if zh else ('arialbd.ttf' if b else 'arial.ttf')
    path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/file
    if not path.is_file():return None
    return ImageFont.truetype(str(path),round(12*sz))
def measure(p):
    w=0.
    for s,pos in runs(p['text']):
        zh=bool(re.search('[\u3400-\u9fff]',s))
        size=p['fs']*(.73 if pos!='normal' else 1.)
        f=face(zh,p['b'],size)
        w+=f.getlength(s)/12 if f else size*len(s)*(.99 if zh else .63)
    return w
def svg(stage,lang):
    title='Calibrating an exploration pulse' if lang=='en' else '校准探索脉冲'
    descr='Three target probabilities correspond to 1,578, 1,803 and 2,027 updates at the cap. The last setting retains both correct decisions in 684 of 768 paired histories.' if lang=='en' else '三个目标概率对应最大探索率下的 1,578、1,803 和 2,027 步。90% 目标下，768 次训练中有 684 次持续保持正确决策。'
    a=['<?xml version="1.0" encoding="UTF-8"?>',
       f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{mm(WIDTH)}" height="{mm(HEIGHT)}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
       '<title id="title">'+title+'</title><desc id="desc">'+descr+'</desc>']
    a.append('<rect width="100%" height="100%" fill="white"/>')
    names={'a':'A  Conditions','b':'B  Pulse length','c':'C  Timing and retention'}
    for key in names:
        a.append(f'<g id="panel_{key}" inkscape:groupmode="layer" inkscape:label="{names[key]}">')
        for i,v in enumerate(stage.items):
            if v['group']!=key:continue
            k=v['kind'];x=v.get('x',0);y=v.get('y',0)
            attr=f'id="{key}_{k}_{i:03}"'
            if k=='text':
                fam='Microsoft YaHei, Arial, sans-serif' if re.search('[\u3400-\u9fff]',v['text']) else 'Arial, Helvetica, sans-serif'
                anchor=dict(L='start',C='middle',R='end')[v['a']]
                weight=700 if v['b'] else 400
                fs=v['fs']
                extra=.35 if 'YaHei' not in fam else .375
                a.append(f'<text {attr} x="{x:.4f}" y="{y+fs*extra:.5f}" text-anchor="{anchor}" fill="#{v["c"]}" font-family="{fam}" font-size="{fs}" font-weight="{weight}">'+''.join(E(s) if tag=='normal' else (f'<tspan font-size="73%" dy="{(.21 if tag=="sub" else -.38)*fs:.3f}">{E(s)}</tspan><tspan dy="{(-.21 if tag=="sub" else .38)*fs:.3f}">\u200b</tspan>') for s,tag in runs(v['text']))+'</text>')
                continue
            attr+=f' stroke="{color(v.get("stroke"))}" stroke-width="{v["lw"]}" fill="{color(v.get("fill"))}"'
            if k=='rect':a.append(f'<rect {attr} x="{x}" y="{y}" width="{v["w"]}" height="{v["h"]}" />')
            elif k=='circle':a.append(f'<circle {attr} cx="{x}" cy="{y}" r="{v["r"]}" />')
            else:
                pts=' '.join(f'{u:.5f},{t:.5f}' for u,t in v['points'])
                tag='polygon' if k=='poly' else 'polyline'
                a.append(f'<{tag} {attr} points="{pts}"/>')
        a.append('</g>')
    return '\n'.join(a+['</svg>'])+'\n'

def flat(stage,lang):
    ns={'office':'office','draw':'drawing','text':'text','style':'style','fo':'xsl-fo-compatible','svg':'svg-compatible','meta':'meta'}
    top=' '.join(f'xmlns:{k}="urn:oasis:names:tc:opendocument:xmlns:{v}:1.0"' for k,v in ns.items())
    header=f'''<?xml version="1.0" encoding="UTF-8"?>
<office:document {top} office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.graphics">
<office:font-face-decls><style:font-face style:name="Arial" svg:font-family="Arial"/><style:font-face style:name="YaHei" svg:font-family="Microsoft YaHei"/></office:font-face-decls>
<office:styles>
 <style:style style:name="default" style:family="graphic"><style:graphic-properties draw:stroke="none" draw:fill="none" draw:textarea-vertical-align="middle" /></style:style>
</office:styles>
<office:automatic-styles>
<style:page-layout style:name="PM"><style:page-layout-properties fo:page-width="{mm(WIDTH)}" fo:page-height="{mm(HEIGHT)}" style:print-orientation="landscape" fo:margin-top="0mm" fo:margin-bottom="0mm" fo:margin-left="0mm" fo:margin-right="0mm"/></style:page-layout>
<style:style style:name="DP" style:family="drawing-page"><style:drawing-page-properties draw:fill="solid" draw:fill-color="#FFFFFF"/></style:style>
<style:style style:name="TXT" style:family="graphic"><style:graphic-properties draw:stroke="none" draw:fill="none" draw:textarea-vertical-align="middle" draw:auto-grow-height="false" draw:auto-grow-width="false" draw:fit-to-size="false" fo:wrap-option="no-wrap" fo:padding-top="0mm" fo:padding-bottom="0mm" fo:padding-left="0mm" fo:padding-right="0mm"/></style:style>'''
    for k,vs in [('sub','-23% 73%'),('sup','36% 73%')]:
        header+=f'\n<style:style style:name="run{k}" style:family="text"><style:text-properties style:text-position="{vs}"/></style:style>'
    a=[];objects=[]
    for i,v in enumerate(stage.items):
        k=v['kind'];x=v.get('x',0);y=v.get('y',0);g=f'g{i}'
        name=f'{v["group"]}_{i:03}_{k}'
        if k=='text':
            b='bold' if v['b'] else 'normal';fs=v['fs'];align=dict(C='center',L='start',R='end')[v['a']]
            a.append(f'''<style:style style:name="P{i}" style:family="paragraph">
<style:paragraph-properties style:text-autospace="none" fo:text-align="{align}" fo:margin="0mm" fo:text-indent="0mm" fo:line-height="100%"/>
<style:text-properties fo:color="#{v['c']}" style:font-name="Arial" style:font-name-asian="YaHei" fo:font-size="{fs}pt" style:font-size-asian="{fs}pt" fo:font-weight="{b}" style:font-weight-asian="{b}" />
</style:style>''')
            w=measure(v)+(9.3 if lang=='zh' else 2.65);h=fs*(1.16 if fs==11 else 1.53)
            if align=='center':w=min(w,x*2-.15,(WIDTH-x)*2-.15);x-=w/2
            elif align=='end':w=min(w,x-.1);x-=w
            else:w=min(w,WIDTH-x-.1)
            sy=y-h/2-.28
            if sy<0:sy=0
            content=''.join(E(s) if tag=='normal' else f'<text:span text:style-name="run{tag}">{E(s)}</text:span>' for s,tag in runs(v['text']))
            objects.append(f'<draw:frame draw:name="{name}" draw:style-name="TXT" draw:layer="layout" svg:x="{mm(x)}" svg:y="{mm(sy)}" svg:width="{mm(w)}" svg:height="{mm(h)}"><draw:text-box><text:p text:style-name="P{i}">{content}</text:p></draw:text-box></draw:frame>')
            continue
        st,fill=v.get('stroke'),v.get('fill')
        stroke=(f'draw:stroke="solid" svg:stroke-color="#{st}" svg:stroke-width="{mm(v["lw"])}"' if st else 'draw:stroke="none"')
        inner=(f'draw:fill="solid" draw:fill-color="#{fill}"' if fill else 'draw:fill="none"')
        a.append(f'<style:style style:name="{g}" style:family="graphic"><style:graphic-properties {stroke} {inner} draw:stroke-linejoin="miter" svg:stroke-linecap="butt"/></style:style>')
        attr=f'draw:name="{name}" draw:style-name="{g}" draw:layer="layout"'
        if k=='line':
            (x1,y1),(x2,y2)=v['points']
            objects.append(f'<draw:line {attr} svg:x1="{mm(x1)}" svg:y1="{mm(y1)}" svg:x2="{mm(x2)}" svg:y2="{mm(y2)}"/>')
        elif k=='poly':
            xs,ys=zip(*v['points']);x=min(xs);y=min(ys);w=max(xs)-x;h=max(ys)-y
            pts=' '.join(f'{px(u-x)},{px(t-y)}' for u,t in v['points'])
            objects.append(f'<draw:polygon {attr} svg:x="{mm(x)}" svg:y="{mm(y)}" svg:width="{mm(w)}" svg:height="{mm(h)}" svg:viewBox="0 0 {px(w)} {px(h)}" draw:points="{pts}"/>')
        else:
            if k=='rect':w,h=v['w'],v['h'];tag='rect'
            else:
                w=h=v['r']*2;x-=v['r'];y-=v['r'];tag='ellipse'
            objects.append(f'<draw:{tag} {attr} svg:x="{mm(x)}" svg:y="{mm(y)}" svg:width="{mm(w)}" svg:height="{mm(h)}"/>')
    pre='''</office:automatic-styles>
<office:master-styles><draw:layer-set><draw:layer draw:name="layout"/></draw:layer-set><style:master-page style:name="standard" style:page-layout-name="PM" draw:style-name="DP" /></office:master-styles>
<office:body><office:drawing><draw:page draw:name="Calibration" draw:master-page-name="standard" draw:style-name="DP">'''
    return '\n'.join([header]+a+[pre]+objects+['</draw:page></office:drawing></office:body></office:document>'])+'\n'
if __name__=='__main__':
    out=Path(sys.argv[1] if len(sys.argv)>1 else 'editable')
    out.mkdir(exist_ok=True,parents=True)
    for code in ('en','zh'):
        f=build(code)
        stem='PulseFlow'+('_zh' if code=='zh' else '')
        for suffix,fun in [('svg',svg),('fodg',flat)]:
            (out/f'{stem}.{suffix}').write_text(fun(f,code),encoding='utf-8',newline='\n')
        print(stem,len(f.items),'elements,',sum(p['kind']=='text' for p in f.items),'text labels')

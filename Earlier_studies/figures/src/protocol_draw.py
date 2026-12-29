"""Write a flat, fully editable OpenDocument Drawing of the paired protocol.
Optional: use LibreOffice Draw to save each FODG as an ODG or as a PDF.
Only native geometry and text are used. No outline conversion or placed image.
"""
from article_protocol import scene,records,FOOT,BODY
from article_style import *
from xml.sax.saxutils import escape
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_agg import RendererAgg

def write_drawing(dest,zh=False):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(FIELD/'unknown_runs.csv',float_precision='round_trip')
    rows=lambda k:df[df.arm==k].set_index('run').sort_index()
    pair=records(rows('error'),rows('swapped'))
    shapes=scene(pair,zh,False)
    width=W+12; height=BODY+FOOT+12
    def mm(p):
        return f'{float(p)*25.4/72:.6f}mm'
    def pos(x,y,w,h):
        return f'svg:x="{mm(6+x)}" svg:y="{mm(6+y)}" svg:width="{mm(w)}" svg:height="{mm(h)}"'
    def fontstyle(d):
        face=d['font'];weight='bold' if d['bold'] else 'normal'
        return f'fo:font-family="{face}" style:font-family-asian="{face}" fo:font-size="{d["fs"]}pt" style:font-size-asian="{d["fs"]}pt" fo:font-weight="{weight}" style:font-weight-asian="{weight}" fo:color="{d["col"]}"'
    styles=[];lines=[]
    rr=RendererAgg(1600,800,144)
    for i,d in enumerate(shapes):
        k=d['kind'];fill=d['col'];x=d.get('x');y=d.get('y')
        s=f'ob{i}';n=f'Object {i+1:02} - {k}';props=''
        if k=='text':
            props='draw:fill="none" draw:stroke="none" draw:textarea-vertical-align="middle" draw:textarea-horizontal-align="left" draw:auto-grow-width="false" draw:auto-grow-height="false" fo:padding-left="0mm" fo:padding-right="0mm" fo:padding-top="0mm" fo:padding-bottom="0mm" fo:wrap-option="no-wrap" draw:fit-to-size="false"'
            props=props.replace('horizontal-align="left"','horizontal-align="'+d['ha']+'"')
            fp=FontProperties(family=d['font'],size=d['fs'],weight='bold' if d['bold'] else 'normal')
            measure=rr.get_text_width_height_descent(d['s'],fp,False)[0]/2
            w=min(width-1,measure+max(5,measure*.085))
            h=d['fs']+3.1
            ha={'left':'start','center':'center','right':'end'}[d['ha']]
            x-=w*{'start':0,'end':1,'center':.5}[ha]
            y-=h*.5+.54
            styles.append(f'<style:style style:name="p{i}" style:family="paragraph"><style:paragraph-properties fo:text-align="{ha}" style:text-autospace="none" fo:margin="0cm" fo:line-height="100%" style:writing-mode="lr-tb"/><style:text-properties {fontstyle(d)}/></style:style>')
            lines.append(f'<draw:frame draw:name="{n}" draw:style-name="{s}" {pos(x,y,w,h)}><draw:text-box><text:p text:style-name="p{i}">{escape(d["s"])}</text:p></draw:text-box></draw:frame>')
        elif k=='line':
            props=f'draw:fill="none" draw:stroke="solid" svg:stroke-width="{mm(d["lw"])}" svg:stroke-color="{fill}" svg:stroke-linecap="butt"'
            lines.append(f'<draw:line draw:name="{n}" draw:style-name="{s}" svg:x1="{mm(x+6)}" svg:y1="{mm(y+6)}" svg:x2="{mm(d["X"]+6)}" svg:y2="{mm(d["Y"]+6)}"/>')
        else:
            outline=d.get('stroke')
            props=f'draw:fill="solid" draw:fill-color="{fill}" '+(f'draw:stroke="solid" svg:stroke-width="{mm(d["lw"])}" svg:stroke-color="{outline}"' if outline else 'draw:stroke="none"')
            if k=='poly':
                a,b=np.array(d['xy']).T
                x=min(a);y=min(b);w=max(a)-x;h=max(b)-y
                pts=' '.join(f'{round(1000*(xi-x))},{round(1000*(yi-y))}' for xi,yi in d['xy'])
                lines.append(f'<draw:polygon draw:name="{n}" draw:style-name="{s}" {pos(x,y,w,h)} svg:viewBox="0 0 {round(w*1000)} {round(h*1000)}" draw:points="{pts}"/>')
            elif k=='dot':
                r=d['r']
                lines.append(f'<draw:ellipse draw:name="{n}" draw:style-name="{s}" {pos(x-r,y-r,2*r,2*r)}/>')
            elif k=='rect':
                lines.append(f'<draw:rect draw:name="{n}" draw:style-name="{s}" {pos(x,y,d["w"],d["h"])}/>')
            else:raise KeyError(k)
        styles.append(f'<style:style style:name="{s}" style:family="graphic"><style:graphic-properties {props}/></style:style>')
    header=f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.graphics">
<office:styles/>
<office:automatic-styles>
<style:page-layout style:name="pm1"><style:page-layout-properties fo:page-width="{mm(width)}" fo:page-height="{mm(height)}" style:print-orientation="landscape" fo:margin="0mm"/></style:page-layout>
<style:style style:name="dp" style:family="drawing-page"><style:drawing-page-properties draw:background-size="border" draw:fill="none"/></style:style>"""
    middle="""</office:automatic-styles><office:master-styles><style:master-page style:name="Master" style:page-layout-name="pm1" draw:style-name="dp"/></office:master-styles>
<office:body><office:drawing><draw:page draw:name="Alarm and swap" draw:style-name="dp" draw:master-page-name="Master">"""
    close='</draw:page></office:drawing></office:body></office:document>'
    target=dest/('Fig5a_zh.fodg' if zh else 'Fig5a.fodg')
    target.write_text('\n'.join([header,*styles,middle,*lines,close])+'\n','utf-8',newline='\n')
    print(target.name,len(lines),'editable elements')
if __name__=='__main__':
    import argparse
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--export',type=Path,default=Path('protocol_draw'))
    pa.add_argument('--zh',action='store_true')
    args=pa.parse_args()
    write_drawing(args.export)
    if args.zh:write_drawing(args.export,True)

"""Generate the two-panel SVG from scores.csv with the Python standard library."""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT/'results'/'scores.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 120
colors = {'alibi': '#007663', 'rope': '#bf4c19', 'nope': '#4650bc'}
labels = {'alibi': 'ALiBi', 'rope': 'RoPE', 'nope': 'NoPE'}
dark = '#11263a'
gray = '#465d70'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="714" viewBox="0 0 1160 714" role="img">',
       '<title>Depth 10 accuracy for three encodings and two training protocols</title>',
       '<desc>Each dot in the top panels is one seed. Lines below show mean teacher-forced accuracy by closing rank.</desc>',
       '<rect width="1160" height="714" fill="white"/>',
       '<g font-family="DejaVu Sans, Arial, sans-serif">']
def label(x,y,s,size=15,col=dark,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
def line(x,y,x2,y2,col='#dce5eb',w=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{col}" stroke-width="{w}"/>')
def dot(x,y,c,r=4,alpha=1):
    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" fill-opacity="{alpha}"/>')
label(38,44,'Predicting closing brackets at depth 10',29,dark,700)
label(38,74,'Each dot shows one seed. Values at right are means across the same 20 seeds.',17,gray)
line(38,94,1122,94)
line(580,114,580,647)
for offset,proto,title,sub in [(0,'compact','Compact sequences','Opening-to-query distance increases from 4 to 9.'),
                               (569,'matched','Matched distance','Opening-to-query distance stays at 9.')]:
    x0=offset+40
    label(x0,135,title,21,dark,700)
    label(x0,162,sub,15,gray)
    x=x0+78
    w=344
    for pct in [0,25,50,75,100]:
        a=x+w*pct/100
        line(a,182,a,328)
        label(a,350,f'{pct}%',13,gray,400,'middle')
    for j,arm in enumerate(colors):
        block=sorted((r for r in rows if r['protocol']==proto and r['arm']==arm),key=lambda r:int(r['seed']))
        assert len(block)==20
        yy=206+48*j
        label(x0,yy+6,labels[arm],16,colors[arm],700)
        scores=[float(r['d10']) for r in block]
        for k,v in enumerate(scores):
            dot(x+w*v,yy+(k-9.5)*1.65,colors[arm],3.4,0.57)
        m=st.mean(scores)
        line(x+w*m,yy-17,x+w*m,yy+17,dark,2.7)
        label(x0+504,yy+6,f'{m:.2%}',16,dark,700,'end')
    label(x0,398,'Accuracy by closing rank',18,dark,700)
    left=x0+54
    bottom=600
    for pct in [0,25,50,75,100]:
        b=bottom-1.8*pct
        line(left,b,left+438,b)
        label(left-10,b+5,f'{pct}%',13,gray,400,'end')
    for k in range(10):
        label(left+438*k/9,bottom+25,k+1,14,gray,400,'middle')
    for a,c in colors.items():
        block=[r for r in rows if r['protocol']==proto and r['arm']==a]
        vals=[st.mean(float(r[f'close{k+1}']) for r in block) for k in range(10)]
        pts=[(left+438*k/9,bottom-180*v) for k,v in enumerate(vals)]
        for (xx,yy),(u,v) in zip(pts,pts[1:]): line(xx,yy,u,v,c,2.7)
        for xx,yy in pts: dot(xx,yy,c,3.7)
line(38,656,1122,656)
label(38,687,'Each model sees 2,000 test sequences with ten active pairs. Both training protocols use five active pairs.',15,gray)
svg.append('</g></svg>')
(ROOT/'depth10.svg').write_text('\n'.join(svg)+'\n')

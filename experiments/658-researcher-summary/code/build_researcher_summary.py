import markdown, base64, re, sys
import pathlib
wt=str(pathlib.Path(__file__).resolve().parents[3])
out=sys.argv[1] if len(sys.argv)>1 else '/home/txoof/temp.nobackup/scratch/658-analysis-followups/researcher-summary.html'
md=open(wt+'/experiments/658-researcher-summary/summary.md').read()
img=base64.b64encode(open(wt+'/docs/figures/61/bias_by_group_60.png','rb').read()).decode()
md=md.replace('../../docs/figures/61/bias_by_group_60.png','data:image/png;base64,'+img)
body=markdown.markdown(md, extensions=['tables'])
body,n=re.subn(r'<p>(<img [^>]*/>)</p>\s*<p><em>(.*?)</em></p>', r'<figure>\1<figcaption>\2</figcaption></figure>', body, flags=re.S)
assert n==1
a='<h2>Rig and Helios by group (pending)</h2>\n<p>'
body=body.replace(a,'<h2>Rig and Helios by group (pending)</h2>\n<p class="pending">')
css="""
@page { size: A4; margin: 12mm 14mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.2pt; line-height: 1.3; color: #111; max-width: 182mm; margin: 0 auto; }
h1 { font-size: 13.5pt; margin: 0 0 3pt; }
h2 { font-size: 10.5pt; margin: 6pt 0 2pt; border-bottom: 1px solid #999; }
p, ul { margin: 2pt 0 3pt; }
ul { padding-left: 14pt; }
li { margin-bottom: 1pt; }
table { border-collapse: collapse; margin: 3pt 0; font-size: 8.8pt; }
th, td { border: 1px solid #888; padding: 1pt 5pt; text-align: left; }
th { background: #eee; }
figure { float: right; width: 47%; margin: 2pt 0 4pt 10pt; }
figure img { width: 100%; }
figcaption { font-size: 7.8pt; color: #333; }
h2 { clear: none; }
p.pending { clear: both; border: 1.5px dashed #b00; padding: 3pt 5pt; background: #fff5f5; }
"""
html=f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Experiment 18: rig area by soil group, summary for the researcher</title>
<style>{css}</style></head><body>
{body}
</body></html>"""
open(out,'w').write(html)

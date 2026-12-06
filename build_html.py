"""Render the report, embedding every figure so the downloaded HTML works offline."""
from pathlib import Path
from html import escape,unescape
import re,base64,mistune
root='https://github.com/adamsir32/llm-inference-stall-characterization/'
md=Path('REPORT.md').read_text(encoding='utf-8')
body=mistune.create_markdown(plugins=['table'],escape=False)(md)
def embed(m):
    path=Path(unescape(m[1]))
    return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
body=re.sub(r'src="(figures/[^"]+\.png)"',embed,body)
def links(m):
    url=unescape(m[1])
    if url.startswith(('https://','#')):return m[0]
    return 'href="'+root+('tree' if Path(url).is_dir() else 'blob')+'/main/'+escape(url)+'"'
body=re.sub(r'href="([^"]+)"',links,body)
toc=[]
def anchor(m):
    ident='sec-'+str(len(toc)+1)
    toc.append('<a href="#'+ident+'">'+m[1]+'</a>')
    return '<h2 id="'+ident+'">'+m[1]+'</h2>'
body=re.sub(r'<h2>(.*?)</h2>',anchor,body)
css='''*{box-sizing:border-box}body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;margin:0;color:#17263a;background:#fbfcfd}main{max-width:1080px;padding:2rem min(5vw,56px) 5rem;margin:auto;background:white}h1,h2,h3{line-height:1.28;color:#12243e}h2{border-bottom:1px solid #dae1e9;padding-bottom:.4em;margin-top:2em}p,li{max-width:96ch}a{color:#07568b;text-underline-offset:3px}nav{max-width:1080px;margin:auto;padding:1em 4%;display:flex;gap:.55em 1.4em;flex-wrap:wrap;background:#eaf1f5;font-size:.86em}.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9em}td,th{padding:.4em .65em;text-align:left;border-bottom:1px solid #dbe1e5;vertical-align:top}thead{background:#edf3f7}img{display:block;max-width:100%;height:auto;margin:1em auto}code{overflow-wrap:anywhere;color:#344d62}pre{overflow-x:auto} @media print{body,main{background:white}nav{display:none}h2,h3{break-after:avoid}tr,img{break-inside:avoid}}'''
body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H100 推理停顿实测</title><style>'+css+'</style></head><body><nav aria-label="目录">'+''.join(toc)+'</nav><main>'+body+'</main></body></html>'
Path('index.html').write_text(page,encoding='utf-8')

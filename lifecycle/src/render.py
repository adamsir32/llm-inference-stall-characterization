"""Build one offline HTML report, embedding every figure and styling the measured tables."""
import base64
import mimetypes
import re
from pathlib import Path
import mistune

root=Path(__file__).resolve().parents[1]
markdown=mistune.create_markdown(plugins=["table"])
body=markdown((root/"REPORT.md").read_text(encoding="utf8"))
headings=[]
def heading(match):
    title=match.group(1)
    anchor="section-"+str(len(headings)+1)
    headings.append((anchor,title))
    return '<h2 id="'+anchor+'">'+title+'</h2>'
body=re.sub(r"<h2>(.*?)</h2>",heading,body)
navigation="<details><summary>报告目录</summary><nav>"+"".join('<a href="#'+anchor+'">'+title+'</a>' for anchor,title in headings)+"</nav></details>"
body=body.replace("</h1>","</h1>"+navigation,1)
def inline(match):
    src=match.group(1)
    path=(root/src).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(src)
    media=mimetypes.guess_type(path.name)[0]
    return 'src="data:'+media+';base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
body=re.sub(r'src="([^"]+)"',inline,body)
style="""
:root{color-scheme:light}body{margin:0;background:#fbfaf7;color:#20262a;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{margin:0 auto;padding:3rem clamp(1rem,5vw,4rem);max-width:1060px}h1{font-size:clamp(1.8rem,4vw,2.8rem);line-height:1.24}
h2{font-size:1.45rem;margin-top:2.3em;color:#173c44}a{color:#075e71;text-underline-offset:3px}table{display:block;overflow-x:auto;border-collapse:collapse;margin:1.2em 0}
td,th{padding:.48rem .8rem;border-bottom:1px solid #ced8d6;text-align:left;vertical-align:top}th{background:#e9eeec}
img{max-width:100%;height:auto}code{font-family:ui-monospace,monospace;font-size:.9em}p{max-width:95ch}
details{margin:1rem 0}summary{cursor:pointer;color:#174951}nav{display:grid;gap:.3rem;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));padding:.8rem 0}h2{scroll-margin-top:1rem}
@media print{body{background:white}main{padding:0}h2{break-after:avoid}table,img{break-inside:avoid}}
"""
(root/"index.html").write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单张 H100 上多 Agent 的 KV 生命周期与搬运干扰</title><style>'+style+'</style></head><body><main>'+body+'</main></body></html>',encoding="utf8")

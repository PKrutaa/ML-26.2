"""Exporta o notebook executado para uma apresentação HTML autônoma."""

import re
from html import escape
from pathlib import Path

import mistune
import nbformat

md = mistune.create_markdown(plugins=["table"])
doc = nbformat.read("notebooks/Dengue.ipynb", as_version=4)
paginas = []
for cel in doc.cells:
    if cel.cell_type == "markdown":
        if not cel.source.startswith(("### Como interpretar a curva", "### O efeito")):
            paginas.append([])
        paginas[-1].append(md(cel.source))
        continue
    assert cel.execution_count is not None
    paginas[-1].append(
        f"<details><summary>Ver código</summary><pre>{escape(cel.source)}</pre></details>"
    )
    for out in cel.outputs:
        assert out.output_type != "error"
        data = out.get("data", {})
        if "image/png" in data:
            paginas[-1].append(
                f'<img alt="Gráfico da análise" src="data:image/png;base64,{data["image/png"]}">'
            )
        elif "text/html" in data:
            tabela = re.sub(r"<style.*?</style>", "", data["text/html"], flags=re.S)
            paginas[-1].append(f'<div class="tabela">{tabela}</div>')
        else:
            paginas[-1].append(
                "<pre>" + escape(out.get("text", data.get("text/plain", ""))) + "</pre>"
            )

html = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dengue no Nordeste · UFPB</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f6;color:#143149;font:clamp(17px,1.42vw,24px)/1.43 system-ui}
header{background:#10334b;color:white;display:flex;align-items:center;justify-content:space-between;padding:0 5vw;height:60px;position:sticky;top:0;font-size:15px;letter-spacing:.05em}
button{font:inherit;font-size:20px;background:none;color:white;border:1px solid #8bb2bb;border-radius:8px;cursor:pointer;width:44px}
button:hover{background:#08786e}span{margin:0 15px;font-variant-numeric:tabular-nums}
section{width:min(90%,1120px);margin:0 auto;padding:3vh 0 6vh}
h1,h2,h3{line-height:1.13;letter-spacing:-.035em;margin:.45em 0}
h1{font-size:2.8em;color:#007366}h2{font-size:1.85em}h3{font-size:1.32em}
p{margin:.72em 0}strong,a{color:#006f63}blockquote{border-left:5px solid #eb9937;margin:1.6em 0;padding:.4em 1em;background:#fff}
.tabela,section{overflow-x:auto}table{border:0;border-collapse:collapse;background:white;width:100%;font-size:.91em;margin:.75em 0;font-variant-numeric:tabular-nums}
th,td{border:0;text-align:right;padding:.39em .65em}th:first-child,td:first-child{text-align:left}thead{background:#16465d;color:white}tbody tr:nth-child(even){background:#e1f0ec}
summary{cursor:pointer;color:#007366;font-size:.82em;font-weight:650}pre{background:white;overflow:auto;padding:12px;font-size:.83em}
img{display:block;max-height:53vh;max-width:100%;margin:1em auto}
@media(min-width:960px) and (max-height:850px){body{font-size:17px}section{padding:1.5vh 0 0}img{margin:.45em auto}p{margin:.48em 0}}
@media print{header,details{display:none}section[hidden],section{display:block;break-after:page;font-size:14px}}
</style>
<header><b>UFPB &nbsp; / &nbsp; SINAN</b><nav><button aria-label="Anterior" onclick="ir(-1)">←</button><span></span><button aria-label="Próxima" onclick="ir(1)">→</button></nav></header>
"""
for pagina in paginas:
    html += "<section hidden>" + "".join(pagina) + "</section>"
html += """<script>
const pages=[...document.querySelectorAll('section')];
let i=0;
function ir(d){location.hash=Math.min(pages.length,Math.max(1,i+d+1))}
function mostrar(){
 i=Math.min(pages.length,Math.max(1,parseInt(location.hash.slice(1))||1))-1;
 pages.forEach((p,j)=>p.hidden=i!==j);
 document.querySelector('span').textContent=(i+1)+' / '+pages.length;
 window.scrollTo(0,0)
}
onhashchange=mostrar;
onkeydown=e=>{if(e.key==='ArrowRight')ir(1);if(e.key==='ArrowLeft')ir(-1)};
mostrar()
</script></html>"""
Path("relatorio/apresentacao.html").write_text(html, encoding="utf-8")

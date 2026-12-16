"""CART e visualização navegável de todas as divisões."""

import json

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


def cart(alpha=0.0):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(random_state=42, ccp_alpha=alpha),
    )


def explorar(modelo, colunas, arquivo):
    # Geramos uma página estática com contagens agregadas e sem registros individuais.
    t = modelo[-1].tree_
    nos = []
    for i in range(t.node_count):
        pergunta = (
            f"{colunas[t.feature[i]]} ≤ {t.threshold[i]:.2f}"
            if t.feature[i] >= 0
            else "Folha"
        )
        nos.append(
            [
                pergunta,
                int(t.children_left[i]),
                int(t.children_right[i]),
                int(t.n_node_samples[i]),
                round(float(t.value[i, 0, 1] / t.value[i, 0].sum()) * 100, 2),
            ]
        )
    pagina = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<title>CART | Dengue</title><style>body{font:18px system-ui;background:#f2f6f7;color:#103440;max-width:880px;margin:5vh auto;padding:20px}
article{padding:20px;background:white;border-left:5px solid #186783;margin-bottom:12px}
button{background:#186783;color:white;border:none;padding:12px;margin:5px;cursor:pointer;border-radius:6px}</style>
<h1>CART · Dengue no Nordeste</h1><p>Percorra os nós da raiz até uma folha. Os percentuais mostram a frequência de alarme ou gravidade no ajuste. Nos indicadores, 0 significa ausência e 1 presença.</p>
<button onclick="exibir([0])">Reiniciar</button><main></main><script>
const nos=DADOS;
function exibir(caminho){
 const main=document.querySelector('main'); main.replaceChildren();
 caminho.forEach((id,j)=>{
 const [q,e,d,n,p]=nos[id], a=document.createElement('article');
 a.innerHTML='<strong>Nó '+id+' · '+q+'</strong><p>'+n+' fichas · '+p+'% positivas</p>';
 if(e>=0) for(const [s,filho] of [['Sim',e],['Não',d]]){
 const b=document.createElement('button'); b.textContent=s+' → '+filho;
 b.onclick=()=>exibir([...caminho.slice(0,j+1),filho]);a.append(b)}
 main.append(a)});window.scrollTo(0,document.body.scrollHeight)}
exibir([0]);</script></html>"""
    arquivo.write_text(pagina.replace("DADOS", json.dumps(nos)), encoding="utf-8")

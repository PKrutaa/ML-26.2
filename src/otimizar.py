"""MLP com uma camada ReLU, Adam e focal loss binária com gradiente explícito."""

from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTENC
from scipy.special import expit
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.avaliacao import escala, limiar, metricas
from src.dados import BINARIOS
from src.lotes import lotes
from src.painel import ler, matriz

R = Path("resultados")


def gradiente(logit, y, gamma):
    # pt = probabilidade atribuída à classe verdadeira.
    sinal = 2.0 * y - 1
    margem = sinal * logit
    pt = expit(margem)
    erro = expit(-margem)
    return -sinal * erro**gamma * (erro + gamma * pt * np.logaddexp(0, -margem))


def inferir(x, param):
    w, b, u, c = param
    return expit(np.maximum(x @ w + b, 0) @ u + c)


def sintetizar(A, y, pre, nomes, seed, razao):
    # Retira faixas derivadas antes de interpolar para evitar contradições.
    orig = [i for i, k in enumerate(nomes) if not k.startswith(("idade_", "dia_"))]
    cat = [
        j
        for j, i in enumerate(orig)
        if nomes[i] in ["sexo", *BINARIOS, "LACO", "LEUCOPENIA"]
    ]
    sampler = SMOTENC(
        categorical_features=cat,
        sampling_strategy=razao,
        k_neighbors=5,
        random_state=seed,
    )
    Z, Y = sampler.fit_resample(A[:, orig], y)
    nova = np.zeros((len(Z), A.shape[1]), dtype=A.dtype)
    nova[:, orig] = Z
    normal = pre[-1]
    for chave, prefixo, limites in [
        ("idade", "idade_", [5, 12, 18, 60]),
        ("log_dias", "dia_", [2, 4, 7]),
    ]:
        j = nomes.index(chave)
        v = nova[:, j] * normal.scale_[j] + normal.mean_[j]
        for t in limites:
            i = nomes.index(prefixo + str(t))
            indicador = (v < t) if chave == "idade" else (v >= np.log1p(t))
            nova[:, i] = (indicador - normal.mean_[i]) / normal.scale_[i]
    nova[: len(A)] = A
    return nova, Y.astype(int)


def penalizar(grads, param, l1, l2):
    """Gradiente de l1*sum(abs(w)) + l2*sum(w²), sem penalizar vieses."""
    for j in (0, 2):
        if l1:
            grads[j] += l1 * np.sign(param[j])
        if l2:
            grads[j] += 2 * l2 * param[j]


def aprender(
    A,
    y,
    B,
    z,
    seed,
    gamma,
    modo,
    passos,
    registro=None,
    *,
    l1=0.0,
    l2=0.0,
    largura=16,
    epocas=30,
    paciencia=5,
    checkpoints=None,
):
    rng = np.random.default_rng(seed)
    p = A.shape[1]
    param = [
        rng.normal(size=(p, largura)) * np.sqrt(2 / p),
        np.zeros(largura),
        rng.normal(size=largura) / np.sqrt(largura),
        np.zeros(1),
    ]
    m = [np.zeros_like(q) for q in param]
    v = [np.zeros_like(q) for q in param]
    step = 0
    melhor = -1
    curva = []
    for ep in range(1, epocas + 1):
        idx = lotes(y, modo, rng)
        for i in idx.reshape(-1, 512)[:passos]:
            w, b, u, c = param
            x = A[i]
            H = np.maximum(x @ w + b, 0)
            g = gradiente(H @ u + c, y[i], gamma) / len(i)
            dh = g[:, None] * u * (H > 0)
            grads = [x.T @ dh, dh.sum(axis=0), H.T @ g, g.sum(keepdims=True)]
            if l1 or l2:
                penalizar(grads, param, l1, l2)
            step += 1
            for j, delta in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * delta
                v[j] = 0.999 * v[j] + 0.001 * delta**2
                param[j] -= (
                    0.003
                    * (m[j] / (1 - 0.9**step))
                    / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
        ap = average_precision_score(z, inferir(B, param))
        curva.append(ap)
        if registro is not None:
            registro.append(
                {
                    "epoca": ep,
                    "ajuste": average_precision_score(y, inferir(A, param)),
                    "parada": ap,
                }
            )
        # Só registra os pesos das épocas solicitadas pelo experimento.
        if checkpoints is not None and ep in checkpoints:
            checkpoints[ep] = [q.copy() for q in param]
        if ap > melhor:
            epoca, melhor, modelo = ep, ap, [a.copy() for a in param]
        elif paciencia is not None and ep - epoca >= paciencia:
            break
    return modelo, curva, epoca


def separar(d):
    # O ano inicial alimenta o histórico de 2023. Não usamos fichas dele
    # como validação interna para que seus desfechos não retornem por essa via.
    ultimo = d[d.ano == 2023]
    a, b = train_test_split(
        ultimo.index, test_size=0.2, stratify=ultimo.classe, random_state=42
    )
    return np.r_[d.index[d.ano < 2023], a], b


def executar(cfg, seed, fold=None):
    anos, bloco, modo, gamma, smote = cfg
    d = ler(*anos)
    v = ler(2024)
    if fold is not None:
        # Remoção dos serviços avaliados em 2024 de todos os anos de ajuste.
        unidades = np.array_split(
            np.random.default_rng(42).permutation(sorted(v.grupo.unique())), 5
        )[fold]
        d = d[~d.grupo.isin(unidades)].reset_index(drop=True)
        v = v[v.grupo.isin(unidades)].reset_index(drop=True)
        assert not set(d.grupo) & set(v.grupo)
    a, b = separar(d)
    X = matriz(d, bloco)
    y = d.classe.gt(10).to_numpy().astype(int)
    z = v.classe.gt(10).to_numpy().astype(int)
    pre = escala().fit(X.loc[a])
    A, B = pre.transform(X.loc[a]), pre.transform(X.loc[b])
    assert len(a) >= 10 * ((A.shape[1] + 2) * 16 + 1)
    with threadpool_limits(limits=1):
        Y = y[a]
        if smote:
            A, Y = sintetizar(A, Y, pre, list(X.columns), seed, smote)
        param, hist, epoca = aprender(A, Y, B, y[b], seed, gamma, modo, len(a) // 512)
        pred = inferir(pre.transform(matriz(v, bloco)), param)
        interno = inferir(B, param)
    t = limiar(y[b], interno) if fold is not None else limiar(z, pred)
    nome = f"{len(anos)}_{bloco}_{modo}_{gamma}_{smote}"
    if seed == 42 and fold is None:
        joblib.dump((pre, param, bloco, hist), R / f"final_{nome}.joblib")
    return {
        "nome": nome,
        "seed": seed,
        "fold": fold,
        "n_ajuste": len(a),
        "sinteticos": len(Y) - len(a),
        "p": X.shape[1],
        "epoca": epoca,
        "n_val": len(z),
        **metricas(z, pred, t),
    }


def plano():
    anos = (2022, 2023)
    return [
        ((2023,), "anual", "32", 0, 0),
        *[(anos, b, "32", 0, 0) for b in ["anual", "mes", "soro", "ambos"]],
        *[
            (anos, "mes", m, g, 0)
            for m in ["32", "natural"]
            for g in [0, 1, 2]
            if m != "32" or g
        ],
        *[(anos, "mes", "natural", 0, r) for r in [1 / 15, 1 / 3]],
    ]

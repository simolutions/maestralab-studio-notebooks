# %% [markdown]
# # 10 · Normalizzazione
#
# Notebook del modulo 10 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/normalizzazione).
#
# La domanda è: **come si tengono sotto controllo le scale dei numeri, fuori e dentro la rete?**
# Usi i noleggi all'ora di *Borgofranco in bici*: prima standardizzi gli ingressi con le statistiche del training,
# poi scrivi in NumPy la batch normalization (in avanti, all'indietro, con le medie mobili) e la layer normalization,
# e infine addestri la rete 4-32-16-1 con e senza normalizzazione, e provi che cosa succede se in valutazione si usano le statistiche sbagliate.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("dati/noleggi_ora.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/reti-neurali/dati/noleggi_ora.csv"
dati = pd.read_csv(LOCALE if LOCALE.exists() else URL)

_esiti = {}


def controlla(nome, prova, suggerimento):
    """Scrive ✓ o ✗ con un suggerimento. Non si ferma mai con un errore."""
    try:
        giusto = bool(prova())
    except Exception:
        giusto = False
    _esiti[nome] = giusto
    print(f"✓ {nome}" if giusto else f"✗ {nome}: {suggerimento}")


def r2(vero, previsto):
    """R² di una previsione: 1 è perfetta, 0 vale quanto prevedere sempre la media."""
    return 1 - np.sum((vero - previsto) ** 2) / np.sum((vero - vero.mean()) ** 2)


print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati, con le scale come sono
#
# Le ore si dividono **per giorno**, così le 24 ore di un giorno stanno dalla stessa parte: i giorni con resto 0, 1, 2 (dopo la
# divisione per 5) sono il training, quelli con resto 3 la validazione. I quattro ingressi sono ora, feriale, temperatura e pioggia;
# i noleggi si dividono per 100. Per ora gli ingressi sono **grezzi**.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione = posto <= 2, posto == 3

X = dati[["ora", "feriale", "temperatura", "pioggia"]].to_numpy(float)
y = dati["noleggi"].to_numpy(float) / 100
X_tr, y_tr, X_va, y_va = X[training], y[training], X[validazione], y[validazione]
print(f"training: {len(y_tr)} ore, validazione: {len(y_va)} ore\n")
print("colonna        minimo   massimo   deviazione")
for k, nome in enumerate(["ora", "feriale", "temperatura", "pioggia"]):
    print(f"{nome:12s} {X_tr[:, k].min():8.1f} {X_tr[:, k].max():9.1f} {X_tr[:, k].std():12.2f}")

# %% [markdown]
# ## Tocca a te 1: standardizzare con il training
#
# Le quattro colonne vivono su scale diversissime: l'ora arriva a 23, la pioggia quasi sempre vale zero. Standardizzare vuol dire
# sottrarre la media e dividere per la deviazione standard, colonna per colonna. Ma **quale** media? Quella del solo training:
# la validazione (e il test, e le ore di domani) si portano sulla scala del training, senza influire sui numeri.
#
# Scrivi `media_tr` e `dev_tr` (due vettori di 4 numeri, uno per colonna, calcolati su `X_tr`), poi `X_tr_s` e `X_va_s`: i due
# insiemi standardizzati **con quei numeri**.

# %% esercizio-1
# Tocca a te: quattro righe
media_tr = None
dev_tr = None
X_tr_s = None
X_va_s = None

# %%
controlla("media e deviazione del training",
          lambda: np.allclose(media_tr, X[training].mean(axis=0)) and np.allclose(dev_tr, X[training].std(axis=0)),
          "media_tr = X_tr.mean(axis=0); dev_tr = X_tr.std(axis=0): sulle sole ore di training, una per colonna")
controlla("ingressi standardizzati",
          lambda: np.allclose(X_tr_s, (X_tr - X_tr.mean(axis=0)) / X_tr.std(axis=0))
          and np.allclose(X_va_s, (X_va - X_tr.mean(axis=0)) / X_tr.std(axis=0)),
          "X_tr_s = (X_tr - media_tr) / dev_tr; X_va_s = (X_va - media_tr) / dev_tr: la validazione usa le statistiche del training")

# %%
if X_tr_s is not None and X_va_s is not None:
    print("training standardizzato: media", np.round(X_tr_s.mean(axis=0), 3), "deviazione", np.round(X_tr_s.std(axis=0), 3))
    print("validazione standardizzata: media", np.round(X_va_s.mean(axis=0), 3), "(non esattamente 0: ed è giusto così)")
    print(f"la pioggia massima, standardizzata, vale {X_tr_s[:, 3].max():.0f}: standardizzare non rende tutto tondo")

# %% [markdown]
# ## La batch normalization su quattro numeri
#
# Dentro la rete si fa la stessa cosa a ogni passo: per ogni neurone, i $z$ degli esempi del mini-batch si portano a media 0 e varianza 1,
# poi si scalano e si traslano con due parametri imparati, $\gamma$ e $\beta$:
#
# $$\hat{z} = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}}, \qquad y = \gamma\,\hat{z} + \beta$$
#
# Nel modulo è l'esempio a mano delle quattro ore. Eccolo in NumPy: la matrice `Z` ha una riga per ora e una colonna per neurone.

# %%
Z_esempio = np.array([[1.0], [3.0], [5.0], [11.0]])
media_e = Z_esempio.mean(axis=0)
var_e = Z_esempio.var(axis=0)                       # diviso per m, non per m - 1
z_norm_e = (Z_esempio - media_e) / np.sqrt(var_e + 1e-5)
print("media", media_e, "varianza", var_e)
print("z normalizzato", np.round(z_norm_e.ravel(), 3))
print("uscita con gamma = 2 e beta = 1:", np.round((2 * z_norm_e + 1).ravel(), 3))

# %% [markdown]
# ## Tocca a te 2: la batch normalization in avanti
#
# Scrivi la funzione `bn_avanti(Z, gamma, beta, eps=1e-5)`. `Z` ha forma (esempi, neuroni); `gamma` e `beta` sono vettori con un
# numero per neurone. Restituisce **quattro** cose, in quest'ordine: l'uscita `Y`, lo `z_norm` (i $\hat{z}$), la `media` e la
# `varianza` del lotto (due vettori, uno per neurone). La varianza si divide per $m$, il numero di esempi.

# %% esercizio-2
# Tocca a te: la funzione
bn_avanti = None

# %%
def _bn_riferimento(Z, gamma, beta, eps=1e-5):
    """La stessa batch normalization scritta con un ciclo sui neuroni: serve solo ai controlli."""
    m, d = Z.shape
    Y, zn = np.zeros((m, d)), np.zeros((m, d))
    media, var = np.zeros(d), np.zeros(d)
    for k in range(d):
        media[k] = sum(Z[i, k] for i in range(m)) / m
        var[k] = sum((Z[i, k] - media[k]) ** 2 for i in range(m)) / m
        for i in range(m):
            zn[i, k] = (Z[i, k] - media[k]) / np.sqrt(var[k] + eps)
            Y[i, k] = gamma[k] * zn[i, k] + beta[k]
    return Y, zn, media, var


def _prova_bn_avanti():
    rng = np.random.default_rng(1)
    for m, d in [(6, 3), (4, 1), (10, 5)]:
        Z_ = rng.normal(3, 2, size=(m, d))
        g_, b_ = rng.normal(1, 0.5, size=d), rng.normal(size=d)
        atteso = _bn_riferimento(Z_, g_, b_)
        ottenuto = bn_avanti(Z_, g_, b_)
        if len(ottenuto) != 4 or not all(np.allclose(a, b) for a, b in zip(ottenuto, atteso)):
            return False
    return True


controlla("batch normalization in avanti", _prova_bn_avanti,
          "media = Z.mean(axis=0); var = Z.var(axis=0); z_norm = (Z - media) / np.sqrt(var + eps); Y = gamma * z_norm + beta; return Y, z_norm, media, var")

# %% [markdown]
# ## Tocca a te 3: le medie mobili e la valutazione
#
# In previsione il lotto può avere un solo esempio, o essere quattro ore consecutive della sera: la previsione di un'ora non deve
# dipendere dalle altre. Durante l'addestramento si tiene allora una **media mobile** di media e varianza dei lotti:
#
# $$\bar{\mu} \leftarrow (1 - \rho)\,\bar{\mu} + \rho\,\mu_B, \qquad \bar{\sigma}^2 \leftarrow (1 - \rho)\,\bar{\sigma}^2 + \rho\,\frac{m}{m-1}\,\sigma_B^2$$
#
# con $\rho = 0{,}1$ e la varianza del lotto corretta con $m/(m-1)$, come in PyTorch. Scrivi due funzioni:
#
# - `aggiorna_mobili(media_mobile, var_mobile, media, varianza, m, rho=0.1)`: restituisce la nuova media mobile e la nuova varianza mobile;
# - `bn_valutazione(Z, gamma, beta, media_mobile, var_mobile, eps=1e-5)`: la batch normalization **senza lotto**, con le medie mobili al posto delle statistiche; restituisce `Y`.

# %% esercizio-3
# Tocca a te: due funzioni
aggiorna_mobili = None
bn_valutazione = None

# %%
def _prova_mobili():
    a = aggiorna_mobili(0.0, 1.0, 5.0, 14.0, 4)
    b = aggiorna_mobili(np.array([4.0, 0.0]), np.array([5.0, 1.0]), np.array([6.0, 2.0]), np.array([8.0, 3.0]), 4)
    c = aggiorna_mobili(1.0, 1.0, 3.0, 2.0, 2, rho=0.5)
    return (np.allclose(a, [0.5, 2.7666667]) and np.allclose(b[0], [4.2, 0.2]) and np.allclose(b[1], [5.5666667, 1.3])
            and np.allclose(c, [2.0, 2.5]))


def _prova_valutazione():
    gamma_, beta_ = np.array([2.0]), np.array([1.0])
    una = bn_valutazione(np.array([[11.0]]), gamma_, beta_, np.array([5.2]), np.array([15.0]))
    due = bn_valutazione(np.array([[1.0, 4.0], [3.0, 6.0]]), np.array([1.0, 2.0]), np.array([0.0, -1.0]), np.array([2.0, 5.0]), np.array([4.0, 1.0]))
    atteso = np.array([[(1 - 2) / np.sqrt(4 + 1e-5), 2 * (4 - 5) / np.sqrt(1 + 1e-5) - 1],
                       [(3 - 2) / np.sqrt(4 + 1e-5), 2 * (6 - 5) / np.sqrt(1 + 1e-5) - 1]])
    return np.allclose(una, [[3.9951]], atol=1e-3) and np.allclose(due, atteso)


controlla("medie mobili", _prova_mobili,
          "nuova_media = (1 - rho) * media_mobile + rho * media; nuova_var = (1 - rho) * var_mobile + rho * varianza * m / (m - 1); return nuova_media, nuova_var")
controlla("batch normalization in valutazione", _prova_valutazione,
          "come bn_avanti, ma senza calcolare media e varianza: gamma * (Z - media_mobile) / np.sqrt(var_mobile + eps) + beta")

# %% [markdown]
# ## Tocca a te 4: la batch normalization all'indietro
#
# Per addestrare la rete serve il gradiente attraverso la normalizzazione. Per ogni neurone, con $\frac{\partial L}{\partial y_i}$ il gradiente rispetto all'uscita:
#
# $$\frac{\partial L}{\partial \gamma} = \sum_i \frac{\partial L}{\partial y_i}\,\hat{z}_i, \qquad
# \frac{\partial L}{\partial \beta} = \sum_i \frac{\partial L}{\partial y_i}, \qquad
# \frac{\partial L}{\partial z_i} = \frac{\gamma}{\sqrt{\sigma_B^2 + \varepsilon}}\left(\frac{\partial L}{\partial y_i} - \frac{1}{m}\frac{\partial L}{\partial \beta} - \frac{\hat{z}_i}{m}\frac{\partial L}{\partial \gamma}\right)$$
#
# Scrivi `bn_indietro(dY, z_norm, varianza, gamma, eps=1e-5)`: `dY` e `z_norm` hanno forma (esempi, neuroni), `varianza` e `gamma`
# sono vettori. Restituisce `dZ`, `d_gamma` e `d_beta`, in quest'ordine. Il controllo lo confronta con il gradiente numerico.

# %% esercizio-4
# Tocca a te: la funzione
bn_indietro = None

# %%
def _numerico(f, valore, h=1e-6):
    """Derivate a differenze centrate di f rispetto a ogni elemento di valore (un array)."""
    valore = np.array(valore, dtype=float)
    g = np.zeros_like(valore)
    for i in np.ndindex(valore.shape):
        piu, meno = valore.copy(), valore.copy()
        piu[i] += h
        meno[i] -= h
        g[i] = (f(piu) - f(meno)) / (2 * h)
    return g


def _prova_bn_indietro():
    rng = np.random.default_rng(4)
    for m, d in [(8, 3), (5, 1)]:
        Z_ = rng.normal(1, 2, size=(m, d))
        g_, b_ = rng.normal(1, 0.5, size=d), rng.normal(size=d)
        peso = rng.normal(size=(m, d))
        costo = lambda Zt, gt, bt: float(np.sum(peso * _bn_riferimento(Zt, gt, bt)[0] ** 2))
        Y_, zn_, _, var_ = _bn_riferimento(Z_, g_, b_)
        dZ_, dg_, db_ = bn_indietro(2 * peso * Y_, zn_, var_, g_)
        if not (np.allclose(dZ_, _numerico(lambda t: costo(t, g_, b_), Z_), atol=1e-6)
                and np.allclose(dg_, _numerico(lambda t: costo(Z_, t, b_), g_), atol=1e-6)
                and np.allclose(db_, _numerico(lambda t: costo(Z_, g_, t), b_), atol=1e-6)):
            return False
    return True


controlla("batch normalization all'indietro", _prova_bn_indietro,
          "d_beta = dY.sum(axis=0); d_gamma = (dY * z_norm).sum(axis=0); dZ = gamma / np.sqrt(varianza + eps) * (dY - d_beta / m - z_norm * d_gamma / m), con m = len(dY)")

# %% [markdown]
# ## Tocca a te 5: la layer normalization
#
# La **layer normalization** normalizza i neuroni di **un** esempio, invece degli esempi di un neurone: la media e la varianza sono
# quelle di ogni **riga** di `Z`. Non c'è lotto, e quindi niente medie mobili: training e valutazione sono uguali.
# Scrivi `layer_norm(Z, gamma, beta, eps=1e-5)`: `Z` ha forma (esempi, neuroni) e `gamma`, `beta` sono vettori con un numero per neurone.
# Restituisce solo `Y`.

# %% esercizio-5
# Tocca a te: la funzione
layer_norm = None

# %%
def _prova_layer_norm():
    rng = np.random.default_rng(5)
    for m, d in [(5, 4), (1, 6), (3, 2)]:
        Z_ = rng.normal(2, 3, size=(m, d))
        g_, b_ = rng.normal(1, 0.5, size=d), rng.normal(size=d)
        atteso = np.zeros((m, d))
        for i in range(m):
            mu = sum(Z_[i, k] for k in range(d)) / d
            v = sum((Z_[i, k] - mu) ** 2 for k in range(d)) / d
            atteso[i] = g_ * (Z_[i] - mu) / np.sqrt(v + 1e-5) + b_
        if not np.allclose(layer_norm(Z_, g_, b_), atteso):
            return False
    # le stesse quattro cifre del modulo, lette per riga, danno le stesse z normalizzate della batch normalization
    una_riga = layer_norm(np.array([[1.0, 3.0, 5.0, 11.0]]), np.ones(4), np.zeros(4))
    return np.allclose(una_riga.ravel(), [-1.069, -0.535, 0.0, 1.604], atol=1e-3)


controlla("layer normalization", _prova_layer_norm,
          "media = Z.mean(axis=1, keepdims=True); var = Z.var(axis=1, keepdims=True); gamma * (Z - media) / np.sqrt(var + eps) + beta")

# %% [markdown]
# ## Tocca a te 6: un lotto da due ore
#
# Con un lotto di 2 esempi la batch normalization perde la scala di $z$. Prova: usa la tua `bn_avanti` (con `gamma` 1 e `beta` 0) sui
# due lotti `Z_due = [[3], [7]]` e `Z_due_grande = [[30], [34]]` e salva in `zn_due` e `zn_due_grande` i loro `z_norm`.
# Guarda poi i numeri: che cosa hanno in comune?

# %%
Z_due = np.array([[3.0], [7.0]])
Z_due_grande = np.array([[30.0], [34.0]])

# %% esercizio-6
# Tocca a te: due righe
zn_due = None
zn_due_grande = None

# %%
controlla("un lotto da due ore",
          lambda: np.allclose(np.abs(zn_due), 1, atol=1e-3) and np.allclose(zn_due, zn_due_grande, atol=1e-3)
          and zn_due[0, 0] < 0 < zn_due[1, 0],
          "zn_due = bn_avanti(Z_due, np.ones(1), np.zeros(1))[1] e lo stesso con Z_due_grande: escono (-1; 1) in tutti e due i casi")

# %%
if zn_due is not None and zn_due_grande is not None:
    print("lotto (3; 7):   z normalizzato", zn_due.ravel().round(3))
    print("lotto (30; 34): z normalizzato", zn_due_grande.ravel().round(3))
    print("con 2 esempi la batch normalization toglie la scala: restano solo -1 e +1")

# %% [markdown]
# ## La rete dei noleggi, con e senza normalizzazione
#
# Ora usi le tue funzioni. La rete è la 4-32-16-1 con la ReLU di sempre (705 parametri), con i pesi di He, addestrata con la discesa
# semplice su **mini-batch da 64 ore**, 300 epoche, sempre con lo stesso seme. Con `bn=True` c'è una batch normalization dopo ognuno dei
# due strati nascosti (le tue funzioni, aggiornate con $\gamma$ e $\beta$ a ogni passo). La funzione è già scritta: leggila, poi esegui.

# %%
def addestra(X, y, bn, eta, epoche=300, lotto=64, seed=0):
    """Rete 4-32-16-1, discesa su mini-batch. Restituisce i pesi, i parametri di normalizzazione e il costo medio di ogni epoca."""
    rng = np.random.default_rng(seed)
    dim = [4, 32, 16, 1]
    pesi = [[rng.normal(0, np.sqrt(2 / i), size=(o, i)), np.zeros(o)] for i, o in zip(dim[:-1], dim[1:])]
    norm = [dict(gamma=np.ones(n), beta=np.zeros(n), mm=np.zeros(n), vm=np.ones(n)) for n in dim[1:-1]]
    costi = []
    with np.errstate(all="ignore"):
        for _ in range(epoche):
            ordine = rng.permutation(len(y))
            costo_epoca = []
            for inizio in range(0, len(y) - lotto + 1, lotto):
                idx = ordine[inizio:inizio + lotto]
                A, cache = [X[idx]], []
                for l, (W, b) in enumerate(pesi):                      # in avanti
                    Z = A[-1] @ W.T + b
                    if l < 2 and bn:
                        n = norm[l]
                        Z, zn, media, var = bn_avanti(Z, n["gamma"], n["beta"])
                        n["mm"], n["vm"] = aggiorna_mobili(n["mm"], n["vm"], media, var, lotto)
                        cache.append((zn, var))
                    A.append(np.maximum(0, Z) if l < 2 else Z)
                errore = A[-1][:, 0] - y[idx]
                costo_epoca.append(np.mean(errore ** 2))
                dZ = (2 * errore / lotto)[:, None]
                grad = [None] * 3
                for l in (2, 1, 0):                                    # all'indietro
                    grad[l] = (dZ.T @ A[l], dZ.sum(axis=0))
                    if l > 0:
                        dZ = (dZ @ pesi[l][0]) * (A[l] > 0)
                        if bn:
                            zn, var = cache[l - 1]
                            n = norm[l - 1]
                            dZ, d_gamma, d_beta = bn_indietro(dZ, zn, var, n["gamma"])
                            n["gamma"] = n["gamma"] - eta * d_gamma
                            n["beta"] = n["beta"] - eta * d_beta
                for l in range(3):
                    pesi[l][0] -= eta * grad[l][0]
                    pesi[l][1] -= eta * grad[l][1]
            costi.append(np.mean(costo_epoca))
    return pesi, norm, costi


def prevedi(pesi, norm, X, bn, lotto=None):
    """Le uscite della rete. Con lotto=None la batch normalization usa le medie mobili (giusto).
    Con lotto=k le ore si passano a gruppi di k consecutive e si normalizza con le statistiche del gruppo (sbagliato)."""
    pezzi = [X] if lotto is None else [X[i:i + lotto] for i in range(0, len(X), lotto)]
    uscite = []
    for pezzo in pezzi:
        A = pezzo
        for l, (W, b) in enumerate(pesi):
            Z = A @ W.T + b
            if l < 2 and bn:
                n = norm[l]
                if lotto is None:
                    Z = bn_valutazione(Z, n["gamma"], n["beta"], n["mm"], n["vm"])
                else:
                    Z = bn_avanti(Z, n["gamma"], n["beta"])[0]
            A = np.maximum(0, Z) if l < 2 else Z
        uscite.append(A[:, 0])
    return np.concatenate(uscite)


_pronte = all(f is not None for f in [bn_avanti, bn_indietro, aggiorna_mobili, bn_valutazione, X_tr_s, X_va_s])
print("funzioni pronte" if _pronte else "completa i Tocca a te 1-4 per eseguire gli addestramenti")

# %%
if _pronte:
    prove = [
        ("grezzi, senza batch norm", X_tr, X_va, False, 0.1),
        ("grezzi, senza batch norm", X_tr, X_va, False, 0.003),
        ("standardizzati, senza batch norm", X_tr_s, X_va_s, False, 0.1),
        ("standardizzati, con batch norm", X_tr_s, X_va_s, True, 0.1),
        ("grezzi, con batch norm", X_tr, X_va, True, 0.1),
    ]
    modelli = {}
    plt.figure(figsize=(6.5, 3.4))
    print(f"{'ingressi e rete':36s} {'lr':>6s} {'costo finale':>13s} {'R² validazione':>15s}")
    for nome, Xt, Xv, bn, eta in prove:
        pesi, norm, costi = addestra(Xt, y_tr, bn, eta)
        modelli[(nome, eta)] = (pesi, norm, Xv, bn)
        R2 = r2(y_va, prevedi(pesi, norm, Xv, bn))
        diverge = not np.isfinite(costi[-1]) or costi[-1] > 10
        print(f"{nome:36s} {eta:6.3f} {costi[-1]:13.4f} {'diverge' if diverge else f'{R2:.2f}':>15s}")
        plt.plot(np.clip(costi, 1e-3, 10), label=f"{nome}, lr {eta}")
    plt.yscale("log")
    plt.xlabel("epoca")
    plt.ylabel("costo di training (scala logaritmica)")
    plt.legend(fontsize=6)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# Leggi la tabella con calma. Con gli ingressi **grezzi** e lo stesso learning rate degli altri il costo esplode: servono un passo minuscolo e
# una pazienza infinita, e anche così la rete resta lontana. **Standardizzare** gli ingressi cambia tutto. La batch normalization rimedia in parte
# agli ingressi grezzi (normalizza dentro quello che non è stato normalizzato fuori), ma su una rete piccola e con ingressi già a posto
# non è il rimedio giusto: qui è la standardizzazione a fare il lavoro.
#
# ## Valutazione: medie mobili o statistiche del lotto?
#
# La rete con la batch normalization è addestrata. Per prevedere la validazione ci sono due modi: le **medie mobili** (giusto)
# oppure le statistiche di piccoli gruppi di **ore consecutive**, come se il lotto della previsione fosse una sera (sbagliato:
# la previsione di un'ora dipende dalle altre).

# %%
if _pronte:
    pesi_bn, norm_bn, Xv_bn, _ = modelli[("standardizzati, con batch norm", 0.1)]
    print("R² sulla validazione della rete con batch normalization")
    print(f"  medie mobili (modalità valutazione):         {r2(y_va, prevedi(pesi_bn, norm_bn, Xv_bn, True)):6.2f}")
    for k in [4, 24, 64]:
        print(f"  statistiche di lotti da {k:2d} ore consecutive:   {r2(y_va, prevedi(pesi_bn, norm_bn, Xv_bn, True, lotto=k)):6.2f}")

# %% [markdown]
# Gli stessi pesi, la stessa validazione, e il risultato passa da buono a pessimo solo cambiando le statistiche usate: è l'errore più
# comune con la batch normalization (in PyTorch lo decide `model.eval()`, modulo 13). Più il gruppo è piccolo e fatto di ore simili, peggio va.
#
# ## Il codice del modulo
#
# Esegui questa cella: se i controlli sono tutti giusti, ti dà il codice da scrivere nel modulo, sotto il notebook.

# %%
def codice_completamento(percorso):
    h = 0x811C9DC5
    for b in ("maestralab-studio:" + percorso).encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    alfabeto = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    c = ""
    for _ in range(6):
        c += alfabeto[h % 32]
        h //= 32
    return c[:3] + "-" + c[3:]


ATTESI = 8
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/10-normalizzazione.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Standardizza gli ingressi con media e deviazione di **tutte** le 8760 ore invece che del solo training. Di quanto cambia l'R² in validazione? E perché, anche se cambia poco, non va fatto?
# - Addestra la rete con la batch normalization e un learning rate più grande (0,5): ritorna a battere la rete senza?
# - Il modulo 11 mette insieme tutto: come si capisce, dalle curve di costo, quale di questi guai ha una rete che non impara?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# media_tr = X_tr.mean(axis=0)
# dev_tr = X_tr.std(axis=0)
# X_tr_s = (X_tr - media_tr) / dev_tr
# X_va_s = (X_va - media_tr) / dev_tr
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def bn_avanti(Z, gamma, beta, eps=1e-5):
#     media = Z.mean(axis=0)
#     varianza = Z.var(axis=0)
#     z_norm = (Z - media) / np.sqrt(varianza + eps)
#     Y = gamma * z_norm + beta
#     return Y, z_norm, media, varianza
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def aggiorna_mobili(media_mobile, var_mobile, media, varianza, m, rho=0.1):
#     nuova_media = (1 - rho) * media_mobile + rho * media
#     nuova_var = (1 - rho) * var_mobile + rho * varianza * m / (m - 1)
#     return nuova_media, nuova_var
#
#
# def bn_valutazione(Z, gamma, beta, media_mobile, var_mobile, eps=1e-5):
#     return gamma * (Z - media_mobile) / np.sqrt(var_mobile + eps) + beta
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def bn_indietro(dY, z_norm, varianza, gamma, eps=1e-5):
#     m = len(dY)
#     d_beta = dY.sum(axis=0)
#     d_gamma = (dY * z_norm).sum(axis=0)
#     dZ = gamma / np.sqrt(varianza + eps) * (dY - d_beta / m - z_norm * d_gamma / m)
#     return dZ, d_gamma, d_beta
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def layer_norm(Z, gamma, beta, eps=1e-5):
#     media = Z.mean(axis=1, keepdims=True)
#     var = Z.var(axis=1, keepdims=True)
#     return gamma * (Z - media) / np.sqrt(var + eps) + beta
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# zn_due = bn_avanti(Z_due, np.ones(1), np.zeros(1))[1]
# zn_due_grande = bn_avanti(Z_due_grande, np.ones(1), np.zeros(1))[1]
# ```

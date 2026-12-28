# %% [markdown]
# # 8 · Inizializzazione e gradienti che svaniscono
#
# Notebook del modulo 8 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/inizializzazione).
#
# La domanda è: **da quali numeri deve partire una rete, e che cosa succede se li scegli male?**
# Usi i noleggi all'ora di *Borgofranco in bici*, per una rete 4-32-16-1 in NumPy, e una rete profonda di 8 strati su ingressi
# a caso, dove si vede strato per strato che cosa succede alle attivazioni e ai gradienti.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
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


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati e una rete in NumPy
#
# Le ore si dividono **per giorno**, così le 24 ore di un giorno stanno dalla stessa parte: i giorni con resto 0, 1, 2 (dopo la
# divisione per 5) sono il training, quelli con resto 3 la validazione. I quattro ingressi (ora, feriale, temperatura, pioggia) sono
# standardizzati con la media e la deviazione **del training**; i noleggi sono divisi per 100.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione = posto <= 2, posto == 3

X = dati[["ora", "feriale", "temperatura", "pioggia"]].to_numpy(float)
X = (X - X[training].mean(axis=0)) / X[training].std(axis=0)
y = dati["noleggi"].to_numpy(float) / 100
X_tr, y_tr, X_va, y_va = X[training], y[training], X[validazione], y[validazione]
print(f"training: {len(y_tr)} ore, validazione: {len(y_va)} ore")

# %% [markdown]
# La rete è una lista di coppie `(W, b)`, una per strato, con `W` di forma uscite × ingressi come in PyTorch. Gli strati nascosti usano
# la ReLU, la tanh o la sigmoide; l'uscita è lineare e il costo è l'errore quadratico medio. Il codice qui sotto è già scritto: è la
# backpropagation a matrici del modulo 6, che qui serve solo come strumento. Leggilo, ma non serve modificarlo.

# %%
def attiva(nome, z):
    if nome == "relu":
        return np.maximum(0, z)
    if nome == "tanh":
        return np.tanh(z)
    return sigmoide(z)


def _derivata(nome, a, z):
    if nome == "relu":
        return (z > 0) * 1.0
    if nome == "tanh":
        return 1 - a ** 2
    return a * (1 - a)


def _passaggio(pesi, nome, X):
    """Tutti i z e le attivazioni, strato per strato. L'ultimo strato è lineare."""
    Z, A = [], [X]
    for l, (W, b) in enumerate(pesi):
        Z.append(A[-1] @ W.T + b)
        A.append(Z[-1] if l == len(pesi) - 1 else attiva(nome, Z[-1]))
    return Z, A


def gradienti(pesi, nome, X, y):
    """Il costo medio e i gradienti di ogni W e di ogni b."""
    Z, A = _passaggio(pesi, nome, X)
    errore = A[-1][:, 0] - y
    dZ = (2 * errore / len(y))[:, None]
    dW, db = [], []
    for l in reversed(range(len(pesi))):
        dW.insert(0, dZ.T @ A[l])
        db.insert(0, dZ.sum(axis=0))
        if l > 0:
            dZ = (dZ @ pesi[l][0]) * _derivata(nome, A[l], Z[l - 1])
    return np.mean(errore ** 2), dW, db


def crea_pesi(dimensioni, scala, rng):
    """Pesi normali a media zero; scala(n_ingressi, n_uscite) è la deviazione di uno strato. Bias a zero."""
    return [(rng.normal(0, scala(i, o), size=(o, i)), np.zeros(o)) for i, o in zip(dimensioni[:-1], dimensioni[1:])]


def addestra(pesi, nome, X, y, passi, eta, soglia=None):
    """Discesa del gradiente a lotto intero. Con `soglia` il gradiente si limita con il clipping."""
    pesi = [(W.copy(), b.copy()) for W, b in pesi]
    costi = []
    with np.errstate(all="ignore"):
        for _ in range(passi):
            costo, dW, db = gradienti(pesi, nome, X, y)
            costi.append(costo)
            g = dW + db
            if soglia is not None:
                g = clipping(g, soglia)
            for l, (W, b) in enumerate(pesi):
                W -= eta * g[l]
                b -= eta * g[len(pesi) + l]
    return pesi, costi


def r2(pesi, nome, X, y):
    previsti = _passaggio(pesi, nome, X)[1][-1][:, 0]
    return 1 - np.sum((y - previsti) ** 2) / np.sum((y - y.mean()) ** 2)


DIM = [4, 32, 16, 1]
print("parametri della rete 4-32-16-1:", sum(W.size + b.size for W, b in crea_pesi(DIM, lambda i, o: 1, np.random.default_rng(0))))

# %% [markdown]
# ## Tocca a te 1: tutti i pesi uguali
#
# Scrivi la funzione `pesi_costanti(dimensioni, valore)`: restituisce la lista di coppie `(W, b)` di una rete con le dimensioni date
# (per esempio `[4, 32, 16, 1]`), con **tutti** i pesi uguali a `valore` e tutti i bias a zero. `W` ha forma (uscite, ingressi).
# Subito dopo la userai per addestrare una rete: guarda che cosa succede ai 32 neuroni del primo strato.

# %% esercizio-1
# Tocca a te: la funzione
pesi_costanti = None

# %%
def _prova_costanti():
    for dim, val in [([4, 32, 16, 1], 0.1), ([2, 3, 1], -0.3)]:
        pesi = pesi_costanti(dim, val)
        if len(pesi) != len(dim) - 1:
            return False
        for (W, b), i, o in zip(pesi, dim[:-1], dim[1:]):
            if W.shape != (o, i) or b.shape != (o,) or not np.allclose(W, val) or np.any(b != 0):
                return False
    return True


controlla("pesi tutti uguali", _prova_costanti,
          "per ogni strato: (np.full((uscite, ingressi), valore), np.zeros(uscite)), con zip(dimensioni[:-1], dimensioni[1:])")

# %%
if pesi_costanti is not None:
    gemelli, costi_g = addestra(pesi_costanti(DIM, 0.1), "relu", X_tr, y_tr, 3000, 0.1)
    distinti = len(np.unique(gemelli[0][0].round(9), axis=0))
    print(f"neuroni diversi tra loro nel primo strato, dopo 3000 passi: {distinti} su {DIM[1]}")
    coefficienti = np.linalg.lstsq(np.column_stack([X_tr, np.ones(len(y_tr))]), y_tr, rcond=None)[0]
    retta = np.column_stack([X_va, np.ones(len(y_va))]) @ coefficienti
    r2_retta = 1 - np.sum((y_va - retta) ** 2) / np.sum((y_va - y_va.mean()) ** 2)
    print(f"R² sulla validazione: la rete con i neuroni gemelli {r2(gemelli, 'relu', X_va, y_va):.2f}, una regressione lineare sulle stesse colonne {r2_retta:.2f}")

# %% [markdown]
# Le 32 righe di `W` sono rimaste uguali: la rete ha 705 parametri, ma ne usa quanti ne userebbe con **un** neurone per strato. È la **simmetria dei pesi**.
# Per romperla servono pesi **a caso**. Ma a caso quanto? È la domanda del resto del notebook.
#
# ## La varianza delle attivazioni
#
# Un neurone calcola $z = \sum_j w_j a_j$. Se i pesi sono indipendenti, a media zero e con deviazione $\sigma_w$, e le $n$ attivazioni in ingresso
# hanno varianza $v$, allora $\mathrm{Var}(z) = n\,\sigma_w^2\,v$. Perché la varianza non cambi da uno strato al successivo serve $\sigma_w^2 = 1/n$.
# Con la ReLU, che azzera metà dei valori, la seconda potenza media dopo l'attivazione è **la metà**, e serve $\sigma_w^2 = 2/n$ (**He**).
# Per tanh e sigmoide si usa la media dei due lati dello strato, $\sigma_w^2 = 2/(n_{in} + n_{out})$ (**Xavier**).
#
# ## Tocca a te 2: due scale
#
# Scrivi `scala_xavier(n_in, n_out)` e `scala_he(n_in)`: restituiscono la **deviazione standard** (non la varianza) dei pesi di uno strato
# con `n_in` ingressi e `n_out` uscite.

# %% esercizio-2
# Tocca a te: due funzioni
scala_xavier = None
scala_he = None

# %%
def _prova_he_empirica():
    """Uno strato di 1000 neuroni ReLU con He: la varianza di z resta quella dell'ingresso."""
    rng = np.random.default_rng(2)
    n = 1000
    a = np.maximum(0, rng.normal(size=(300, n)))        # attivazioni di uno strato ReLU: seconda potenza media 1/2
    W = rng.normal(0, scala_he(n), size=(n, n))
    return abs(np.var(a @ W.T) - 1) < 0.15


controlla("scala di Xavier",
          lambda: np.isclose(scala_xavier(100, 100), 0.1) and np.isclose(scala_xavier(64, 32), np.sqrt(2 / 96)),
          "sqrt(2 / (n_in + n_out))")
controlla("scala di He",
          lambda: np.isclose(scala_he(200), 0.1) and np.isclose(scala_he(4), np.sqrt(0.5)) and _prova_he_empirica(),
          "sqrt(2 / n_in)")

# %% [markdown]
# ## Tocca a te 3: strato per strato
#
# Ora una rete profonda: 8 strati nascosti da 100 neuroni su 200 esempi con 100 ingressi a caso, di varianza 1.
# Scrivi `deviazioni(pesi, nome, X)`: fa il passaggio in avanti strato per strato (`nome` è `"relu"`, `"tanh"` o `"sigmoide"`, e c'è la
# funzione `attiva(nome, z)`) e restituisce la **lista delle deviazioni standard delle attivazioni degli strati nascosti**: per ognuno,
# `a.std()` su tutti i valori della matrice. L'ultimo strato, lineare, non conta. `pesi` è la lista di coppie `(W, b)`.

# %% esercizio-3
# Tocca a te: la funzione
deviazioni = None

# %%
def _prova_deviazioni():
    rng = np.random.default_rng(3)
    for nome in ["relu", "tanh", "sigmoide"]:
        pesi_ = crea_pesi([6, 10, 8, 5, 1], lambda i, o: 0.7, rng)
        X_ = rng.normal(size=(50, 6))
        attese = [a.std() for a in _passaggio(pesi_, nome, X_)[1][1:-1]]
        ottenute = deviazioni(pesi_, nome, X_)
        if len(ottenute) != 3 or not np.allclose(ottenute, attese):
            return False
    return True


controlla("deviazioni per strato", _prova_deviazioni,
          "a = X; per ogni (W, b) negli strati nascosti: a = attiva(nome, a @ W.T + b); poi aggiungi a.std() alla lista. pesi[:-1] sono i nascosti")

# %%
if deviazioni is not None and scala_xavier is not None and scala_he is not None:
    X_prof = np.random.default_rng(0).normal(size=(200, 100))
    DIM_PROF = [100] * 9 + [1]
    prove = [
        ("tanh", "dev. 0,01", lambda i, o: 0.01),
        ("tanh", "dev. 1", lambda i, o: 1.0),
        ("tanh", "Xavier", scala_xavier),
        ("relu", "dev. 0,01", lambda i, o: 0.01),
        ("relu", "dev. 1", lambda i, o: 1.0),
        ("relu", "Xavier", scala_xavier),
        ("relu", "He", lambda i, o: scala_he(i)),
    ]
    print("deviazione standard delle attivazioni, agli strati 1, 4 e 8")
    for nome, scala_nome, scala in prove:
        d = deviazioni(crea_pesi(DIM_PROF, scala, np.random.default_rng(0)), nome, X_prof)
        print(f"{nome:5s} {scala_nome:10s} {d[0]:10.2e} {d[3]:10.2e} {d[7]:10.2e}")

# %% [markdown]
# Si leggono subito: con deviazione 0,01 le attivazioni si **spengono** (di un fattore $\sqrt{100} \cdot 0{,}01 = 0{,}1$ a ogni strato);
# con deviazione 1 la ReLU **esplode** e la tanh **si satura** (valori vicini a $\pm 1$); con He la ReLU resta stabile.
# Xavier con la ReLU si spegne piano: manca il fattore 2.
#
# ## I gradienti che svaniscono
#
# La stessa rete profonda, ora **all'indietro**, con la sigmoide e con la ReLU, entrambe inizializzate bene per la loro attivazione.
# Si guarda la norma del gradiente dei pesi di ogni strato. Il massimo della derivata della sigmoide è 0,25: a ogni strato il gradiente
# può solo rimpicciolire.

# %%
rng = np.random.default_rng(0)
X_prof = rng.normal(size=(200, 100))
y_prof = rng.normal(size=200)
DIM_PROF = [100] * 9 + [1]

confronto = {
    "sigmoide + Xavier": ("sigmoide", lambda i, o: np.sqrt(2 / (i + o))),
    "relu + He": ("relu", lambda i, o: np.sqrt(2 / i)),
}
fig, assi = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for asse, (titolo, (nome, scala)) in zip(assi, confronto.items()):
    _, dW, _ = gradienti(crea_pesi(DIM_PROF, scala, np.random.default_rng(0)), nome, X_prof, y_prof)
    norme = [np.linalg.norm(g) for g in dW]
    asse.bar(range(1, 10), norme)
    asse.set_yscale("log")
    asse.set_title(titolo)
    asse.set_xlabel("strato (1 = il più vicino agli ingressi)")
    print(f"{titolo}: norma al primo strato / norma all'ultimo = {norme[0] / norme[-1]:.1e}")
assi[0].set_ylabel("norma del gradiente (scala logaritmica)")
plt.tight_layout()
plt.show()

# %% [markdown]
# Con la sigmoide il gradiente del primo strato è di **ordini di grandezza** più piccolo di quello dell'ultimo: i primi strati quasi non imparano,
# e il costo sembra non scendere. Con la ReLU e He il rapporto è di un fattore 10 circa, non di cinque ordini di grandezza.
#
# ## Tocca a te 4: i neuroni morti
#
# Un neurone ReLU con $z < 0$ per **tutti** gli esempi ha gradiente zero: non cambia più. Scrivi `frazione_morti(A)`: `A` è la matrice
# delle attivazioni ReLU di uno strato (righe: esempi, colonne: neuroni). Restituisce la **frazione di neuroni che valgono zero per ogni esempio**.

# %% esercizio-4
# Tocca a te: la funzione
frazione_morti = None

# %%
controlla("neuroni morti",
          lambda: np.isclose(frazione_morti(np.array([[0, 1, 0, 2], [0, 0, 0, 3], [0, 4, 0, 0]])), 0.5)
          and np.isclose(frazione_morti(np.array([[0.0, 0.0], [0.0, 5.0]])), 0.5)
          and np.isclose(frazione_morti(np.array([[1.0, 2.0], [3.0, 0.0]])), 0.0),
          "un neurone è morto se il suo massimo sulle righe è 0: (A.max(axis=0) == 0).mean()")

# %%
if frazione_morti is not None:
    for eta in [0.1, 0.3]:
        pesi_he, _ = addestra(crea_pesi(DIM, lambda i, o: np.sqrt(2 / i), np.random.default_rng(0)), "relu", X_tr, y_tr, 3000, eta)
        A = _passaggio(pesi_he, "relu", X_tr)[1]
        print(f"eta = {eta}: neuroni morti nel primo strato {frazione_morti(A[1]):.0%}, nel secondo {frazione_morti(A[2]):.0%}, "
              f"R² in validazione {r2(pesi_he, 'relu', X_va, y_va):.2f}")

# %% [markdown]
# ## Tocca a te 5: il clipping del gradiente
#
# Quando i gradienti esplodono, un solo passo può lanciare i pesi lontanissimo. Il **gradient clipping** per norma limita il passo:
# se la norma complessiva dei gradienti supera una `soglia`, tutti si moltiplicano per `soglia / norma`; altrimenti restano come sono.
#
# Scrivi `clipping(g, soglia)`: `g` è una **lista di array** (i gradienti di tutti i parametri) e la **norma è una sola, su tutti insieme**
# (la radice della somma dei quadrati di tutti gli elementi di tutti gli array). Restituisce la lista dei gradienti ridotti.

# %% esercizio-5
# Tocca a te: la funzione
clipping = None

# %%
def _prova_clipping_grande():
    g = [np.array([3.0, 0.0]), np.array([[0.0, 4.0]])]          # norma 5
    r = clipping(g, 1.0)
    return np.allclose(r[0], [0.6, 0.0]) and np.allclose(r[1], [[0.0, 0.8]])


controlla("clipping di un gradiente grande", _prova_clipping_grande,
          "norma = np.sqrt(sum((x ** 2).sum() for x in g)); fattore = min(1, soglia / norma); return [x * fattore for x in g]")
controlla("clipping lascia stare i gradienti piccoli",
          lambda: np.allclose(clipping([np.array([0.3, 0.4])], 1.0)[0], [0.3, 0.4]),
          "se la norma è già sotto la soglia il fattore è 1: usa min(1, soglia / norma)")

# %% [markdown]
# ## Cinque modi di partire, sulle ore vere
#
# Stessa rete 4-32-16-1 con la ReLU, stessi dati, stessa discesa (3000 passi, $\eta = 0{,}1$), cambia solo da dove si parte. Si stampano il
# costo iniziale, quello finale e l'R² in validazione.

# %%
if pesi_costanti is not None and scala_he is not None and clipping is not None:
    scelte = [
        ("tutti i pesi a 0,1", pesi_costanti(DIM, 0.1), None),
        ("normale, dev. 0,01", crea_pesi(DIM, lambda i, o: 0.01, np.random.default_rng(0)), None),
        ("normale, dev. 1", crea_pesi(DIM, lambda i, o: 1.0, np.random.default_rng(0)), None),
        ("normale, dev. 1 e clipping a 1", crea_pesi(DIM, lambda i, o: 1.0, np.random.default_rng(0)), 1.0),
        ("He", crea_pesi(DIM, lambda i, o: scala_he(i), np.random.default_rng(0)), None),
    ]
    plt.figure(figsize=(6.5, 3.2))
    for nome, pesi0, soglia in scelte:
        pesi_f, costi = addestra(pesi0, "relu", X_tr, y_tr, 3000, 0.1, soglia)
        print(f"{nome:32s} costo {costi[0]:9.3g} → {costi[-1]:.4f}   R² in validazione {r2(pesi_f, 'relu', X_va, y_va):6.2f}")
        plt.plot(np.clip(costi, 1e-3, 1e3), label=nome)
    plt.yscale("log")
    plt.xlabel("passo")
    plt.ylabel("costo di training (scala logaritmica)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# Leggi la tabella con calma. Chi parte da pesi tutti uguali non va oltre la retta; chi parte da pesi enormi ha un costo iniziale
# altissimo e, senza clipping, la rete resta morta; chi parte da pesi minuscoli impara, ma molto più lentamente; con He si parte da un costo ragionevole e si scende.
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


ATTESI = 7
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/08-inizializzazione.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Nella tabella delle deviazioni cambia la distribuzione dei pesi: da normale a uniforme tra $\pm\sqrt{6/n_{in}}$ (la He uniforme). Cambia qualcosa?
# - Con la sigmoide in tutti gli strati e la scala di Xavier, quanti passi servono perché il costo scenda? E con la ReLU? Prova con $\eta$ più alto per la sigmoide.
# - Invece di scegliere bene i pesi, si potrebbe **rimettere a posto** le attivazioni a ogni strato: è la batch normalization, nel modulo 10.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def pesi_costanti(dimensioni, valore):
#     return [(np.full((o, i), valore), np.zeros(o)) for i, o in zip(dimensioni[:-1], dimensioni[1:])]
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def scala_xavier(n_in, n_out):
#     return np.sqrt(2 / (n_in + n_out))
#
#
# def scala_he(n_in):
#     return np.sqrt(2 / n_in)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def deviazioni(pesi, nome, X):
#     a, risultato = X, []
#     for W, b in pesi[:-1]:
#         a = attiva(nome, a @ W.T + b)
#         risultato.append(a.std())
#     return risultato
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def frazione_morti(A):
#     return (A.max(axis=0) == 0).mean()
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def clipping(g, soglia):
#     norma = np.sqrt(sum((x ** 2).sum() for x in g))
#     fattore = min(1, soglia / norma) if norma > 0 else 1
#     return [x * fattore for x in g]
# ```

# %% [markdown]
# # 4 · Uscite e funzioni di costo
#
# Notebook del modulo 4 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/uscite-costo).
#
# La domanda è: **che cosa deve essere il numero in uscita da una rete, e come si misura l'errore?** Per prevedere i noleggi di
# un'ora (un numero), per dire se l'ora è piena (sì o no) e per riconoscere una cifra (una tra dieci) servono tre uscite e tre costi diversi.
# Scrivi in NumPy MSE, entropia incrociata binaria, softmax ed entropia incrociata con il loro gradiente, li controlli con
# il gradiente numerico e li usi per addestrare un riconoscitore di cifre. Le cifre sono quelle di *Optical Recognition of
# Handwritten Digits* (E. Alpaydin e C. Kaynak, UCI, licenza CC BY 4.0).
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
from sklearn.datasets import load_digits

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
# ## I dati e la divisione
#
# Le ore si dividono **per giorno**, così le 24 ore di uno stesso giorno stanno dalla stessa parte: tre giorni su cinque per
# addestrare, uno per la validazione, uno per il test (che in questo notebook non si tocca).
# Un'ora è **piena** se ha almeno 25 noleggi.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione = posto <= 2, posto == 3

noleggi = dati["noleggi"].to_numpy()
piena = (noleggi >= 25).astype(float)
print(f"ore di training: {training.sum()}, di validazione: {validazione.sum()}")
print(f"ore piene: {int(piena.sum())} su {len(dati)} ({100 * piena.mean():.1f}%)")

# le cifre scritte a mano: 1797 immagini 8×8, pixel da 0 a 16 (li riportiamo tra 0 e 1)
cifre = load_digits()
X_cifre = cifre.data / 16
y_cifre = cifre.target
posto_cifre = np.arange(len(y_cifre)) % 5

# %% [markdown]
# ## Regressione: uscita lineare e MSE
#
# Per i noleggi l'ultimo neurone non ha attivazione: l'uscita $\hat{y}$ è il punteggio $z$ così com'è. Il costo è la
# media dei quadrati degli errori (MSE):
#
# $$L = \frac{1}{m}\sum_{i=1}^{m} (\hat{y}_i - y_i)^2$$
#
# ## Tocca a te 1: l'MSE e il riferimento
#
# Scrivi la funzione `mse(previsti, veri)` (due array della stessa lunghezza) e calcola `mse_media`: l'MSE sulle ore di
# **validazione** di chi prevede sempre la **media dei noleggi del training**. È il riferimento da battere.

# %% esercizio-1
# Tocca a te: la funzione e il riferimento
mse = None
mse_media = None

# %%
_prev, _veri = np.array([50.0, 22.0, 60.0]), np.array([56.0, 16.0, 65.0])
controlla("la funzione mse",
          lambda: np.isclose(mse(_prev, _veri), np.mean((_prev - _veri) ** 2)) and np.isclose(mse(_veri, _veri), 0.0),
          "def mse(previsti, veri): return np.mean((previsti - veri) ** 2)")
controlla("l'MSE della media",
          lambda: np.isclose(mse_media, np.mean((noleggi[validazione] - noleggi[training].mean()) ** 2)),
          "mse_media = mse(noleggi[training].mean(), noleggi[validazione]) (la media è un solo numero: NumPy lo ripete per ogni ora)")

# %%
if mse_media is not None:
    print(f"MSE della media: {mse_media:.1f} noleggi²; errore tipico (la radice): {np.sqrt(mse_media):.1f} noleggi")

# %% [markdown]
# ## Due classi: logit, sigmoide ed entropia incrociata binaria
#
# L'ora piena vale $y = 1$, altrimenti $y = 0$. L'ultimo neurone calcola il **logit** $z$, e la sigmoide lo trasforma nella
# probabilità $p = \sigma(z)$. Il costo guarda la probabilità data alla risposta giusta:
#
# $$L = -\bigl[\, y \ln p + (1 - y)\ln(1 - p)\,\bigr]$$
#
# Calcolarlo come `-(y * np.log(p) + (1 - y) * np.log(1 - p))` ha un difetto: con un logit grande `p` diventa esattamente 1 e `np.log(0)` dà infinito.
# Scritto sui logit, il costo è $\ln(1 + e^{z}) - y z$, e si calcola senza problemi con `np.logaddexp(0, z)`, che è $\ln(1 + e^{z})$ calcolato in modo stabile.
#
# ## Tocca a te 2: l'entropia incrociata binaria sui logit
#
# Scrivi `bce(z, y)`: il costo **medio** su un array di logit `z` e di etichette `y` (0 o 1), con `np.logaddexp(0, z) - y * z`.
# Poi calcola `costo_frequenza`: il costo sulle ore di validazione di chi dà a **tutte** le ore la stessa probabilità, la frequenza delle ore piene
# del training. Serve il logit di quella probabilità: $z_0 = \ln\frac{f}{1 - f}$.

# %% esercizio-2
# Tocca a te: la funzione e il costo di chi conosce solo la frequenza
bce = None
costo_frequenza = None

# %%
def _bce_ingenuo(z, y):
    p = sigmoide(z)
    return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))


_z, _y = np.array([1.2, 0.5, -2.0, 3.0]), np.array([1.0, 0.0, 1.0, 0.0])
_f = piena[training].mean()
controlla("la funzione bce",
          lambda: np.isclose(bce(_z, _y), _bce_ingenuo(_z, _y)) and np.isfinite(bce(np.array([800.0]), np.array([0.0]))) and np.isclose(bce(np.array([800.0]), np.array([0.0])), 800.0),
          "def bce(z, y): return np.mean(np.logaddexp(0, z) - y * z)")
controlla("il costo di chi conosce la frequenza",
          lambda: np.isclose(costo_frequenza, _bce_ingenuo(np.full(validazione.sum(), np.log(_f / (1 - _f))), piena[validazione])),
          "f = piena[training].mean(); costo_frequenza = bce(np.full(validazione.sum(), np.log(f / (1 - f))), piena[validazione])")

# %%
if costo_frequenza is not None:
    print(f"chi non sa nulla (p = 0,5): {np.log(2):.3f}; chi conosce la frequenza: {costo_frequenza:.3f}")
    print("Una rete ha imparato qualcosa sulle ore piene solo se scende sotto il secondo numero, sulla validazione.")

# %% [markdown]
# ## Perché non l'MSE per classificare
#
# Con la sigmoide in uscita si potrebbe tenere l'MSE, $L = (p - y)^2$. Ma il gradiente rispetto al logit porta il fattore $p(1 - p)$:
# $\frac{\partial L}{\partial z} = 2(p - y)\,p\,(1 - p)$, mentre quello dell'entropia incrociata è $p - y$. Per un'ora piena ($y = 1$), vediamo i due gradienti al variare del logit.

# %%
z = np.linspace(-8, 8, 200)
p = sigmoide(z)
plt.plot(z, p - 1, label="entropia incrociata: $p - y$")
plt.plot(z, 2 * (p - 1) * p * (1 - p), label="MSE con la sigmoide: $2(p-y)p(1-p)$")
plt.xlabel("logit $z$ (ora piena, $y = 1$)")
plt.ylabel("gradiente rispetto a $z$")
plt.legend()
plt.show()
print(f"con z = -5: entropia {sigmoide(-5.0) - 1:.3f}, MSE {2 * (sigmoide(-5.0) - 1) * sigmoide(-5.0) * (1 - sigmoide(-5.0)):.3f}")

# %% [markdown]
# A sinistra la rete è sicura che l'ora non sia piena, e sbaglia: l'entropia incrociata la spinge forte, l'MSE quasi per niente.
#
# ## Più classi: la softmax
#
# Per le cifre ci sono dieci punteggi, uno per classe. La **softmax** li trasforma in probabilità che sommano a 1:
#
# $$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$
#
# Gli esponenziali crescono in fretta, quindi si sottrae a ogni riga il suo massimo: le probabilità non cambiano.
#
# ## Tocca a te 3: la softmax
#
# Scrivi `softmax(Z)` per una matrice `Z` con un esempio per riga e un punteggio per colonna: restituisce una matrice della stessa forma, con le probabilità
# su ogni riga. Usa `Z.max(axis=1, keepdims=True)` e `.sum(axis=1, keepdims=True)`.

# %% esercizio-3
# Tocca a te: tre righe
softmax = None

# %%
def _softmax_ingenua(Z):
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


_Z = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
controlla("la softmax",
          lambda: np.allclose(softmax(_Z), _softmax_ingenua(_Z))
          and np.allclose(softmax(_Z).sum(axis=1), 1.0)
          and np.allclose(softmax(_Z + 7.0), softmax(_Z))
          and np.all(np.isfinite(softmax(np.array([[1000.0, 0.0, -1000.0]])))),
          "E = np.exp(Z - Z.max(axis=1, keepdims=True)); return E / E.sum(axis=1, keepdims=True)")

# %% [markdown]
# ## Tocca a te 4: l'entropia incrociata
#
# Il costo guarda la probabilità della classe vera: $L = -\ln p_c$, mediata sugli esempi. Scrivi `entropia(Z, classi)`, con `Z` i punteggi (non le probabilità)
# e `classi` un array di interi (la classe vera di ogni riga): usa la tua `softmax`, e per prendere la probabilità giusta di ogni riga `P[np.arange(len(Z)), classi]`.
# Poi calcola `costo_zero`: il costo di una rete che dà punteggio 0 a tutte e dieci le cifre, su tutti i 1797 esempi.

# %% esercizio-4
# Tocca a te: la funzione e il costo di partenza
entropia = None
costo_zero = None

# %%
def _entropia_ingenua(Z, classi):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return float(np.mean(-np.log((E / E.sum(axis=1, keepdims=True))[np.arange(len(Z)), classi])))


_classi = np.array([0, 1])
controlla("la funzione entropia",
          lambda: np.isclose(entropia(_Z, _classi), _entropia_ingenua(_Z, _classi)),
          "P = softmax(Z); return -np.log(P[np.arange(len(Z)), classi]).mean()")
controlla("il costo di chi non sa nulla",
          lambda: np.isclose(costo_zero, np.log(10)),
          "costo_zero = entropia(np.zeros((len(y_cifre), 10)), y_cifre): con dieci classi uguali è -ln 0,1 = ln 10")

# %%
print(f"{len(y_cifre)} cifre 8×8, {X_cifre.shape[1]} pixel ciascuna, 10 classi")
if costo_zero is not None:
    print(f"costo di chi non sa nulla: {costo_zero:.3f} (= ln 10 = {np.log(10):.3f})")

# %% [markdown]
# ### La softmax due volte
#
# Un errore tipico: calcolare la softmax e poi dare le probabilità a una funzione che la contiene già (in PyTorch è `CrossEntropyLoss`, nel modulo 13). Qui lo vediamo con NumPy puro, sui punteggi $(4, 0, 0)$ e la prima classe vera:

# %%
z3 = np.array([[4.0, 0.0, 0.0]])
prob = np.exp(z3) / np.exp(z3).sum()
doppia = np.exp(prob) / np.exp(prob).sum()
print(f"una volta: p = {prob[0, 0]:.3f}, costo {-np.log(prob[0, 0]):.3f}")
print(f"due volte: p = {doppia[0, 0]:.3f}, costo {-np.log(doppia[0, 0]):.3f}")
punteggi_enormi = np.array([[100.0, 0.0, 0.0]])
p_enormi = np.exp(punteggi_enormi) / np.exp(punteggi_enormi).sum()
d_enormi = np.exp(p_enormi) / np.exp(p_enormi).sum()
print(f"anche con punteggi enormi il costo con la softmax doppia resta {-np.log(d_enormi[0, 0]):.3f}")

# %% [markdown]
# ## Il gradiente: uscita meno bersaglio
#
# Con la softmax e l'entropia incrociata, il gradiente del costo rispetto ai punteggi è $p_k - y_k$, con $y$ il vettore one-hot della classe vera
# (tutti zeri e un 1). Con un lotto di $m$ esempi si divide per $m$.
#
# ## Tocca a te 5: il gradiente rispetto ai punteggi
#
# Scrivi `grad_entropia(Z, classi)`: una matrice della forma di `Z`, con le probabilità meno il vettore one-hot, divise per il numero di esempi.
# Per sottrarre 1 nella colonna giusta di ogni riga: `G[np.arange(len(Z)), classi] -= 1`.

# %% esercizio-5
# Tocca a te: la funzione
grad_entropia = None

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


def _prova_gradiente():
    rng = np.random.default_rng(1)
    for esempi, classi_n in [(1, 3), (4, 3), (6, 10)]:
        Z_ = rng.normal(size=(esempi, classi_n))
        c_ = rng.integers(0, classi_n, size=esempi)
        G_ = grad_entropia(Z_, c_)
        if not (G_.shape == Z_.shape
                and np.allclose(G_, _numerico(lambda t: _entropia_ingenua(t, c_), Z_), atol=1e-6)
                and np.allclose(G_.sum(axis=1), 0.0, atol=1e-12)):
            return False
    return True


controlla("il gradiente dell'entropia incrociata", _prova_gradiente,
          "G = softmax(Z); G[np.arange(len(Z)), classi] -= 1; return G / len(Z)")

# %% [markdown]
# Il gradiente di ogni riga somma a 0: quello che sale su un punteggio scende sugli altri.
#
# ## Tocca a te 6: addestrare una softmax sulle cifre
#
# Con le tue funzioni si addestra già un riconoscitore di cifre, senza strati nascosti: un solo strato che dà i 10 punteggi,
# $Z = X W^\top + b$ con `W` di forma 10 × 64 e `b` di 10 numeri. Scrivi `addestra_softmax(X, classi, passi, eta)` che parte da `W` e `b` a zero,
# fa `passi` passi di discesa del gradiente su **tutto** il lotto e restituisce `W, b`. Per il gradiente: se `G` è `grad_entropia(Z, classi)`, allora
# `dW = G.T @ X` e `db = G.sum(axis=0)`.

# %% esercizio-6
# Tocca a te: la funzione
addestra_softmax = None

# %%
tr_c, va_c = posto_cifre <= 2, posto_cifre == 3


def _prova_forme():
    rng = np.random.default_rng(2)
    W_, b_ = addestra_softmax(rng.normal(size=(30, 5)), rng.integers(0, 3, size=30), 3, 0.1)
    return W_.shape == (3, 5) and b_.shape == (3,)


def _prova_cifre():
    W_, b_ = addestra_softmax(X_cifre[tr_c], y_cifre[tr_c], 300, 1.0)
    costo = _entropia_ingenua(X_cifre[tr_c] @ W_.T + b_, y_cifre[tr_c])
    giuste = ((X_cifre[va_c] @ W_.T + b_).argmax(axis=1) == y_cifre[va_c]).mean()
    return costo < 0.2 and giuste > 0.95


controlla("le forme di W e b", _prova_forme,
          "W = np.zeros((K, X.shape[1])) con K = classi.max() + 1, b = np.zeros(K); restituisci W, b")
controlla("il riconoscitore di cifre", _prova_cifre,
          "per ogni passo: Z = X @ W.T + b; G = grad_entropia(Z, classi); W -= eta * G.T @ X; b -= eta * G.sum(axis=0)")

# %%
if addestra_softmax is not None:
    W_c, b_c = addestra_softmax(X_cifre[tr_c], y_cifre[tr_c], 300, 1.0)
    Z_va = X_cifre[va_c] @ W_c.T + b_c
    print(f"costo di training {entropia(X_cifre[tr_c] @ W_c.T + b_c, y_cifre[tr_c]):.3f} (partiva da {np.log(10):.3f})")
    print(f"costo di validazione {entropia(Z_va, y_cifre[va_c]):.3f}, accuratezza di validazione {(Z_va.argmax(axis=1) == y_cifre[va_c]).mean():.3f}")

# %% [markdown]
# Un solo strato legge già le cifre. Con strati nascosti, nel modulo 14, andrà meglio; ma l'ultimo strato e il costo sono gli stessi di qui.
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


ATTESI = 10
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/04-uscite-costo.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Calcola il costo di validazione delle cifre ogni 10 passi dell'addestramento: dove smette di scendere? E con `eta = 0.01`, quanti passi servono?
# - Con la tua `addestra_softmax`, quali sono le due cifre che il riconoscitore confonde più spesso sulla validazione?
# - Un solo strato dà una frontiera di decisione lineare. Nel modulo 5 hai fatto il passaggio all'indietro per una rete con uno strato nascosto: come entra il gradiente "uscita meno bersaglio" in quel conto?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def mse(previsti, veri):
#     return np.mean((previsti - veri) ** 2)
#
#
# mse_media = mse(noleggi[training].mean(), noleggi[validazione])
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def bce(z, y):
#     return np.mean(np.logaddexp(0, z) - y * z)
#
#
# f = piena[training].mean()
# costo_frequenza = bce(np.full(validazione.sum(), np.log(f / (1 - f))), piena[validazione])
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def softmax(Z):
#     E = np.exp(Z - Z.max(axis=1, keepdims=True))
#     return E / E.sum(axis=1, keepdims=True)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def entropia(Z, classi):
#     P = softmax(Z)
#     return -np.log(P[np.arange(len(Z)), classi]).mean()
#
#
# costo_zero = entropia(np.zeros((len(y_cifre), 10)), y_cifre)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def grad_entropia(Z, classi):
#     G = softmax(Z)
#     G[np.arange(len(Z)), classi] -= 1
#     return G / len(Z)
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# def addestra_softmax(X, classi, passi, eta):
#     K = classi.max() + 1
#     W, b = np.zeros((K, X.shape[1])), np.zeros(K)
#     for _ in range(passi):
#         G = grad_entropia(X @ W.T + b, classi)
#         W -= eta * G.T @ X
#         b -= eta * G.sum(axis=0)
#     return W, b
# ```

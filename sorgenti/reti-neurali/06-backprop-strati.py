# %% [markdown]
# # 6 · Backpropagation per strati
#
# Notebook del modulo 6 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/backprop-strati).
#
# La domanda è: **come si calcola il gradiente del costo medio di un gruppo di esempi, per tutti i pesi di una rete, con pochi prodotti tra matrici?**
# Parti dalla rete 2-2-1 del modulo 5 su un lotto di tre ore inventate, scrivi in NumPy il passaggio in avanti e quello all'indietro,
# li generalizzi a una rete di qualsiasi misura, li controlli con il gradiente numerico e con il ciclo esempio per esempio, e infine li usi
# sulle ore vere di *Borgofranco in bici*.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli sono tutti giusti,
# compare il codice da scrivere nel modulo. Durata: circa 40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
import time
from pathlib import Path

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
# ## Un lotto di tre ore
#
# La rete è quella del modulo 5: due ingressi, due neuroni nascosti con la sigmoide, un'uscita lineare. I pesi sono gli stessi, ma ora gli esempi sono **tre**,
# uno per riga di `X`. La prima riga è l'esempio del modulo 5; le altre due sono inventate.
#
# La convenzione è quella di PyTorch: `W` ha una riga per neurone (forma uscite × ingressi), e uno strato calcola $Z = A W^\top + b$.
# Qui `W1` è 2×2, quadrata, apposta: una trasposta sbagliata non darebbe nessun errore, e la scopri solo con un controllo.

# %%
X = np.array([[1.0, 0.5], [0.0, 1.0], [1.0, -1.0]])   # un esempio per riga
Y = np.array([[1.0], [2.0], [0.0]])                     # un valore vero per riga
W1 = np.array([[0.5, -1.0], [1.0, 0.4]])                # una riga per neurone nascosto
b1 = np.array([0.0, -0.2])
W2 = np.array([[1.0, -0.5]])
b2 = np.array([0.2])
m = len(X)
print("forme: X", X.shape, "W1", W1.shape, "b1", b1.shape, "W2", W2.shape, "Y", Y.shape)

# %% [markdown]
# ## Tocca a te 1: il passaggio in avanti sul lotto
#
# Con i prodotti tra matrici, senza cicli sugli esempi, calcola: `Z1` (forma 3×2, prima della sigmoide), `A1` (le sigmoidi), `Y_hat` (le tre uscite, forma 3×1)
# e `L`, il costo **medio** $L = \frac{1}{m}\sum_i (\hat{y}_i - y_i)^2$. Il bias si somma a ogni riga: NumPy lo fa da solo con un vettore lungo quanto i neuroni.
# Nel modulo viene $L \approx 1{,}407$.

# %% esercizio-1
# Tocca a te: quattro righe
Z1 = None
A1 = None
Y_hat = None
L = None

# %%
def _costo_lotto(pesi, bias, X_, Y_):
    """Il costo medio calcolato un esempio per volta, con vettori: serve solo ai controlli."""
    costi = []
    for x_, y_ in zip(X_, Y_):
        a = x_
        for k, (W_, b_) in enumerate(zip(pesi, bias)):
            z = W_ @ a + b_
            a = z if k == len(pesi) - 1 else sigmoide(z)
        costi.append(float((a[0] - y_[0]) ** 2))
    return float(np.mean(costi))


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


controlla("il passaggio in avanti sul lotto",
          lambda: np.shape(Z1) == (3, 2) and np.shape(Y_hat) == (3, 1)
          and np.allclose(Z1, [[0.0, 1.0], [-1.0, 0.2], [1.5, 0.4]]) and np.allclose(A1, sigmoide(Z1))
          and np.allclose(Y_hat, A1 @ W2.T + b2) and np.isclose(L, _costo_lotto([W1, W2], [b1, b2], X, Y)),
          "Z1 = X @ W1.T + b1; A1 = sigmoide(Z1); Y_hat = A1 @ W2.T + b2; L = np.mean((Y_hat - Y) ** 2)")

# %% [markdown]
# ## Tocca a te 2: i gradienti dello strato di uscita
#
# Il primo gradiente è quello del costo medio rispetto alle uscite: $d\hat{Y} = \frac{2}{m}(\hat{Y} - Y)$, con il fattore $1/m$ della media: da qui in poi tutti i gradienti
# sono già medi. L'uscita è lineare, quindi $dZ^{[2]} = d\hat{Y}$.
#
# Poi, con le forme come guida:
#
# - `dW2` ha la forma di `W2`, 1×2: $dW^{[2]} = d\hat{Y}^\top A^{[1]}$;
# - `db2` ha la forma di `b2`: la somma di `dY` sugli esempi (`.sum(axis=0)`).
#
# Scrivi `dY`, `dW2` e `db2`.

# %% esercizio-2
# Tocca a te: tre righe
dY = None
dW2 = None
db2 = None

# %%
controlla("i gradienti dello strato di uscita",
          lambda: np.shape(dY) == (3, 1) and np.shape(dW2) == (1, 2) and np.shape(db2) == (1,)
          and np.allclose(dY, _numerico(lambda t: np.mean((t - Y) ** 2), Y_hat), atol=1e-6)
          and np.allclose(dW2, _numerico(lambda t: _costo_lotto([W1, t], [b1, b2], X, Y), W2), atol=1e-6)
          and np.allclose(db2, _numerico(lambda t: _costo_lotto([W1, W2], [b1, t], X, Y), b2), atol=1e-6),
          "dY = 2 * (Y_hat - Y) / m; dW2 = dY.T @ A1; db2 = dY.sum(axis=0)")

# %% [markdown]
# ## Tocca a te 3: all'indietro fino al primo strato
#
# Quattro passi, con le forme in mano:
#
# - `dA1` = $dZ^{[2]} W^{[2]}$, forma 3×2 come `A1`: $(3 \times 1)(1 \times 2)$;
# - `dZ1`: attraversando la sigmoide, elemento per elemento, $dA^{[1]} \odot A^{[1]} \odot (1 - A^{[1]})$;
# - `dW1` = $dZ^{[1]\top} X$, forma 2×2 come `W1`;
# - `db1`: la somma di `dZ1` sugli esempi.
#
# Con `W1` quadrata, `dZ1 @ X` ha anche la forma giusta, ma è sbagliato: il controllo lo vede.

# %% esercizio-3
# Tocca a te: quattro righe
dA1 = None
dZ1 = None
dW1 = None
db1 = None

# %%
controlla("i gradienti del primo strato",
          lambda: np.shape(dA1) == (3, 2) and np.shape(dW1) == (2, 2) and np.shape(db1) == (2,)
          and np.allclose(dA1, _numerico(lambda t: np.mean((t @ W2.T + b2 - Y) ** 2), A1), atol=1e-6)
          and np.allclose(dZ1, _numerico(lambda t: np.mean((sigmoide(t) @ W2.T + b2 - Y) ** 2), Z1), atol=1e-6)
          and np.allclose(dW1, _numerico(lambda t: _costo_lotto([t, W2], [b1, b2], X, Y), W1), atol=1e-6)
          and np.allclose(db1, _numerico(lambda t: _costo_lotto([W1, W2], [t, b2], X, Y), b1), atol=1e-6),
          "dA1 = dY @ W2; dZ1 = dA1 * A1 * (1 - A1); dW1 = dZ1.T @ X; db1 = dZ1.sum(axis=0)")

# %% [markdown]
# Confronta con il modulo (lì i numeri sono arrotondati a tre decimali). La prima riga di `dZ1` è quella del modulo 5 divisa per 3, il numero di ore:

# %%
if dZ1 is not None:
    print("dZ1 =", np.round(dZ1, 3).tolist())
    print("dW1 =", np.round(dW1, 3).tolist(), " db1 =", np.round(db1, 3).tolist())
    print("dW2 =", np.round(dW2, 3).tolist(), " db2 =", np.round(db2, 3).tolist())

# %% [markdown]
# ## Tocca a te 4: una funzione per qualsiasi rete
#
# Metti insieme i passi in una funzione `backprop_lotto(X, Y, pesi, bias)`. `pesi` e `bias` sono **liste**, uno per strato (`pesi[l]` ha forma uscite × ingressi dello strato `l`).
# Gli strati nascosti hanno la sigmoide, l'ultimo è lineare con un solo neurone, e `Y` ha forma $m \times 1$. La funzione restituisce tre cose, in quest'ordine:
# il costo medio `L`, la lista `dW` dei gradienti dei pesi e la lista `db` dei gradienti dei bias, nello stesso ordine di `pesi` e `bias`.
#
# Scrivila senza numeri fissi: la userai su reti di misure diverse. Ti servono un ciclo in avanti che conserva le `A`, e uno all'indietro che
# va dall'ultimo strato al primo, con le stesse quattro formule delle celle 2 e 3.

# %% esercizio-4
# Tocca a te: la funzione
backprop_lotto = None

# %%
def _prova_backprop():
    rng = np.random.default_rng(1)
    for dimensioni, esempi in [([2, 2, 1], 3), ([4, 3, 1], 5), ([3, 5, 4, 1], 7), ([5, 1], 4)]:
        pesi_ = [rng.normal(size=(u, i)) for i, u in zip(dimensioni[:-1], dimensioni[1:])]
        bias_ = [rng.normal(size=u) for u in dimensioni[1:]]
        X_, Y_ = rng.normal(size=(esempi, dimensioni[0])), rng.normal(size=(esempi, 1))
        L_, dW_, db_ = backprop_lotto(X_, Y_, pesi_, bias_)
        if not np.isclose(L_, _costo_lotto(pesi_, bias_, X_, Y_)):
            return False
        for l in range(len(pesi_)):
            f_W = lambda t: _costo_lotto(pesi_[:l] + [t] + pesi_[l + 1:], bias_, X_, Y_)
            f_b = lambda t: _costo_lotto(pesi_, bias_[:l] + [t] + bias_[l + 1:], X_, Y_)
            if not (np.shape(dW_[l]) == pesi_[l].shape and np.allclose(dW_[l], _numerico(f_W, pesi_[l]), atol=1e-5)
                    and np.shape(db_[l]) == bias_[l].shape and np.allclose(db_[l], _numerico(f_b, bias_[l]), atol=1e-5)):
                return False
    return True


controlla("backprop su reti di ogni misura", _prova_backprop,
          "in avanti: A = [X]; per ogni strato Z = A[-1] @ W.T + b e A.append(sigmoide(Z)), tranne l'ultimo (lineare). All'indietro: dZ = 2 * (A[-1] - Y) / m, poi per ogni strato dW = dZ.T @ A[l], db = dZ.sum(axis=0), dA = dZ @ W, dZ = dA * A[l] * (1 - A[l]). Finisci con return L, dW, db")

# %%
pesi3, bias3 = [W1, W2], [b1, b2]   # la rete del lotto di tre ore, come liste

# %% [markdown]
# ## Tocca a te 5: il ciclo e le matrici
#
# Torna al lotto di tre ore. Nel modulo 5 il gradiente di un esempio solo si calcolava per volta; il gradiente **medio** del lotto è la media dei tre.
# Con la tua `backprop_lotto` chiamata **un esempio per volta** (`X[i:i+1]`, `Y[i:i+1]`, forma $1 \times 2$ e $1 \times 1$) calcola:
#
# - `dW_ciclo`: la lista dei `dW` **medi** sugli esempi (la media dei tre `dW`, strato per strato);
# - `dW_somma`: la lista dei `dW` **sommati**, senza dividere per 3.
#
# La media coincide con il gradiente del costo medio; la somma è quello che esce se dimentichi il fattore $1/m$.

# %% esercizio-5
# Tocca a te: un ciclo sui tre esempi
dW_ciclo = None
dW_somma = None

# %%
def _gradiente_medio_numerico():
    return [_numerico(lambda t: _costo_lotto(pesi3[:l] + [t] + pesi3[l + 1:], bias3, X, Y), pesi3[l]) for l in range(2)]


controlla("il ciclo dà il gradiente medio",
          lambda: all(np.allclose(a, b, atol=1e-6) for a, b in zip(dW_ciclo, _gradiente_medio_numerico())),
          "per ogni i: _, dW_i, _ = backprop_lotto(X[i:i+1], Y[i:i+1], pesi3, bias3); somma i dW_i strato per strato, poi dividi per 3")
controlla("senza il fattore 1/m il gradiente è 3 volte più grande",
          lambda: all(np.allclose(a, 3 * b, atol=1e-6) for a, b in zip(dW_somma, _gradiente_medio_numerico())),
          "dW_somma è la somma dei tre dW, senza la divisione per 3: con un solo esempio backprop_lotto divide per m = 1")

# %% [markdown]
# Con un esempio solo, `backprop_lotto` divide per $m = 1$: i tre gradienti sono quelli del modulo 5, e la loro media è quella del lotto. Il lotto intero, però, li dà
# tutti in una sola chiamata. Quanto conviene? Tra poco lo misuri.
#
# ## Le ore vere: la rete 4-32-16-1
#
# Ora la rete dei noleggi all'ora: 4 ingressi (ora, feriale, temperatura, pioggia, riportati a numeri vicini a 1), strati nascosti da 32 e 16 neuroni, un'uscita:
# i noleggi dell'ora divisi per 100. I pesi sono a caso, come all'inizio di un addestramento. Il lotto è di 32 ore scelte a caso nell'anno.

# %%
X_tutte = np.column_stack([dati["ora"] / 23, dati["feriale"], (dati["temperatura"] - 15) / 10, dati["pioggia"]])
y_tutte = (dati["noleggi"].to_numpy() / 100).reshape(-1, 1)

scelte = np.random.default_rng(0).choice(len(dati), size=32, replace=False)
X32, y32 = X_tutte[scelte], y_tutte[scelte]

rng = np.random.default_rng(5)
dimensioni = [4, 32, 16, 1]
pesi_rete = [rng.normal(0, 0.3, size=(u, i)) for i, u in zip(dimensioni[:-1], dimensioni[1:])]
bias_rete = [np.zeros(u) for u in dimensioni[1:]]
eta = 0.1
n_par = sum(W.size + b.size for W, b in zip(pesi_rete, bias_rete))
print(f"X32: {X32.shape}, y32: {y32.shape}; parametri: {n_par}")

# %% [markdown]
# ## Tocca a te 6: forme e un passo di discesa sul lotto
#
# Con la tua funzione, sul lotto di 32 ore:
#
# - `L_32`, `dW_32`, `db_32`: il risultato di `backprop_lotto(X32, y32, pesi_rete, bias_rete)`;
# - `forme_dW`: la lista delle forme dei `dW` (`.shape` di ognuno). Devono essere quelle dei pesi: 32×4, 16×32, 1×16;
# - un passo di discesa con $\eta = 0{,}1$: le liste `pesi_dopo` e `bias_dopo` (ogni parametro meno $\eta$ per il suo gradiente) e `L_dopo`, il costo medio del lotto con i nuovi pesi.

# %% esercizio-6
# Tocca a te: la chiamata, le forme, il passo
L_32 = None
dW_32 = None
db_32 = None
forme_dW = None
pesi_dopo = None
bias_dopo = None
L_dopo = None

# %%
controlla("le forme dei gradienti",
          lambda: forme_dW == [(32, 4), (16, 32), (1, 16)] and [g.shape for g in db_32] == [(32,), (16,), (1,)],
          "L_32, dW_32, db_32 = backprop_lotto(X32, y32, pesi_rete, bias_rete); forme_dW = [g.shape for g in dW_32]")
controlla("un passo di discesa sul lotto",
          lambda: np.isclose(L_32, _costo_lotto(pesi_rete, bias_rete, X32, y32))
          and np.isclose(L_dopo, _costo_lotto(pesi_dopo, bias_dopo, X32, y32)) and L_dopo < L_32
          and np.allclose(pesi_dopo[1], pesi_rete[1] - eta * dW_32[1]),
          "pesi_dopo = [W - eta * g for W, g in zip(pesi_rete, dW_32)]; bias_dopo = [b - eta * g for b, g in zip(bias_rete, db_32)]; L_dopo = backprop_lotto(X32, y32, pesi_dopo, bias_dopo)[0]")

# %%
if L_dopo is not None:
    print(f"costo medio del lotto: prima {L_32:.4f}, dopo un passo {L_dopo:.4f}")

# %% [markdown]
# ## Ciclo contro matrici
#
# Le moltiplicazioni sono le stesse, ma una chiamata a NumPy le fa in blocco. Qui si cronometra la tua funzione sul lotto di 32 ore:
# una chiamata sola contro 32 chiamate, una per ora (e dopo averle sommate si avrebbe lo stesso gradiente). I tempi cambiano da una macchina all'altra:
# conta il rapporto.

# %%
if backprop_lotto is not None:
    ripetizioni = 200
    t0 = time.perf_counter()
    for _ in range(ripetizioni):
        backprop_lotto(X32, y32, pesi_rete, bias_rete)
    t_matrici = (time.perf_counter() - t0) / ripetizioni
    t0 = time.perf_counter()
    for _ in range(ripetizioni):
        for i in range(32):
            backprop_lotto(X32[i:i + 1], y32[i:i + 1], pesi_rete, bias_rete)
    t_ciclo = (time.perf_counter() - t0) / ripetizioni
    print(f"un lotto da 32 ore: matrici {t_matrici * 1000:.2f} ms, ciclo {t_ciclo * 1000:.2f} ms, il ciclo è {t_ciclo / t_matrici:.0f} volte più lento")

# %% [markdown]
# ## Un lotto è una stima del gradiente di tutto l'anno
#
# Il gradiente di un lotto non è quello delle 8760 ore, ma gli somiglia. Si confronta con il gradiente su tutto l'anno (una sola chiamata a matrici, 8760 righe)
# usando la **similarità del coseno** tra i due gradienti dei pesi del primo strato: vale 1 se hanno la stessa direzione.

# %%
if backprop_lotto is not None:
    _, dW_anno, _ = backprop_lotto(X_tutte, y_tutte, pesi_rete, bias_rete)
    anno = dW_anno[0].ravel()
    for dimensione in [8, 32, 256, 2048]:
        # il coseno medio su 20 lotti scelti a caso
        coseni = []
        for seme in range(20):
            idx = np.random.default_rng(seme).choice(len(dati), size=dimensione, replace=False)
            _, dW_l, _ = backprop_lotto(X_tutte[idx], y_tutte[idx], pesi_rete, bias_rete)
            g = dW_l[0].ravel()
            coseni.append(g @ anno / (np.linalg.norm(g) * np.linalg.norm(anno)))
        print(f"lotti da {dimensione:5d} ore: coseno medio con il gradiente dell'anno {np.mean(coseni):.3f}")

# %% [markdown]
# Più il lotto è grande, più la direzione è quella giusta; un lotto piccolo è un gradiente rumoroso, ma costa molto meno. È il compromesso del modulo 7.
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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/06-backprop-strati.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Cambia la sigmoide con la ReLU, $\max(0, z)$, la cui derivata è 1 per $z > 0$ e 0 altrimenti: che cosa cambia in `backprop_lotto`, e in quale riga?
# - Scambia di proposito una trasposta (`dZ1 @ X` al posto di `dZ1.T @ X`) su una rete con più neuroni che ingressi: che errore dà NumPy? E su `W1` quadrata?
# - Ripeti il passo di discesa sul lotto cento volte, cambiando lotto a ogni passo: come scende il costo? Nel modulo 7 vedrai perché la discesa semplice non basta.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# Z1 = X @ W1.T + b1
# A1 = sigmoide(Z1)
# Y_hat = A1 @ W2.T + b2
# L = np.mean((Y_hat - Y) ** 2)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# dY = 2 * (Y_hat - Y) / m
# dW2 = dY.T @ A1
# db2 = dY.sum(axis=0)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# dA1 = dY @ W2
# dZ1 = dA1 * A1 * (1 - A1)
# dW1 = dZ1.T @ X
# db1 = dZ1.sum(axis=0)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def backprop_lotto(X, Y, pesi, bias):
#     m = len(X)
#     A = [X]
#     for k, (W, b) in enumerate(zip(pesi, bias)):
#         Z = A[-1] @ W.T + b
#         A.append(Z if k == len(pesi) - 1 else sigmoide(Z))
#     L = np.mean((A[-1] - Y) ** 2)
#     dZ = 2 * (A[-1] - Y) / m
#     dW, db = [None] * len(pesi), [None] * len(pesi)
#     for l in range(len(pesi) - 1, -1, -1):
#         dW[l] = dZ.T @ A[l]
#         db[l] = dZ.sum(axis=0)
#         if l > 0:
#             dA = dZ @ pesi[l]
#             dZ = dA * A[l] * (1 - A[l])
#     return L, dW, db
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# dW_somma = [np.zeros_like(W) for W in pesi3]
# for i in range(3):
#     _, dW_i, _ = backprop_lotto(X[i:i + 1], Y[i:i + 1], pesi3, bias3)
#     dW_somma = [s + g for s, g in zip(dW_somma, dW_i)]
# dW_ciclo = [s / 3 for s in dW_somma]
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# L_32, dW_32, db_32 = backprop_lotto(X32, y32, pesi_rete, bias_rete)
# forme_dW = [g.shape for g in dW_32]
# pesi_dopo = [W - eta * g for W, g in zip(pesi_rete, dW_32)]
# bias_dopo = [b - eta * g for b, g in zip(bias_rete, db_32)]
# L_dopo = backprop_lotto(X32, y32, pesi_dopo, bias_dopo)[0]
# ```

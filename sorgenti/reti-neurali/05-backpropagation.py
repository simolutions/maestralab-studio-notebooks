# %% [markdown]
# # 5 · Backpropagation a mano
#
# Notebook del modulo 5 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/backpropagation).
#
# La domanda è: **come si trovano, tutte insieme, le derivate del costo rispetto a ogni peso di una rete?**
# Scrivi in NumPy il passaggio in avanti e quello all'indietro della rete 2-2-1 del modulo, li controlli con il
# gradiente numerico e poi calcoli il gradiente medio su cento ore vere di *Borgofranco in bici*.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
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
# ## La rete 2-2-1 del modulo
#
# Due ingressi, due neuroni nascosti con la sigmoide, un'uscita lineare, costo $L = (\hat{y} - y)^2$ su un esempio solo.
# La riga $k$ di `W` contiene i pesi del neurone nascosto $k$: `W[0]` è $(w_{11}, w_{12})$. I pesi sono quelli del modulo.

# %%
x = np.array([1.0, 0.5])
y = 1.0
W = np.array([[0.5, -1.0], [1.0, 0.4]])
b = np.array([0.0, -0.2])
v = np.array([1.0, -0.5])
c = 0.2

# %% [markdown]
# ## Tocca a te 1: il passaggio in avanti
#
# Calcola, in quest'ordine: `z` (il vettore $z_1, z_2$), `h` (le loro sigmoidi), `y_hat` (l'uscita) e `L` (il costo).
# Usa `W @ x` per le due somme pesate insieme. Nel modulo, a mano, viene $z = (0;\ 1)$ e $L \approx 0{,}443$.

# %% esercizio-1
# Tocca a te: quattro righe
z = None
h = None
y_hat = None
L = None

# %%
def _costo(W_, b_, v_, c_, x_=x, y_=y):
    """Il costo della rete scritto tutto in una riga: serve solo ai controlli."""
    return float((v_ @ sigmoide(W_ @ x_ + b_) + c_ - y_) ** 2)


controlla("il passaggio in avanti",
          lambda: np.allclose(z, [0.0, 1.0]) and np.allclose(h, sigmoide(np.array([0.0, 1.0])))
          and np.isclose(L, _costo(W, b, v, c)) and np.isclose(y_hat, v @ h + c),
          "z = W @ x + b; h = sigmoide(z); y_hat = v @ h + c; L = (y_hat - y) ** 2")

# %% [markdown]
# ## Tocca a te 2: i gradienti dell'uscita
#
# Il primo gradiente è quello del quadrato: $\frac{\partial L}{\partial \hat{y}} = 2(\hat{y} - y)$. L'uscita è una somma di prodotti,
# quindi il gradiente di $v_k$ è quello di $\hat{y}$ per $h_k$, e quello di $c$ è quello di $\hat{y}$.
#
# Scrivi `d_y_hat` (un numero), `d_v` (un vettore di due numeri) e `d_c` (un numero).

# %% esercizio-2
# Tocca a te: tre righe
d_y_hat = None
d_v = None
d_c = None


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


controlla("i gradienti dell'uscita",
          lambda: np.isclose(d_y_hat, 2 * (v @ sigmoide(W @ x + b) + c - y))
          and np.allclose(d_v, _numerico(lambda t: _costo(W, b, t, c), v), atol=1e-6)
          and np.isclose(d_c, _numerico(lambda t: _costo(W, b, v, t[0]), [c])[0], atol=1e-6),
          "d_y_hat = 2 * (y_hat - y); d_v = d_y_hat * h; d_c = d_y_hat")

# %% [markdown]
# Il gradiente di $\hat{y}$ è negativo: l'uscita è sotto il valore vero, e alzarla farebbe scendere il costo.
#
# ## Tocca a te 3: all'indietro fino al primo strato
#
# Tre passi, come nel modulo:
#
# - `d_h`: lungo i pesi $v$ il gradiente di $\hat{y}$ si moltiplica per il peso;
# - `d_z`: attraversando la sigmoide si moltiplica per la sua derivata $h(1 - h)$;
# - `d_W` (una matrice 2×2, come `W`) e `d_b`: il gradiente di $w_{kj}$ è quello di $z_k$ per $x_j$, quello di $b_k$ è quello di $z_k$.
#
# Per `d_W` c'è `np.outer(a, b)`, che mette in riga $k$ e colonna $j$ il prodotto `a[k] * b[j]`.

# %% esercizio-3
# Tocca a te: quattro righe
d_h = None
d_z = None
d_W = None
d_b = None

# %%
controlla("i gradienti del primo strato",
          lambda: np.allclose(d_W, _numerico(lambda t: _costo(t, b, v, c), W), atol=1e-6)
          and np.allclose(d_b, _numerico(lambda t: _costo(W, t, v, c), b), atol=1e-6)
          and np.allclose(d_z, d_b) and np.allclose(d_h, d_y_hat * v),
          "d_h = d_y_hat * v; d_z = d_h * h * (1 - h); d_W = np.outer(d_z, x); d_b = d_z")

# %% [markdown]
# Nove gradienti con un passaggio all'indietro solo. Confrontali con il modulo (lì sono arrotondati a tre decimali):

# %%
if d_W is not None:
    print("d_W =", np.round(d_W, 3).tolist(), " d_b =", np.round(d_b, 3).tolist())
    print("d_v =", np.round(d_v, 3).tolist(), " d_c =", round(float(d_c), 3))

# %% [markdown]
# ## Tocca a te 4: una funzione per tutte le reti
#
# Metti insieme i passi in una funzione `backprop(W, b, v, c, x, y)` che restituisce cinque cose, in quest'ordine:
# il costo `L` e i gradienti `d_W`, `d_b`, `d_v`, `d_c`. Scrivila senza numeri fissi: deve funzionare con
# **qualunque** numero di ingressi e di neuroni nascosti (`W` di forma nascosti × ingressi), perché la userai subito su una rete più grande.

# %% esercizio-4
# Tocca a te: la funzione
backprop = None

# %%
def _prova_backprop():
    rng = np.random.default_rng(1)
    for ingressi, nascosti in [(2, 2), (4, 3), (3, 5)]:
        W_, b_ = rng.normal(size=(nascosti, ingressi)), rng.normal(size=nascosti)
        v_, c_ = rng.normal(size=nascosti), float(rng.normal())
        x_, y_ = rng.normal(size=ingressi), float(rng.normal())
        L_, dW_, db_, dv_, dc_ = backprop(W_, b_, v_, c_, x_, y_)
        f = lambda Wt, bt, vt, ct: _costo(Wt, bt, vt, ct, x_, y_)
        if not (np.isclose(L_, f(W_, b_, v_, c_))
                and np.allclose(dW_, _numerico(lambda t: f(t, b_, v_, c_), W_), atol=1e-5)
                and np.allclose(db_, _numerico(lambda t: f(W_, t, v_, c_), b_), atol=1e-5)
                and np.allclose(dv_, _numerico(lambda t: f(W_, b_, t, c_), v_), atol=1e-5)
                and np.isclose(dc_, _numerico(lambda t: f(W_, b_, v_, t[0]), [c_])[0], atol=1e-5)):
            return False
    return True


controlla("backprop su reti di ogni misura", _prova_backprop,
          "copia le righe delle celle 1, 2 e 3 dentro def backprop(W, b, v, c, x, y): e finisci con return L, d_W, d_b, d_v, d_c")

# %% [markdown]
# ## Tocca a te 5: il controllo con il gradiente numerico
#
# Il controllo che hai appena superato è fatto con il **gradiente numerico**: ogni parametro spostato di $h$ in su e in giù,
# $\frac{L(\theta + h) - L(\theta - h)}{2h}$. Ora scrivilo tu, per i due pesi $v$ della rete 2-2-1, con $h = 10^{-5}$: il vettore
# `d_v_numerico`. Poi calcola `errore`, l'**errore relativo** tra `d_v_numerico` e il `d_v` della tua backpropagation:
#
# $$\frac{\lVert a - b \rVert}{\lVert a \rVert + \lVert b \rVert}$$
#
# (la norma è `np.linalg.norm`). Per avere il costo con altri pesi usa `backprop(W, b, v_spostato, c, x, y)[0]`.

# %% esercizio-5
passo_h = 1e-5

# Tocca a te: due spostamenti per ognuno dei due pesi, poi l'errore relativo
d_v_numerico = None
errore = None

# %%
controlla("il gradiente numerico di v",
          lambda: np.allclose(d_v_numerico, _numerico(lambda t: _costo(W, b, t, c), v), atol=1e-8),
          "per k in range(2): sposta v[k] di +passo_h e di -passo_h (su due copie di v) e fai (L_piu - L_meno) / (2 * passo_h)")
controlla("l'errore relativo",
          lambda: np.isclose(errore, np.linalg.norm(d_v - d_v_numerico) / (np.linalg.norm(d_v) + np.linalg.norm(d_v_numerico)))
          and errore < 1e-7,
          "errore = np.linalg.norm(d_v - d_v_numerico) / (np.linalg.norm(d_v) + np.linalg.norm(d_v_numerico))")

# %%
if errore is not None:
    print(f"errore relativo: {errore:.1e}  (sotto 1e-7 la backpropagation è giusta)")

# %% [markdown]
# ## Cento ore vere
#
# Ora una rete un po' più grande, sulle ore di Borgofranco: 4 ingressi (ora, feriale, temperatura, pioggia, riportati a numeri
# vicini a 1), 3 neuroni nascosti, un'uscita, i noleggi dell'ora divisi per 100. Pesi iniziali a caso, come all'inizio di un addestramento.
# Le ore sono cento, scelte a caso nell'anno.

# %%
ore = dati.sample(100, random_state=0)
X100 = np.column_stack([ore["ora"] / 23, ore["feriale"], (ore["temperatura"] - 15) / 10, ore["pioggia"]])
y100 = ore["noleggi"].to_numpy() / 100

rng = np.random.default_rng(5)
W4 = rng.normal(0, 0.5, size=(3, 4))
b4 = np.zeros(3)
v4 = rng.normal(0, 0.5, size=3)
c4 = 0.0
print(f"X100: {X100.shape}, noleggi/100 da {y100.min():.2f} a {y100.max():.2f}")

# %% [markdown]
# ## Tocca a te 6: il gradiente medio
#
# Il costo su tante ore è la **media** dei costi delle singole ore, e quindi il suo gradiente è la media dei gradienti.
# Con un ciclo `for` sulle cento righe, chiama la tua `backprop` su ogni ora e fai la media: scrivi `L_medio`,
# `dW_medio` (3×4), `db_medio`, `dv_medio` e `dc_medio`.

# %% esercizio-6
# Tocca a te: un ciclo sulle 100 ore, poi le medie
L_medio = None
dW_medio = None
db_medio = None
dv_medio = None
dc_medio = None


# %%
def _medi_con_matrici():
    """Lo stesso conto per tutte le ore insieme, con le matrici: è quello che farai nel modulo 6."""
    Z = X100 @ W4.T + b4
    H = sigmoide(Z)
    E = H @ v4 + c4 - y100
    m = len(y100)
    dY = 2 * E / m
    dZ = np.outer(dY, v4) * H * (1 - H)
    return np.mean(E ** 2), dZ.T @ X100, dZ.sum(axis=0), H.T @ dY, dY.sum()


controlla("il costo medio", lambda: np.isclose(L_medio, _medi_con_matrici()[0]),
          "somma i costi delle 100 ore (il primo valore restituito da backprop) e dividi per 100")
controlla("il gradiente medio",
          lambda: all(np.allclose(a, b_) for a, b_ in zip([dW_medio, db_medio, dv_medio, dc_medio], _medi_con_matrici()[1:])),
          "parti da zero (np.zeros_like(W4) …), per ogni i somma i gradienti di backprop(W4, b4, v4, c4, X100[i], y100[i]), poi dividi per 100")

# %% [markdown]
# ## Un passo di discesa
#
# Con il gradiente medio si fa un passo, e si guarda il costo medio: deve scendere.

# %%
if dW_medio is not None:
    eta = 0.5
    W5, b5, v5, c5 = W4 - eta * dW_medio, b4 - eta * db_medio, v4 - eta * dv_medio, c4 - eta * dc_medio
    dopo = np.mean([backprop(W5, b5, v5, c5, X100[i], y100[i])[0] for i in range(100)])
    print(f"costo medio: prima {L_medio:.4f}, dopo un passo {dopo:.4f}")

# %% [markdown]
# Per un passo solo hai chiamato `backprop` cento volte. La rete vera del corso, sulle 8760 ore dell'anno e con 705 parametri,
# lo fa con prodotti tra matrici, tutti gli esempi insieme: è il modulo 6.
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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/05-backpropagation.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Ripeti il passo di discesa sulle cento ore cinquanta volte, ricalcolando ogni volta il gradiente medio: come scende il costo?
# - Rifai il controllo numerico con $h = 10^{-12}$: che errore relativo esce, e perché?
# - Cambia la sigmoide con la ReLU, $\max(0, z)$, la cui derivata è 1 per $z > 0$ e 0 altrimenti: che cosa cambia in `backprop`?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# z = W @ x + b
# h = sigmoide(z)
# y_hat = v @ h + c
# L = (y_hat - y) ** 2
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# d_y_hat = 2 * (y_hat - y)
# d_v = d_y_hat * h
# d_c = d_y_hat
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# d_h = d_y_hat * v
# d_z = d_h * h * (1 - h)
# d_W = np.outer(d_z, x)
# d_b = d_z
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def backprop(W, b, v, c, x, y):
#     z = W @ x + b
#     h = sigmoide(z)
#     y_hat = v @ h + c
#     L = (y_hat - y) ** 2
#     d_y_hat = 2 * (y_hat - y)
#     d_v, d_c = d_y_hat * h, d_y_hat
#     d_z = d_y_hat * v * h * (1 - h)
#     return L, np.outer(d_z, x), d_z, d_v, d_c
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# passo_h = 1e-5
#
# d_v_numerico = np.zeros(2)
# for k in range(2):
#     v_piu, v_meno = v.copy(), v.copy()
#     v_piu[k] += passo_h
#     v_meno[k] -= passo_h
#     L_piu = backprop(W, b, v_piu, c, x, y)[0]
#     L_meno = backprop(W, b, v_meno, c, x, y)[0]
#     d_v_numerico[k] = (L_piu - L_meno) / (2 * passo_h)
# errore = np.linalg.norm(d_v - d_v_numerico) / (np.linalg.norm(d_v) + np.linalg.norm(d_v_numerico))
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# L_medio = 0.0
# dW_medio, db_medio, dv_medio, dc_medio = np.zeros_like(W4), np.zeros_like(b4), np.zeros_like(v4), 0.0
# for i in range(100):
#     L_i, dW_i, db_i, dv_i, dc_i = backprop(W4, b4, v4, c4, X100[i], y100[i])
#     L_medio += L_i / 100
#     dW_medio += dW_i / 100
#     db_medio += db_i / 100
#     dv_medio += dv_i / 100
#     dc_medio += dc_i / 100
# ```

# %% [markdown]
# # 16 · Minimi quadrati
#
# Notebook del modulo 16 di **Geometria e algebra lineare**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/algebra-lineare/moduli/minimi-quadrati).
#
# La domanda è: **quanti noleggi in più per ogni grado di temperatura?** I dati sono quelli di *Borgofranco in bici*:
# 730 giorni, e quindi un sistema $X\boldsymbol{\beta} = \mathbf{y}$ con 730 equazioni e 2 incognite, che non ha soluzione.
# Si cerca il $\boldsymbol{\beta}$ che lo avvicina di più, con le matrici e senza scikit-learn (che arriva solo alla fine, per un confronto).
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("../ml-da-capo/dati/noleggi.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/noleggi.csv"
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


print(f"{len(dati)} giorni, {dati.shape[1]} colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## Tre punti, a mano e con NumPy
#
# Il modulo parte da tre misure, $(0;\,1)$, $(1;\,3)$ e $(2;\,4)$, e dalla retta $y = c + mx$. Le tre equazioni sono
# $A\mathbf{x} = \mathbf{b}$, con la colonna degli 1 e quella delle $x$ in $A$. I due ranghi dicono che il sistema è impossibile
# (il rango di $[A \mid \mathbf{b}]$ è più alto di quello di $A$): i punti non sono allineati.

# %%
A3 = np.array([[1, 0], [1, 1], [1, 2]], dtype=float)
b3 = np.array([1, 3, 4], dtype=float)

print("rango di A:", np.linalg.matrix_rank(A3), "- rango di [A | b]:", np.linalg.matrix_rank(np.column_stack([A3, b3])))

# %% [markdown]
# Le **equazioni normali** $A^TA\hat{\mathbf{x}} = A^T\mathbf{b}$ sono un sistema quadrato $2 \times 2$: si risolvono con `np.linalg.solve`
# (mai con l'inversa: stessa matematica, più errori). `Fraction(...).limit_denominator(100)` rimette in frazione il numero in virgola mobile.

# %%
x_hat3 = np.linalg.solve(A3.T @ A3, A3.T @ b3)
r3 = b3 - A3 @ x_hat3

print("x_hat =", [str(Fraction(v).limit_denominator(100)) for v in x_hat3], " (nel modulo: 7/6 e 3/2)")
print("residuo =", [str(Fraction(v).limit_denominator(100)) for v in r3])
print("A^T r ≈ 0:", bool(np.allclose(A3.T @ r3, 0)), "- somma dei quadrati dei residui:", str(Fraction(float(r3 @ r3)).limit_denominator(100)))

plt.scatter(A3[:, 1], b3, color="tab:blue", zorder=3)
plt.plot([0, 2], [x_hat3[0], x_hat3[0] + 2 * x_hat3[1]], color="black")
plt.vlines(A3[:, 1], b3 - r3, b3, colors="tab:orange", linestyles="dashed")
plt.xlabel("x")
plt.ylabel("y")
plt.title("La retta dei minimi quadrati e i residui (in verticale)")
plt.show()

# %% [markdown]
# ## I dati veri
#
# Ogni riga è un giorno. Il sistema è $X\boldsymbol{\beta} = \mathbf{y}$: $\mathbf{y}$ sono i noleggi, $X$ ha la colonna degli 1 e quella della `temperatura`,
# e $\boldsymbol{\beta} = (c;\,m)$ dà la retta $\hat{y} = c + m\,x$.

# %%
plt.scatter(dati["temperatura"], dati["noleggi"], s=8, alpha=0.5)
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.show()

# %% [markdown]
# ## Tocca a te 1: la matrice dei dati
#
# Costruisci `X`, la matrice $730 \times 2$ con la colonna degli 1 e la colonna della temperatura, e `y`, il vettore dei noleggi
# (due array NumPy). Per mettere due colonne affiancate c'è `np.column_stack([a, b])`, e `np.ones(n)` dà una colonna di 1.

# %% esercizio-1
# Tocca a te: due righe
X = None
y = None

# %%
_X = np.column_stack([np.ones(len(dati)), dati["temperatura"].to_numpy()])
_y = dati["noleggi"].to_numpy(dtype=float)

controlla("la matrice dei dati", lambda: X.shape == (len(dati), 2) and np.allclose(X, _X) and np.allclose(y, _y),
          "X = np.column_stack([np.ones(len(dati)), dati['temperatura']]); y = dati['noleggi'].to_numpy()")

# %% [markdown]
# ## Tocca a te 2: le equazioni normali
#
# Calcola `XtX` ($X^TX$, una matrice $2 \times 2$), `Xty` ($X^T\mathbf{y}$, due numeri) e `beta`, la soluzione del sistema $X^TX\boldsymbol{\beta} = X^T\mathbf{y}$.
# La trasposta è `X.T`, il prodotto è `@`, il sistema si risolve con `np.linalg.solve`.

# %% esercizio-2
# Tocca a te: tre righe
XtX = None
Xty = None
beta = None

# %%
_beta = np.linalg.lstsq(_X, _y, rcond=None)[0]

controlla("le equazioni normali", lambda: np.allclose(XtX, _X.T @ _X) and np.allclose(Xty, _X.T @ _y) and np.allclose(beta, _beta),
          "XtX = X.T @ X; Xty = X.T @ y; beta = np.linalg.solve(XtX, Xty)")

# %% [markdown]
# La retta sui dati: la pendenza è l'ultimo numero di `beta`.

# %%
if beta is not None:
    print(f"intercetta {beta[0]:.1f}, pendenza {beta[1]:.1f}: circa {beta[1]:.0f} noleggi in più per ogni grado")
    gradi = np.array([dati["temperatura"].min(), dati["temperatura"].max()])
    plt.scatter(dati["temperatura"], dati["noleggi"], s=8, alpha=0.4)
    plt.plot(gradi, beta[0] + beta[1] * gradi, color="black")
    plt.xlabel("temperatura (°C)")
    plt.ylabel("noleggi")
    plt.show()

# %% [markdown]
# ## Tocca a te 3: il residuo è perpendicolare alle colonne
#
# Il cuore del modulo: il residuo $\mathbf{r} = \mathbf{y} - X\boldsymbol{\beta}$ deve essere ortogonale a ogni colonna di $X$, cioè $X^T\mathbf{r} = \mathbf{0}$.
# Calcola `residuo` (730 numeri) e `perpendicolare`, cioè $X^T\mathbf{r}$: due numeri che devono essere zero, a meno degli errori di arrotondamento.

# %% esercizio-3
# Tocca a te: due righe
residuo = None
perpendicolare = None

# %%
controlla("il residuo è perpendicolare", lambda: np.allclose(residuo, _y - _X @ _beta) and np.allclose(perpendicolare, 0, atol=1e-6),
          "residuo = y - X @ beta; perpendicolare = X.T @ residuo")

# %% [markdown]
# Due conseguenze. La prima colonna di $X$ è fatta di 1, e il prodotto scalare con una colonna di 1 è la somma: **i residui sommano a zero**.
# La somma dei quadrati dei residui è il numero che la retta dei minimi quadrati rende il più piccolo possibile.

# %%
if residuo is not None:
    print(f"somma dei residui: {abs(residuo.sum()):.6f}")
    print(f"somma dei quadrati dei residui: {residuo @ residuo:.0f}")

# %% [markdown]
# ## Tocca a te 4: una funzione per ogni problema
#
# Metti insieme i passi in una funzione `minimi_quadrati(X, y)` che restituisce il vettore $\hat{\boldsymbol{\beta}}$ delle equazioni normali.
# Deve funzionare con **qualunque** numero di colonne e di righe: la proverai con la pioggia al posto della temperatura e con più colonne insieme.

# %% esercizio-4
# Tocca a te: la funzione
minimi_quadrati = None

# %%
def _prova_funzione():
    rng = np.random.default_rng(0)
    pioggia = dati["pioggia"].to_numpy()
    vento = dati["vento"].to_numpy()
    casi = [
        (_X, _y),
        (np.column_stack([np.ones(len(dati)), pioggia]), _y),
        (np.column_stack([_X, pioggia, vento]), _y),
        (rng.normal(size=(30, 3)), rng.normal(size=30)),
        (rng.normal(size=(8, 5)), rng.normal(size=8)),
    ]
    return all(np.allclose(minimi_quadrati(M, v), np.linalg.lstsq(M, v, rcond=None)[0]) for M, v in casi)


controlla("minimi_quadrati su problemi di ogni misura", _prova_funzione,
          "def minimi_quadrati(X, y): return np.linalg.solve(X.T @ X, X.T @ y)")

# %% [markdown]
# Con la funzione si prova subito un'altra colonna: la pioggia da sola, e poi tutte insieme (temperatura, pioggia e vento).

# %%
if minimi_quadrati is not None:
    pioggia = dati["pioggia"].to_numpy()
    vento = dati["vento"].to_numpy()
    b_pioggia = minimi_quadrati(np.column_stack([np.ones(len(dati)), pioggia]), _y)
    b_tutte = minimi_quadrati(np.column_stack([_X, pioggia, vento]), _y)
    print(f"con la sola pioggia: {b_pioggia[1]:.1f} noleggi per ogni mm di pioggia")
    print("con temperatura, pioggia e vento:", np.round(b_tutte, 1), "(intercetta, °C, mm, km/h)")

# %% [markdown]
# ## Tocca a te 5: con QR
#
# Le equazioni normali richiedono $X^TX$, che peggiora i conti con i numeri veri. Con la fattorizzazione QR si scrive $X = QR$
# e le equazioni normali diventano $R\hat{\boldsymbol{\beta}} = Q^T\mathbf{y}$, un sistema triangolare. `np.linalg.qr(X)` restituisce `Q` e `R`
# (nella forma "ridotta": `Q` è $730 \times 2$). Scrivi `Q`, `R` e `beta_qr`, e controlla che sia lo stesso di prima.

# %% esercizio-5
# Tocca a te: due righe
Q = None
R = None
beta_qr = None

# %%
controlla("minimi quadrati con QR", lambda: np.allclose(Q @ R, _X) and np.allclose(Q.T @ Q, np.eye(2)) and np.allclose(beta_qr, _beta),
          "Q, R = np.linalg.qr(X); beta_qr = np.linalg.solve(R, Q.T @ y)")

# %% [markdown]
# ## Tocca a te 6: l'errore tipico, due unità insieme
#
# Aggiungi a `X` la temperatura **anche in gradi Fahrenheit**, $F = \tfrac95 C + 32$: tre colonne (gli 1, i gradi Celsius, i gradi Fahrenheit).
# La terza colonna è una combinazione delle prime due, quindi le colonne sono **dipendenti** e $X^TX$ non è invertibile.
# Scrivi `X_F` (la matrice $730 \times 3$), `rango_F` (il rango di `X_F`, con `np.linalg.matrix_rank`) e `condizione_F`, il numero di condizionamento
# di $X_F^TX_F$ (`np.linalg.cond`): un numero enorme vuol dire che la matrice è "quasi singolare".

# %% esercizio-6
# Tocca a te: tre righe
X_F = None
rango_F = None
condizione_F = None

# %%
controlla("le colonne sono dipendenti", lambda: X_F.shape == (len(dati), 3) and np.allclose(X_F[:, 2], 9 / 5 * dati["temperatura"] + 32) and rango_F == 2,
          "X_F = np.column_stack([X, 9 / 5 * dati['temperatura'] + 32]); rango_F = np.linalg.matrix_rank(X_F)")
controlla("la matrice è quasi singolare", lambda: condizione_F > 1e12,
          "condizione_F = np.linalg.cond(X_F.T @ X_F): con colonne dipendenti viene un numero enorme (confrontalo con quello di X.T @ X)")

# %% [markdown]
# Ora risolvi le equazioni normali con `solve`, e poi con `lstsq`, che gestisce anche le colonne dipendenti. **Guarda che cosa succede**: una matrice
# singolare sulla carta può non esserlo per il computer, che arrotonda. Il codice stampa quello che succede sul tuo, qualunque cosa sia.

# %%
if X_F is not None:
    print("condizione di X.T @ X   :", f"{np.linalg.cond(_X.T @ _X):.1e}")
    print("condizione di X_F.T@X_F :", f"{np.linalg.cond(X_F.T @ X_F):.1e}")
    try:
        b_solve = np.linalg.solve(X_F.T @ X_F, X_F.T @ _y)
        print("solve non si è fermata e ha dato:", np.round(b_solve, 2))
    except np.linalg.LinAlgError as errore_numpy:
        b_solve = None
        print("solve si è fermata con un errore:", errore_numpy)
    b_lstsq = np.linalg.lstsq(X_F, _y, rcond=None)[0]
    print("lstsq ha dato:", np.round(b_lstsq, 2))
    print("le previsioni di lstsq sono uguali a quelle della retta di prima:", bool(np.allclose(X_F @ b_lstsq, _X @ _beta)))

# %% [markdown]
# Qualunque cosa abbia fatto `solve` sul tuo computer, **non fidarti** di quei tre numeri: la temperatura in gradi Celsius e in gradi Fahrenheit portano la stessa
# informazione, e ci sono infinite terne che danno la stessa retta (modulo 16: infinite soluzioni delle equazioni normali, una sola proiezione).
# `lstsq` sceglie la terna più corta, e le previsioni restano quelle giuste. Il rimedio vero è non mettere nella matrice due colonne che dicono la stessa cosa.
#
# ## Il confronto con scikit-learn
#
# `LinearRegression` fa lo stesso lavoro (con la colonna degli 1 gestita a parte, `fit_intercept=True`): stessi coefficienti.

# %%
from sklearn.linear_model import LinearRegression

modello = LinearRegression().fit(dati[["temperatura"]], dati["noleggi"])
print(f"scikit-learn: intercetta {modello.intercept_:.4f}, pendenza {modello.coef_[0]:.4f}")
if beta is not None:
    print(f"le tue equazioni normali: intercetta {beta[0]:.4f}, pendenza {beta[1]:.4f}")

# %% [markdown]
# Nel corso *Machine Learning da capo* (modulo 4) la stessa retta si trova con la funzione di costo e con scikit-learn: qui hai visto che cosa c'è dentro.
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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("algebra-lineare/16-minimi-quadrati.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Sostituisci la temperatura con la temperatura **meno la sua media** (centrata): che forma ha adesso $X^TX$? Le due colonne sono diventate ortogonali, e le equazioni normali si separano, come nell'esercizio con le $x$ uguali a $-1, 0, 1$ del modulo.
# - Aggiungi a `X` la colonna `festivo` e confronta la pendenza della temperatura con quella di prima: perché cambia?
# - Il modulo 17 (SVD e PCA) usa $X^TX$ da un altro punto di vista: i suoi autovalori danno i valori singolari, e la SVD risolve i minimi quadrati anche con colonne quasi dipendenti.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# X = np.column_stack([np.ones(len(dati)), dati["temperatura"].to_numpy()])
# y = dati["noleggi"].to_numpy(dtype=float)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# XtX = X.T @ X
# Xty = X.T @ y
# beta = np.linalg.solve(XtX, Xty)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# residuo = y - X @ beta
# perpendicolare = X.T @ residuo
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def minimi_quadrati(X, y):
#     return np.linalg.solve(X.T @ X, X.T @ y)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# Q, R = np.linalg.qr(X)
# beta_qr = np.linalg.solve(R, Q.T @ y)
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# X_F = np.column_stack([X, 9 / 5 * dati["temperatura"] + 32])
# rango_F = np.linalg.matrix_rank(X_F)
# condizione_F = np.linalg.cond(X_F.T @ X_F)
# ```

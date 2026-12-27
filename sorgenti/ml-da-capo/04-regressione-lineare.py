# %% [markdown]
# # 4 · Regressione lineare
#
# Notebook del modulo 4 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/regressione-lineare).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("dati/noleggi.csv")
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


print(f"{len(dati)} giorni, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati
#
# Ogni riga è un giorno. La colonna da prevedere è `noleggi`; per cominciare usiamo una feature sola, la `temperatura`.

# %%
print(dati.head())

plt.scatter(dati["temperatura"], dati["noleggi"], s=8, alpha=0.5)
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.show()

# %% [markdown]
# ## Tocca a te 1: il costo di una retta
#
# Prendi la retta $\hat{y} = 100 + 20\,x$, con $x$ la temperatura. Calcola il suo **MSE** su tutti i giorni:
# la media dei residui al quadrato. Usa NumPy, senza cicli `for`.
#
# Scrivi il risultato nella variabile `mse_prova`.

# %% esercizio-1
x = dati["temperatura"].to_numpy()
y = dati["noleggi"].to_numpy()

# Tocca a te: previsioni della retta, residui, media dei quadrati
mse_prova = None

# %%
controlla("MSE della retta 100 + 20x", lambda: np.isclose(mse_prova, np.mean((y - (100 + 20 * x)) ** 2)),
          "previsioni = 100 + 20 * x, residui = y - previsioni, poi la media dei residui al quadrato.")

# %% [markdown]
# ## Tocca a te 2: l'equazione normale
#
# Costruisci la matrice `Xb`: una colonna di 1 e poi la colonna della temperatura. Poi trova i parametri
# con l'equazione normale, $\theta = (X^\top X)^{-1} X^\top y$.
#
# Un consiglio pratico: invece di invertire la matrice, risolvi il sistema $X^\top X\,\theta = X^\top y$
# con `np.linalg.solve`. Il risultato è lo stesso, ma è più preciso.
#
# Scrivi i due parametri nel vettore `theta` ($\theta_0$ e poi $\theta_1$).

# %% esercizio-2
# Tocca a te: Xb con la colonna di 1, poi theta
Xb = None
theta = None

# %%
controlla("equazione normale", lambda: np.allclose(theta, np.polyfit(x, y, 1)[::-1]),
          "Xb = np.column_stack([np.ones(len(x)), x]); theta = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)")

# %% [markdown]
# Se il controllo è giusto, $\theta_1$ dice quanti noleggi in più ci sono per ogni grado in più. Disegna la retta sopra i punti:

# %%
if theta is not None:
    griglia = np.linspace(x.min(), x.max(), 2)
    plt.scatter(x, y, s=8, alpha=0.5)
    plt.plot(griglia, theta[0] + theta[1] * griglia, color="C1", linewidth=2)
    plt.xlabel("temperatura (°C)")
    plt.ylabel("noleggi")
    plt.show()
    print(f"θ₀ = {theta[0]:.1f}, θ₁ = {theta[1]:.2f}")

# %% [markdown]
# ## Tocca a te 3: la stessa retta con scikit-learn
#
# Addestra un `LinearRegression` sulla sola temperatura e controlla che trovi gli stessi parametri.
# Attenzione: scikit-learn vuole una **tabella** di feature anche quando la feature è una sola,
# quindi `dati[["temperatura"]]`, con due parentesi.
#
# Chiama il modello `modello_uno` e scrivi il suo RMSE (sugli stessi dati) in `rmse_uno`.

# %% esercizio-3
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

# Tocca a te
modello_uno = None
rmse_uno = None

# %%
controlla("scikit-learn dà la stessa retta",
          lambda: np.allclose([modello_uno.intercept_, modello_uno.coef_[0]], np.polyfit(x, y, 1)[::-1]),
          "modello_uno = LinearRegression().fit(dati[['temperatura']], y)")
controlla("RMSE della retta", lambda: np.isclose(rmse_uno, np.sqrt(np.mean((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2))),
          "rmse_uno = root_mean_squared_error(y, modello_uno.predict(dati[['temperatura']]))")

# %% [markdown]
# ## Tocca a te 4: più feature
#
# Aggiungi `pioggia`, `vento` e `festivo`. Addestra `modello_quattro` su queste quattro colonne e calcola `rmse_quattro`.
# L'errore deve scendere rispetto alla retta: di quanto?

# %% esercizio-4
FEATURE = ["temperatura", "pioggia", "vento", "festivo"]

# Tocca a te
modello_quattro = None
rmse_quattro = None

# %%
def _rmse_quattro_vero():
    X4 = np.column_stack([np.ones(len(y)), dati[FEATURE].to_numpy()])
    t = np.linalg.lstsq(X4, y, rcond=None)[0]
    return np.sqrt(np.mean((y - X4 @ t) ** 2))


controlla("modello con quattro feature", lambda: len(modello_quattro.coef_) == 4 and np.isclose(rmse_quattro, _rmse_quattro_vero()),
          "modello_quattro = LinearRegression().fit(dati[FEATURE], y), poi l'RMSE come prima.")
if isinstance(rmse_uno, float) and isinstance(rmse_quattro, float):
    print(f"RMSE con la temperatura: {rmse_uno:.0f} · con quattro feature: {rmse_quattro:.0f}")

# %% [markdown]
# ## Tocca a te 5: una previsione
#
# Domani: 20 °C, niente pioggia, vento a 10 km/h, giorno feriale. Quanti noleggi prevede `modello_quattro`?
# Costruisci una tabella di una riga con le stesse colonne di `FEATURE` e scrivi il numero in `previsione`.

# %% esercizio-5
# Tocca a te
previsione = None

# %%
_domani = {"temperatura": 20, "pioggia": 0, "vento": 10, "festivo": 0}
controlla("previsione per domani",
          lambda: np.isclose(previsione, modello_quattro.intercept_ + sum(c * _domani[f] for c, f in zip(modello_quattro.coef_, FEATURE))),
          "pd.DataFrame([{'temperatura': 20, 'pioggia': 0, 'vento': 10, 'festivo': 0}]) e poi modello_quattro.predict(...)[0]")

# %% [markdown]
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


ATTESI = 6
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/04-regressione-lineare.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Prova la retta sui soli giorni del 2025 e poi sui soli giorni del 2026: i parametri cambiano? Che cosa è successo al servizio?
# - Guarda i residui di `modello_quattro` in funzione della temperatura (`plt.scatter(x, residui)`): sembrano sparsi a caso o c'è una curva? Il modulo 6 riparte da qui.
# - Togli `festivo` e rimetti `giorno_settimana` con `pd.get_dummies`: l'errore cambia?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# x = dati["temperatura"].to_numpy()
# y = dati["noleggi"].to_numpy()
#
# previsti = 100 + 20 * x
# mse_prova = np.mean((y - previsti) ** 2)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# Xb = np.column_stack([np.ones(len(x)), x])
# theta = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import root_mean_squared_error
#
# modello_uno = LinearRegression().fit(dati[["temperatura"]], y)
# rmse_uno = root_mean_squared_error(y, modello_uno.predict(dati[["temperatura"]]))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# FEATURE = ["temperatura", "pioggia", "vento", "festivo"]
#
# modello_quattro = LinearRegression().fit(dati[FEATURE], y)
# rmse_quattro = root_mean_squared_error(y, modello_quattro.predict(dati[FEATURE]))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# domani = pd.DataFrame([{"temperatura": 20, "pioggia": 0, "vento": 10, "festivo": 0}])
# previsione = modello_quattro.predict(domani)[0]
# ```

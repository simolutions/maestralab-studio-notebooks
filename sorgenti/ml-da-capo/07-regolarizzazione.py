# %% [markdown]
# # 7 · Regolarizzazione
#
# Notebook del modulo 7 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/regolarizzazione).
#
# Usa i dati di *Borgofranco in bici*, ma con pochissimi giorni di training, come se avessi solo pochi giorni di storia:
# un polinomio di grado 8 è troppo flessibile, e **Ridge** e **Lasso** servono a tenerlo a bada.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata attesa: 30-40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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
# ## Pochi giorni, un polinomio grande
#
# Teniamo solo **30 giorni** a caso per addestrare. Tutti gli altri servono da **validazione**: il modello non li vede mai
# durante l'addestramento, e ci dicono come se la cava su giorni nuovi.

# %%
training = dati.sample(30, random_state=0)
validazione = dati.drop(training.index)

x_tr, y_tr = training[["temperatura"]], training["noleggi"]
x_va, y_va = validazione[["temperatura"]], validazione["noleggi"]
m = len(training)
print(f"{m} giorni di training, {len(validazione)} di validazione")

plt.scatter(x_va, y_va, s=6, alpha=0.2, label="validazione")
plt.scatter(x_tr, y_tr, s=30, color="C1", label="training")
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.legend()
plt.show()

# %% [markdown]
# ## Il polinomio senza freni
#
# Un polinomio di grado 8 sulla temperatura è una regressione lineare su otto feature: $x, x^2, \dots, x^8$.
# La funzione `polinomio` le costruisce, le **standardizza** (le potenze hanno scale molto diverse, e la penalità le
# tratterebbe in modo ingiusto) e poi applica il modello che le passi. Prima i minimi quadrati, senza penalità.

# %%
def polinomio(modello, grado=8):
    """Pipeline: potenze della temperatura, standardizzazione, poi il modello."""
    return make_pipeline(PolynomialFeatures(grado, include_bias=False), StandardScaler(), modello)


def errori(modello):
    """RMSE sul training e sulla validazione."""
    return (root_mean_squared_error(y_tr, modello.predict(x_tr)),
            root_mean_squared_error(y_va, modello.predict(x_va)))


senza_penalita = polinomio(LinearRegression()).fit(x_tr, y_tr)
e_tr, e_va = errori(senza_penalita)
print(f"Senza penalità: RMSE training {e_tr:.0f}, validazione {e_va:.0f}")

griglia = pd.DataFrame({"temperatura": np.linspace(dati["temperatura"].min(), dati["temperatura"].max(), 200)})
plt.scatter(x_tr, y_tr, s=30, color="C1")
plt.plot(griglia, senza_penalita.predict(griglia), color="C0")
plt.ylim(0, 700)
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.show()

# %% [markdown]
# Sul training l'errore è piccolo, sui giorni nuovi è enorme: la curva passa dai punti e fuori da quelli inventa.
#
# ## Ridge con diversi α
#
# `Ridge(alpha=...)` aggiunge la penalità sui quadrati dei pesi. Attenzione alla convenzione: nel modulo
# l'errore ha il fattore $\frac{1}{2m}$, mentre il `Ridge` di scikit-learn no, quindi il suo `alpha` vale
# $m$ volte il nostro $\alpha$. Qui scriviamo `alpha=m * a` per parlare la lingua del modulo.

# %%
ALFA_RIDGE = [0.001, 0.01, 0.1, 1, 10]

e_ridge = []
for a in ALFA_RIDGE:
    ridge = polinomio(Ridge(alpha=m * a)).fit(x_tr, y_tr)
    e_ridge.append(errori(ridge))
    print(f"α = {a:<6} RMSE training {e_ridge[-1][0]:6.0f}   validazione {e_ridge[-1][1]:6.0f}")

plt.plot(ALFA_RIDGE, [e[0] for e in e_ridge], "o-", label="training")
plt.plot(ALFA_RIDGE, [e[1] for e in e_ridge], "s-", label="validazione")
plt.xscale("log")
plt.xlabel("α (scala logaritmica)")
plt.ylabel("RMSE (noleggi)")
plt.legend()
plt.show()

# %% [markdown]
# Il training peggiora a ogni aumento di $\alpha$ (il modello è più rigido), la validazione migliora tantissimo e poi,
# se $\alpha$ cresce troppo, risale. Ora il conto a mano, partendo dal caso più piccolo possibile.

# %% [markdown]
# ## Tocca a te 1: Ridge con una feature
#
# Cinque giorni: temperatura $x$ = 0, 1, 2, 3, 4 e noleggi $y$ = 1, 3, 2, 5, 6 (in centinaia). Con una feature sola,
# Ridge ha la formula $\theta_1 = \frac{c_{xy}}{c_{xx} + \alpha}$, dove $c_{xy}$ è la **media** dei prodotti degli scarti
# di $x$ e $y$ dalle loro medie, e $c_{xx}$ la media dei quadrati degli scarti di $x$.
#
# Calcola `cxy`, `cxx` e scrivi in `pendenza_ridge` la pendenza con $\alpha = 0{,}5$.

# %% esercizio-1
x5 = np.array([0, 1, 2, 3, 4])
y5 = np.array([1, 3, 2, 5, 6])

# Tocca a te: gli scarti dalle medie, cxy, cxx, poi la pendenza
pendenza_ridge = None

# %%
controlla("pendenza di Ridge a mano",
          lambda: np.isclose(pendenza_ridge, Ridge(alpha=5 * 0.5).fit(x5.reshape(-1, 1), y5).coef_[0]),
          "scarti_x = x5 - x5.mean(), idem per y5; cxy = np.mean(scarti_x * scarti_y); cxx = np.mean(scarti_x ** 2); poi cxy / (cxx + 0.5).")

# %% [markdown]
# ## Tocca a te 2: la soglia morbida del Lasso
#
# Con la stessa feature il Lasso ha $\theta_1 = \frac{S(c_{xy}, \alpha)}{c_{xx}}$, dove la **soglia morbida** vale
# $S(z, \alpha) = z - \alpha$ se $z > \alpha$, e $0$ altrimenti (qui $c_{xy}$ è positivo).
#
# Usa `cxy` e `cxx` di prima. Scrivi in `pendenza_lasso` la pendenza con $\alpha = 1$ e in `pendenza_lasso_alta`
# quella con $\alpha = 3$: che cosa ti aspetti?

# %% esercizio-2
# Tocca a te
pendenza_lasso = None
pendenza_lasso_alta = None

# %%
controlla("pendenza del Lasso con α = 1",
          lambda: np.isclose(pendenza_lasso, Lasso(alpha=1).fit(x5.reshape(-1, 1), y5).coef_[0]),
          "soglia = max(cxy - 1, 0); pendenza_lasso = soglia / cxx")
controlla("il Lasso azzera la pendenza con α = 3",
          lambda: pendenza_lasso_alta == 0 and Lasso(alpha=3).fit(x5.reshape(-1, 1), y5).coef_[0] == 0,
          "con alfa = 3 la soglia max(cxy - 3, 0) vale 0: la pendenza è esattamente zero.")

# %% [markdown]
# ## Tocca a te 3: Ridge con la matrice
#
# Con più feature Ridge ha la soluzione in una riga: $\theta = (Z^\top Z + m\alpha I)^{-1} Z^\top y$, con le colonne di $Z$
# **centrate** (qui lo sono: le ha standardizzate `StandardScaler`) e $y$ centrato sulla sua media.
# Il termine noto è la media di $y$ e non si penalizza.
#
# Parti da `Z_tr` e `Z_va`, le potenze standardizzate dei giorni di training e di validazione. Con $\alpha = 0{,}1$ calcola
# `theta_mano` (gli otto pesi, con `np.linalg.solve`) e `rmse_mano`, l'RMSE sulla validazione di
# `media_y + Z_va @ theta_mano`.

# %%
prep = make_pipeline(PolynomialFeatures(8, include_bias=False), StandardScaler()).fit(x_tr)
Z_tr = prep.transform(x_tr)
Z_va = prep.transform(x_va)
print(Z_tr.shape, "medie delle colonne:", Z_tr.mean(axis=0).round(6))

# %% esercizio-3
ALFA_UNO = 0.1

# Tocca a te: media_y, la matrice Z'Z + m·α·I, theta_mano, le previsioni sulla validazione
theta_mano = None
rmse_mano = None

# %%
_ridge_vero = polinomio(Ridge(alpha=m * 0.1)).fit(x_tr, y_tr)
controlla("pesi di Ridge a mano", lambda: np.allclose(theta_mano, _ridge_vero[-1].coef_),
          "A = Z_tr.T @ Z_tr + m * ALFA_UNO * np.eye(8); theta_mano = np.linalg.solve(A, Z_tr.T @ (y_tr.to_numpy() - media_y))")
controlla("errore di validazione di Ridge a mano", lambda: np.isclose(rmse_mano, errori(_ridge_vero)[1]),
          "previsti = media_y + Z_va @ theta_mano, poi la radice della media dei quadrati di y_va - previsti.")

# %% [markdown]
# ## Tocca a te 4: i pesi che il Lasso azzera
#
# Ridge rimpicciolisce i pesi, il Lasso ne porta alcuni a zero. Per ognuno di questi $\alpha$ addestra
# `polinomio(Lasso(alpha=a, max_iter=200000))` e conta quanti degli otto pesi sono diversi da zero
# (l'ultimo passo della pipeline, `modello[-1].coef_`). Scrivi i quattro conteggi, uno per $\alpha$, nella lista `non_nulli`.

# %% esercizio-4
ALFA_LASSO = [0.01, 0.1, 1, 10]

# Tocca a te
non_nulli = None

# %%
def _non_nulli_veri():
    conti = []
    for a in ALFA_LASSO:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modello = polinomio(ElasticNet(alpha=a, l1_ratio=1.0, max_iter=200000)).fit(x_tr, y_tr)
        conti.append(int(np.sum(modello[-1].coef_ != 0)))
    return conti


controlla("pesi non nulli del Lasso", lambda: list(non_nulli) == _non_nulli_veri(),
          "per ogni a: lasso = polinomio(Lasso(alpha=a, max_iter=200000)).fit(x_tr, y_tr), poi np.sum(lasso[-1].coef_ != 0).")
if non_nulli is not None:
    print(dict(zip(ALFA_LASSO, non_nulli)))

# %% [markdown]
# ## Tocca a te 5: scegliere α
#
# Per ogni $\alpha$ di `ALFA_RIDGE` addestra `polinomio(Ridge(alpha=m * a))` sul training e misura l'RMSE sulla
# **validazione**. Scrivi in `alfa_migliore` il valore con l'errore più basso e in `rmse_migliore` quell'errore.
# Il test set, quello che si guarda una volta sola, qui non c'è: non serve a scegliere.

# %% esercizio-5
# Tocca a te
alfa_migliore = None
rmse_migliore = None

# %%
def _errori_veri():
    yc = y_tr.to_numpy() - y_tr.mean()
    errori_veri = {}
    for a in ALFA_RIDGE:
        theta = np.linalg.solve(Z_tr.T @ Z_tr + m * a * np.eye(Z_tr.shape[1]), Z_tr.T @ yc)
        previsti = y_tr.mean() + Z_va @ theta
        errori_veri[a] = np.sqrt(np.mean((y_va.to_numpy() - previsti) ** 2))
    return errori_veri


_veri = _errori_veri()
controlla("α scelto sulla validazione", lambda: alfa_migliore == min(_veri, key=_veri.get),
          "metti gli errori in un dizionario {a: rmse} e prendi la chiave con il valore minimo: min(errori, key=errori.get).")
controlla("errore di validazione con l'α scelto", lambda: np.isclose(rmse_migliore, min(_veri.values())),
          "rmse_migliore = errori[alfa_migliore]")

# %% [markdown]
# Se i controlli sono giusti, ecco il modello con l'$\alpha$ scelto, accanto a quello senza penalità:

# %%
if alfa_migliore is not None:
    scelto = polinomio(Ridge(alpha=m * alfa_migliore)).fit(x_tr, y_tr)
    plt.scatter(x_tr, y_tr, s=30, color="C1")
    plt.plot(griglia, senza_penalita.predict(griglia), color="C0", alpha=0.4, label="senza penalità")
    plt.plot(griglia, scelto.predict(griglia), color="C2", linewidth=2, label=f"Ridge, α = {alfa_migliore}")
    plt.ylim(0, 700)
    plt.xlabel("temperatura (°C)")
    plt.ylabel("noleggi")
    plt.legend()
    plt.show()

# %% [markdown]
# ## Senza scalare
#
# Un ultimo confronto, per vedere che cosa succede se le potenze **non** si standardizzano. Per ogni $\alpha$
# (in scala logaritmica, nella convenzione di scikit-learn) teniamo l'errore di validazione più basso.

# %%
def migliore_errore(con_scaling):
    miglior_errore = np.inf
    for esponente in range(-6, 9):
        passi = [PolynomialFeatures(8, include_bias=False)]
        if con_scaling:
            passi.append(StandardScaler())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modello = make_pipeline(*passi, Ridge(alpha=10.0 ** esponente)).fit(x_tr, y_tr)
            miglior_errore = min(miglior_errore, errori(modello)[1])
    return miglior_errore


print(f"Il meglio con le potenze non scalate: {migliore_errore(False):.0f}")
print(f"Il meglio con le potenze scalate:     {migliore_errore(True):.0f}")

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


ATTESI = 8
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/07-regolarizzazione.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Prova `RidgeCV(alphas=...)` e `LassoCV`: scelgono $\alpha$ con la validazione incrociata, invece che con una sola validazione. Danno lo stesso $\alpha$ che hai trovato?
# - Prova `ElasticNet(alpha=..., l1_ratio=0.5)` sullo stesso polinomio: quanti pesi azzera rispetto al Lasso?
# - La stessa penalità vale anche per classificare. Nel modulo 8 la `LogisticRegression` ha un parametro `C`, l'inverso della forza: prova `C=0.01` e `C=100` su `abbonati.csv` e guarda come cambiano i pesi.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# x5 = np.array([0, 1, 2, 3, 4])
# y5 = np.array([1, 3, 2, 5, 6])
#
# scarti_x = x5 - x5.mean()
# scarti_y = y5 - y5.mean()
# cxy = np.mean(scarti_x * scarti_y)
# cxx = np.mean(scarti_x ** 2)
# pendenza_ridge = cxy / (cxx + 0.5)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def soglia_morbida(z, alfa):
#     return max(z - alfa, 0)
#
#
# pendenza_lasso = soglia_morbida(cxy, 1) / cxx
# pendenza_lasso_alta = soglia_morbida(cxy, 3) / cxx
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# ALFA_UNO = 0.1
#
# media_y = y_tr.mean()
# A = Z_tr.T @ Z_tr + m * ALFA_UNO * np.eye(Z_tr.shape[1])
# theta_mano = np.linalg.solve(A, Z_tr.T @ (y_tr.to_numpy() - media_y))
#
# previsti = media_y + Z_va @ theta_mano
# rmse_mano = np.sqrt(np.mean((y_va.to_numpy() - previsti) ** 2))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# ALFA_LASSO = [0.01, 0.1, 1, 10]
#
# non_nulli = []
# for a in ALFA_LASSO:
#     lasso = polinomio(Lasso(alpha=a, max_iter=200000)).fit(x_tr, y_tr)
#     non_nulli.append(int(np.sum(lasso[-1].coef_ != 0)))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# errori_alfa = {}
# for a in ALFA_RIDGE:
#     ridge = polinomio(Ridge(alpha=m * a)).fit(x_tr, y_tr)
#     errori_alfa[a] = errori(ridge)[1]
#
# alfa_migliore = min(errori_alfa, key=errori_alfa.get)
# rmse_migliore = errori_alfa[alfa_migliore]
# ```

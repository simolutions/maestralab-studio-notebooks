# %% [markdown]
# # 5 · Discesa del gradiente
#
# Notebook del modulo 5 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/discesa-gradiente).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo. La domanda è:
# **come si trova il minimo del costo senza una formula?** Scrivi tu la discesa del gradiente, passo per passo,
# e poi la metti alla prova con un passo troppo lungo, uno troppo corto e una valle stretta.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 30 minuti.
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
# ## I dati e il costo
#
# Prevediamo `noleggi` dalla `temperatura`, con la retta $\hat{y} = \theta_0 + \theta_1 x$. Per la discesa **standardizziamo**
# la temperatura (media 0, deviazione 1): più sotto vedrai perché, e che cosa succede se non lo fai.
#
# La matrice `Xb` ha una colonna di 1 (per $\theta_0$) e la temperatura standardizzata `z`.

# %%
x = dati["temperatura"].to_numpy()
y = dati["noleggi"].to_numpy()

media, deviazione = x.mean(), x.std()
z = (x - media) / deviazione
Xb = np.column_stack([np.ones(len(z)), z])
print(f"temperatura: media {media:.1f} °C, deviazione {deviazione:.1f} °C")


def costo(theta):
    """MSE della retta con parametri theta = [θ₀, θ₁]."""
    return np.mean((Xb @ theta - y) ** 2)


# il minimo, calcolato con la formula del modulo 4: serve solo da riferimento
theta_minimo = np.linalg.lstsq(Xb, y, rcond=None)[0]
costo_minimo = costo(theta_minimo)
print(f"costo di partenza (θ = 0): {costo(np.zeros(2)):.0f}")
print(f"costo minimo: {costo_minimo:.0f}, con θ = {np.round(theta_minimo, 1)}")

# %% [markdown]
# ## Tocca a te 1: il gradiente dell'MSE
#
# Il gradiente dell'MSE è $\nabla J(\theta) = \frac{2}{m} X^\top (X\theta - y)$. Scrivi la funzione `gradiente(theta)`
# che, dato un vettore `theta` di due numeri, restituisce un vettore di due numeri: le due derivate parziali.
# Usa `Xb`, `y` e la lunghezza `len(y)`.

# %% esercizio-1
# Tocca a te: scrivi la funzione (il suo risultato è un vettore di due numeri)
gradiente = None

# %%
def _gradiente_numerico(theta, h=1e-4):
    """Le derivate parziali stimate spostando un parametro per volta."""
    return np.array([(costo(theta + h * e) - costo(theta - h * e)) / (2 * h) for e in np.eye(2)])


controlla("gradiente dell'MSE",
          lambda: all(np.allclose(gradiente(t), _gradiente_numerico(t), rtol=1e-3)
                      for t in [np.array([0.0, 0.0]), np.array([100.0, 20.0]), np.array([300.0, -50.0])]),
          "def gradiente(theta): return 2 / len(y) * Xb.T @ (Xb @ theta - y)")

# %% [markdown]
# Se il controllo è giusto, il gradiente in $\theta = (0, 0)$ ha due componenti **negative**: la retta prevede 0 noleggi
# e sbaglia per difetto ovunque, quindi $-\eta\nabla J$ alza i parametri. Guardalo:

# %%
if gradiente is not None:
    print("gradiente in θ = (0, 0):", np.round(gradiente(np.zeros(2)), 1))

# %% [markdown]
# ## Tocca a te 2: la discesa
#
# Scrivi la discesa del gradiente in batch, con un ciclo `for` di **50 passi** e $\eta = 0{,}3$, partendo da $\theta = (0, 0)$.
# Ad ogni passo togli $\eta$ volte il gradiente. Tieni una lista `storia_costo` con il costo alla partenza e dopo
# ogni passo (quindi **51 valori**).
#
# Scrivi il risultato nelle variabili `theta` e `storia_costo`.

# %% esercizio-2
eta = 0.3

# Tocca a te: parti da zero, ripeti 50 volte aggiornamento e registrazione del costo
theta = None
storia_costo = None

# %%
controlla("la discesa arriva al minimo", lambda: np.allclose(theta, theta_minimo, rtol=1e-3),
          "theta = theta - eta * gradiente(theta), dentro un ciclo for passo in range(50).")
controlla("la storia del costo",
          lambda: len(storia_costo) == 51 and np.isclose(storia_costo[0], costo(np.zeros(2)))
          and all(b < a for a, b in zip(storia_costo[:12], storia_costo[1:13])),
          "Parti con storia_costo = [costo(theta)] e dopo ogni aggiornamento aggiungi costo(theta): in tutto 51 valori.")

# %% [markdown]
# Il costo scende moltissimo all'inizio e poi sempre meno: guarda la curva (con la scala del costo in logaritmo, si vede fino in fondo).

# %%
if storia_costo is not None and len(storia_costo) > 1:
    plt.plot(storia_costo, marker="o", markersize=3)
    plt.axhline(costo_minimo, color="C1", linestyle="--", label="costo minimo")
    plt.yscale("log")
    plt.xlabel("passo")
    plt.ylabel("costo (MSE)")
    plt.legend()
    plt.show()

# %% [markdown]
# ## Il learning rate
#
# La funzione `costo_dopo(eta, passi)` qui sotto fa la stessa discesa e restituisce il costo dopo un certo numero di passi.
# Guarda che cosa succede con valori diversi di $\eta$, 20 passi.

# %%
def costo_dopo(eta, passi):
    """Costo dopo `passi` passi di discesa in batch da θ = 0, con la temperatura standardizzata."""
    t = np.zeros(2)
    for _ in range(passi):
        t = t - eta * 2 / len(y) * Xb.T @ (Xb @ t - y)
    return costo(t)


for e in [0.01, 0.1, 0.3, 0.5, 0.9, 1.0, 1.05]:
    print(f"η = {e:<5} costo dopo 20 passi: {costo_dopo(e, 20):.4g}")
print(f"(costo di partenza: {costo(np.zeros(2)):.0f}, minimo: {costo_minimo:.0f})")

# %% [markdown]
# Con $\eta = 1$ il costo resta uguale a quello di partenza: $\theta$ rimbalza tra due punti. Da lì in su **esplode**.
#
# ## Tocca a te 3: due learning rate
#
# Scegli a mano due valori di $\eta$ (usa `costo_dopo` per provare):
#
# - `eta_esplode`: un $\eta$ positivo con cui, dopo 20 passi, il costo è **più alto di quello di partenza**;
# - `eta_veloce`: un $\eta$ con cui, dopo **soli 5 passi**, il costo è già entro l'1% del minimo.

# %% esercizio-3
# Tocca a te: due numeri
eta_esplode = None
eta_veloce = None

# %%
# Con la temperatura standardizzata, a ogni passo la distanza da θ minimo si moltiplica per (1 − 2η):
# il costo dopo k passi è costo_minimo + |θ minimo|² · (1 − 2η)^(2k).
def _costo_teorico(eta, k):
    return costo_minimo + (theta_minimo @ theta_minimo) * (1 - 2 * eta) ** (2 * k)


controlla("un η che fa esplodere la discesa",
          lambda: eta_esplode > 0 and _costo_teorico(eta_esplode, 20) > costo(np.zeros(2)),
          "il passo scavalca il minimo e atterra più in alto quando η supera 1: prova 1.1 e guarda costo_dopo(1.1, 20).")
controlla("un η che arriva entro l'1% in 5 passi",
          lambda: eta_veloce > 0 and _costo_teorico(eta_veloce, 5) <= 1.01 * costo_minimo,
          "tra 0.3 e 0.7 ci sono valori giusti: prova con costo_dopo(eta, 5) e confronta con costo_minimo * 1.01.")

# %% [markdown]
# ## La valle stretta
#
# Che cosa succede se **non** standardizziamo? Usiamo la temperatura in gradi, `x`, nella matrice `Xb_grezzo`.
# La discesa è la stessa, ma sul costo cambia tutto: guarda che cosa fa $\eta$.

# %%
Xb_grezzo = np.column_stack([np.ones(len(x)), x])


def costo_grezzo(theta):
    return np.mean((Xb_grezzo @ theta - y) ** 2)


# la curvatura del costo lungo le due direzioni: gli autovalori di (2/m)·XᵀX
autovalori = np.linalg.eigvalsh(2 / len(y) * Xb_grezzo.T @ Xb_grezzo)
print(f"autovalori della curvatura, in gradi: {autovalori[0]:.2f} e {autovalori[1]:.0f}  (rapporto {autovalori[1] / autovalori[0]:.0f})")
autovalori_z = np.linalg.eigvalsh(2 / len(y) * Xb.T @ Xb)
print(f"autovalori della curvatura, standardizzata: {autovalori_z[0]:.2f} e {autovalori_z[1]:.2f}")
print(f"limite per η, in gradi: circa {2 / autovalori[1]:.4f}; standardizzata: {2 / autovalori_z[1]:.1f}")

# %% [markdown]
# Con la temperatura in gradi la curvatura ha due valori molto diversi: una parete ripida e un fondo piatto. $\eta$ deve restare
# sotto circa 0,004 per non esplodere, e a quel passo il fondo si percorre lentissimo.
#
# ## Tocca a te 4: quanti passi senza scaling
#
# Con la temperatura **in gradi** (`Xb_grezzo`), $\eta = 0{,}004$ e partenza $\theta = (0, 0)$, quanti passi servono perché
# il costo arrivi entro il **10%** del minimo (cioè `costo_grezzo(theta) <= 1.1 * costo_minimo`)? Scrivi la discesa con un ciclo e
# fermati al primo passo che soddisfa la condizione (al massimo 5000 passi).
#
# Scrivi il numero di passi in `passi_grezzo`.

# %% esercizio-4
eta_grezzo = 0.004

# Tocca a te: ciclo di discesa su Xb_grezzo, contando i passi
passi_grezzo = None

# %%
def _passi_vero():
    """Lo stesso conto in forma chiusa: la distanza da θ minimo si propaga con (I − 2ηH)."""
    H = Xb_grezzo.T @ Xb_grezzo / len(y)
    minimo = np.linalg.lstsq(Xb_grezzo, y, rcond=None)[0]
    d = -minimo
    passo = np.eye(2) - 2 * eta_grezzo * H
    for k in range(5000):
        if d @ H @ d <= 0.1 * costo_minimo:
            return k
        d = passo @ d


controlla("passi senza scaling", lambda: abs(passi_grezzo - _passi_vero()) <= 1,
          "ciclo for passo in range(5000): aggiorna theta con il gradiente di Xb_grezzo, e fermati (break) quando costo_grezzo(theta) <= 1.1 * costo_minimo.")

# %% [markdown]
# ## Tocca a te 5: la mini-batch
#
# Scrivi una discesa **mini-batch**: 20 epoche, lotti da 32 giorni, $\eta = 0{,}1$, partenza $\theta = (0, 0)$, sulla temperatura
# standardizzata. A ogni epoca mescola l'ordine dei giorni con `rng.permutation(len(y))`, poi scorri i lotti con `range(0, len(y), 32)`.
# Il gradiente di un lotto è lo stesso di prima, calcolato solo sulle righe del lotto (e diviso per la loro quantità).
#
# Scrivi in `theta_mb` il risultato e in `n_aggiornamenti` quanti aggiornamenti di $\theta$ hai fatto in tutto.

# %% esercizio-5
rng = np.random.default_rng(0)
eta_mb = 0.1

# Tocca a te: doppio ciclo (epoche, lotti)
theta_mb = None
n_aggiornamenti = None

# %%
controlla("la mini-batch arriva vicino al minimo", lambda: costo(theta_mb) <= 1.03 * costo_minimo,
          "per ogni lotto: righe = ordine[i:i + 32]; g = 2 / len(righe) * Xb[righe].T @ (Xb[righe] @ theta_mb - y[righe]).")
controlla("quanti aggiornamenti", lambda: n_aggiornamenti == 20 * int(np.ceil(len(y) / 32)),
          "i giorni sono 730: quanti lotti da 32 fanno? (l'ultimo è più piccolo). Moltiplica per le epoche.")

# %% [markdown]
# Sei arrivato quasi al minimo con soli 460 aggiornamenti, ognuno su 32 giorni invece che su 730.
#
# ## La stessa cosa con scikit-learn
#
# `SGDRegressor` fa la discesa stocastica. Con la `StandardScaler` davanti in una pipeline ritrova più o meno la stessa retta.

# %%
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

discesa = SGDRegressor(penalty=None, learning_rate="constant", eta0=0.001, max_iter=20, tol=None, random_state=0)
modello = make_pipeline(StandardScaler(), discesa)
modello.fit(dati[["temperatura"]], y)
print(f"θ₀ = {discesa.intercept_[0]:.1f}, θ₁ = {discesa.coef_[0]:.1f}  (minimo: {theta_minimo[0]:.1f}, {theta_minimo[1]:.1f})")
print(f"RMSE: {root_mean_squared_error(y, modello.predict(dati[['temperatura']])):.1f}  (minimo: {np.sqrt(costo_minimo):.1f})")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/05-discesa-gradiente.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai la discesa con $\eta = 0{,}3$ ma partendo da $\theta = (1000, -500)$: cambia il numero di passi? E dove arriva?
# - Aggiungi un criterio di arresto con tolleranza (`if storia_costo[-2] - storia_costo[-1] < 1e-3: break`): dopo quanti passi si ferma?
# - Prova la discesa su due feature, `temperatura` e `pioggia`, entrambe standardizzate: serve cambiare qualcosa nel gradiente? La regressione logistica del modulo 8 userà questo stesso passo con un costo diverso.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def gradiente(theta):
#     return 2 / len(y) * Xb.T @ (Xb @ theta - y)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# eta = 0.3
#
# theta = np.zeros(2)
# storia_costo = [costo(theta)]
# for passo in range(50):
#     theta = theta - eta * gradiente(theta)
#     storia_costo.append(costo(theta))
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# eta_esplode = 1.1
# eta_veloce = 0.5
# ```
#
# Con la temperatura standardizzata la distanza dal minimo si moltiplica per $1 - 2\eta$ a ogni passo:
# con $\eta = 0{,}5$ il fattore è zero e il primo passo arriva già sul minimo; con $\eta = 1{,}1$ è $-1{,}2$ e la distanza cresce.

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# eta_grezzo = 0.004
#
# theta_g = np.zeros(2)
# passi_grezzo = None
# for passo in range(5000):
#     if costo_grezzo(theta_g) <= 1.1 * costo_minimo:
#         passi_grezzo = passo
#         break
#     theta_g = theta_g - eta_grezzo * 2 / len(y) * Xb_grezzo.T @ (Xb_grezzo @ theta_g - y)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# rng = np.random.default_rng(0)
# eta_mb = 0.1
#
# theta_mb = np.zeros(2)
# n_aggiornamenti = 0
# for epoca in range(20):
#     ordine = rng.permutation(len(y))
#     for i in range(0, len(y), 32):
#         righe = ordine[i:i + 32]
#         g = 2 / len(righe) * Xb[righe].T @ (Xb[righe] @ theta_mb - y[righe])
#         theta_mb = theta_mb - eta_mb * g
#         n_aggiornamenti += 1
# ```

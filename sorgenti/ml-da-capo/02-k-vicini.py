# %% [markdown]
# # 2 · I k vicini
#
# Notebook del modulo 2 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/k-vicini).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo.
# La domanda: un giorno con una certa temperatura e una certa pioggia sarà **pieno** (almeno 400 noleggi)?
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara. Durata: 20-40 minuti.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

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
# ## I dati e la divisione
#
# Le feature sono la `temperatura` e la `pioggia`; la classe da prevedere è "pieno" (almeno 400 noleggi).
# I giorni si dividono **a rotazione**: il resto della posizione del giorno diviso per 5 decide dove va. Le posizioni 0, 1 e 2
# sono il training, la 3 la validazione, la 4 il test. È la stessa divisione del modulo.

# %%
X = dati[["temperatura", "pioggia"]].to_numpy()
y = (dati["noleggi"] >= 400).to_numpy()

posto = np.arange(len(dati)) % 5
X_training, y_training = X[posto < 3], y[posto < 3]
X_validazione, y_validazione = X[posto == 3], y[posto == 3]
X_test, y_test = X[posto == 4], y[posto == 4]

print(f"training {len(X_training)} giorni, validazione {len(X_validazione)}, test {len(X_test)}")
print(f"giorni pieni nel training: {y_training.mean():.1%}")

# %% [markdown]
# Ogni giorno è un punto del piano temperatura × pioggia. I giorni pieni sono pallini pieni, gli altri croci,
# così si distinguono anche senza colori. Il giorno di cui vogliamo la classe, `domani`, è la stella.

# %%
domani = np.array([14.0, 5.0])  # 14 °C e 5 mm di pioggia

plt.scatter(*X_training[y_training].T, s=14, marker="o", color="C0", label="pieno")
plt.scatter(*X_training[~y_training].T, s=18, marker="x", color="C1", label="non pieno")
plt.scatter(*domani, s=160, marker="*", color="black", label="domani")
plt.xlabel("temperatura (°C)")
plt.ylabel("pioggia (mm)")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 1: le distanze
#
# Calcola la **distanza euclidea** tra `domani` e ognuno dei giorni di `X_training`, tutte insieme, senza cicli `for`:
# per ogni giorno la radice della somma dei quadrati delle differenze, feature per feature.
#
# Scrivi il risultato nell'array `distanze` (una distanza per giorno del training).

# %% esercizio-1
# Tocca a te: differenze, quadrati, somma per riga, radice
distanze = None

# %%
controlla("distanze da domani", lambda: distanze.shape == (len(X_training),) and np.allclose(distanze, np.linalg.norm(X_training - domani, axis=1)),
          "differenze = X_training - domani; poi np.sqrt((differenze ** 2).sum(axis=1)).")

# %% [markdown]
# Se il controllo è giusto, ecco i cinque giorni più vicini a domani:

# %%
if distanze is not None:
    for i in np.argsort(distanze)[:5]:
        classe = "pieno" if y_training[i] else "non pieno"
        print(f"distanza {distanze[i]:.2f}: {X_training[i, 0]:.1f} °C, {X_training[i, 1]:.1f} mm → {classe}")

# %% [markdown]
# ## Tocca a te 2: il voto
#
# Per $k$ = 1, 5, 15 e 51 conta **quanti dei $k$ giorni più vicini sono pieni**. Ordina i giorni per distanza con
# `np.argsort(distanze)`, tieni i primi $k$ e somma i valori di `y_training` (vero = 1).
#
# Scrivi il risultato nel dizionario `pieni_su_k`, con la chiave $k$ e il numero di giorni pieni come valore: `{1: ..., 5: ..., 15: ..., 51: ...}`.

# %% esercizio-2
# Tocca a te
pieni_su_k = None

# %%
def _pieni_veri(k):
    modello = KNeighborsClassifier(n_neighbors=k).fit(X_training, y_training)
    return round(modello.predict_proba(domani.reshape(1, -1))[0, 1] * k)


controlla("giorni pieni tra i k vicini", lambda: all(pieni_su_k[k] == _pieni_veri(k) for k in (1, 5, 15, 51)),
          "vicini = np.argsort(distanze)[:k]; y_training[vicini].sum(), per ogni k.")

# %% [markdown]
# Il voto è la classe con più giorni. Cambia con $k$?

# %%
if pieni_su_k is not None:
    for k, pieni in pieni_su_k.items():
        risposta = "pieno" if pieni > k - pieni else "non pieno"
        print(f"k = {k:>2}: {pieni} pieni contro {k - pieni} non pieni → {risposta}")

# %% [markdown]
# ## Tocca a te 3: scikit-learn
#
# Il voto dei vicini lo fa `KNeighborsClassifier`. Addestra due modelli sul training: `modello_1` con `n_neighbors=1`
# e `modello_51` con `n_neighbors=51`. Poi calcola la loro accuratezza sulla **validazione** con `.score(...)`
# e scrivila in `acc_validazione_1` e `acc_validazione_51`.
#
# Ricorda: `fit` non impara parametri, memorizza i giorni.

# %% esercizio-3
# Tocca a te
modello_1 = None
modello_51 = None
acc_validazione_1 = None
acc_validazione_51 = None

# %%
controlla("due modelli addestrati",
          lambda: modello_1.n_neighbors == 1 and modello_51.n_neighbors == 51
          and modello_1.n_samples_fit_ == len(X_training) and modello_51.n_samples_fit_ == len(X_training),
          "KNeighborsClassifier(n_neighbors=51).fit(X_training, y_training), e lo stesso con 1.")
controlla("accuratezza sulla validazione",
          lambda: np.isclose(acc_validazione_1, np.mean(modello_1.predict(X_validazione) == y_validazione))
          and np.isclose(acc_validazione_51, np.mean(modello_51.predict(X_validazione) == y_validazione)),
          "modello_51.score(X_validazione, y_validazione): attento a non usare il training.")

# %% [markdown]
# Per confronto, l'accuratezza sul **training**: con $k$ = 1 sembra quasi perfetta, perché il vicino più vicino di un giorno del training è il giorno stesso.

# %%
if modello_1 is not None and modello_51 is not None:
    for k, modello in ((1, modello_1), (51, modello_51)):
        print(f"k = {k:>2}: training {modello.score(X_training, y_training):.3f}, validazione {modello.score(X_validazione, y_validazione):.3f}")

# %% [markdown]
# ## Tocca a te 4: scegliere k
#
# Prova **tutti i $k$ dispari da 1 a 151** e calcola l'accuratezza sulla validazione di ognuno.
# Scrivi i risultati nel dizionario `validazione_per_k` (chiave $k$, valore l'accuratezza) e in `k_migliore`
# il $k$ con l'accuratezza più alta (a parità, il più piccolo).

# %% esercizio-4
# Tocca a te: un ciclo (o una comprensione) su range(1, 152, 2)
validazione_per_k = None
k_migliore = None

# %%
def _validazione_vera():
    return {k: KNeighborsClassifier(n_neighbors=k).fit(X_training, y_training).score(X_validazione, y_validazione)
            for k in range(1, 152, 2)}


controlla("accuratezza per ogni k", lambda: set(validazione_per_k) == set(range(1, 152, 2))
          and all(np.isclose(validazione_per_k[k], v) for k, v in _validazione_vera().items()),
          "{k: KNeighborsClassifier(n_neighbors=k).fit(...).score(X_validazione, y_validazione) for k in range(1, 152, 2)}")
controlla("il k migliore", lambda: k_migliore == max(_validazione_vera().items(), key=lambda kv: kv[1])[0],
          "max(validazione_per_k, key=validazione_per_k.get) dà il primo k con l'accuratezza più alta.")

# %% [markdown]
# Come cambia l'accuratezza con $k$? Il grafico confronta training e validazione:

# %%
if validazione_per_k is not None:
    ks = sorted(validazione_per_k)
    training_per_k = [KNeighborsClassifier(n_neighbors=k).fit(X_training, y_training).score(X_training, y_training) for k in ks]
    plt.plot(ks, training_per_k, marker="o", markersize=3, label="training")
    plt.plot(ks, [validazione_per_k[k] for k in ks], marker="s", markersize=3, linestyle="--", label="validazione")
    plt.xlabel("k (numero di vicini)")
    plt.ylabel("accuratezza")
    plt.legend()
    plt.show()
    print(f"k migliore sulla validazione: {k_migliore}")

# %% [markdown]
# Solo ora, **una volta sola**, si guarda il test con il $k$ scelto:

# %%
if k_migliore is not None:
    finale = KNeighborsClassifier(n_neighbors=k_migliore).fit(X_training, y_training)
    print(f"accuratezza sul test con k = {k_migliore}: {finale.score(X_test, y_test):.3f}")

# %% [markdown]
# ## Le unità contano
#
# Rifacciamo l'addestramento con la pioggia in **centimetri** invece che in millimetri: i giorni sono gli stessi,
# cambia solo l'unità. La distanza cambia, e con lei i vicini.

# %%
X_cm = X.copy()
X_cm[:, 1] = X_cm[:, 1] / 10  # millimetri → centimetri

for nome, matrice in (("pioggia in mm", X), ("pioggia in cm", X_cm)):
    modello = KNeighborsClassifier(n_neighbors=51).fit(matrice[posto < 3], y_training)
    print(f"{nome}: accuratezza sulla validazione {modello.score(matrice[posto == 3], y_validazione):.3f}")

# %% [markdown]
# Lo stesso modello, gli stessi giorni, un'accuratezza diversa: la distanza dipende da come hai scritto i numeri.
# Come portare le feature sulla stessa scala lo vedi nel modulo 3.

# %% [markdown]
# ## Tocca a te 5: stimare un numero
#
# Con la stessa idea si **stima** un numero: la media dei $k$ vicini. Addestra un `KNeighborsRegressor` con
# `n_neighbors=50` per stimare i `noleggi` dalla sola `temperatura`, sul training. Chiamalo `modello_stima`
# e scrivi il suo **RMSE** sulla validazione in `rmse_stima`.
#
# I dati per questo esercizio sono nella cella qui sotto: `X_temp_*` e `noleggi_*`.

# %%
temperatura = dati[["temperatura"]].to_numpy()
noleggi = dati["noleggi"].to_numpy()
X_temp_training, noleggi_training = temperatura[posto < 3], noleggi[posto < 3]
X_temp_validazione, noleggi_validazione = temperatura[posto == 3], noleggi[posto == 3]

# %% esercizio-5
# Tocca a te
modello_stima = None
rmse_stima = None

# %%
controlla("k vicini per stimare i noleggi",
          lambda: modello_stima.n_neighbors == 50 and modello_stima.n_samples_fit_ == len(X_temp_training)
          and np.isclose(rmse_stima, np.sqrt(np.mean((noleggi_validazione - modello_stima.predict(X_temp_validazione)) ** 2))),
          "KNeighborsRegressor(n_neighbors=50).fit(X_temp_training, noleggi_training); l'RMSE è la radice della media dei quadrati degli errori sulla validazione.")

# %% [markdown]
# Per confronto, la retta del modulo 4 sugli stessi giorni:

# %%
retta = LinearRegression().fit(X_temp_training, noleggi_training)
rmse_retta = np.sqrt(np.mean((noleggi_validazione - retta.predict(X_temp_validazione)) ** 2))
print(f"RMSE della retta sulla validazione: {rmse_retta:.0f}")
if rmse_stima is not None:
    print(f"RMSE di k vicini con k = 50: {rmse_stima:.0f}")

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


ATTESI = 7
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/02-k-vicini.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Prova `KNeighborsClassifier(n_neighbors=51, metric="manhattan")`: la distanza manhattan cambia l'accuratezza sulla validazione? E di quanto?
# - Con $k$ = 438 (tutti i giorni del training) che cosa prevede il modello su un giorno qualsiasi? Controlla con `predict` e confronta l'accuratezza con la quota di giorni pieni nella validazione.
# - Hai visto che l'unità di misura della pioggia sposta i vicini. Aggiungi anche `vento` e `umidita` (che ha dei giorni mancanti: da gestire): come si preparano i dati per k vicini? Parte da qui il modulo 3.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# differenze = X_training - domani
# distanze = np.sqrt((differenze ** 2).sum(axis=1))
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# pieni_su_k = {}
# for k in (1, 5, 15, 51):
#     vicini = np.argsort(distanze)[:k]
#     pieni_su_k[k] = int(y_training[vicini].sum())
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# modello_1 = KNeighborsClassifier(n_neighbors=1).fit(X_training, y_training)
# modello_51 = KNeighborsClassifier(n_neighbors=51).fit(X_training, y_training)
#
# acc_validazione_1 = modello_1.score(X_validazione, y_validazione)
# acc_validazione_51 = modello_51.score(X_validazione, y_validazione)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# validazione_per_k = {}
# for k in range(1, 152, 2):
#     modello = KNeighborsClassifier(n_neighbors=k).fit(X_training, y_training)
#     validazione_per_k[k] = modello.score(X_validazione, y_validazione)
#
# k_migliore = max(validazione_per_k, key=validazione_per_k.get)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# modello_stima = KNeighborsRegressor(n_neighbors=50).fit(X_temp_training, noleggi_training)
# errori = noleggi_validazione - modello_stima.predict(X_temp_validazione)
# rmse_stima = np.sqrt(np.mean(errori ** 2))
# ```

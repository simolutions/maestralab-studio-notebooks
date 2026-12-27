# %% [markdown]
# # 1 · Cos'è imparare dai dati
#
# Notebook del modulo 1 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/imparare-dai-dati).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo, e gli abbonati
# che hanno rinnovato o no. La domanda è: che cosa vuol dire che un modello **impara**, e come si capisce se ha imparato davvero?
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: 20-30 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/"
LOCALE = Path("dati")


def carica(nome):
    return pd.read_csv(LOCALE / nome if (LOCALE / nome).exists() else BASE + nome)


dati = carica("noleggi.csv")
abbonati = carica("abbonati.csv")

_esiti = {}


def controlla(nome, prova, suggerimento):
    """Scrive ✓ o ✗ con un suggerimento. Non si ferma mai con un errore."""
    try:
        giusto = bool(prova())
    except Exception:
        giusto = False
    _esiti[nome] = giusto
    print(f"✓ {nome}" if giusto else f"✗ {nome}: {suggerimento}")


print(f"{len(dati)} giorni, {len(dati.columns)} colonne · {len(abbonati)} abbonati, {len(abbonati.columns)} colonne")

# %% [markdown]
# ## Esempi, feature, etichetta
#
# Ogni riga è un **esempio**: un giorno. Le colonne che descrivono il giorno sono le **feature**: quello che il modello
# può guardare. La colonna `noleggi` è l'**etichetta**: la risposta da imparare a dare. Qui teniamo quattro feature.

# %%
print(dati.head())

FEATURE = ["temperatura", "pioggia", "vento", "festivo"]
X = dati[FEATURE]        # le feature: una tabella
y = dati["noleggi"]      # l'etichetta: una colonna
print(f"\nFeature: {X.shape[1]} colonne per {X.shape[0]} giorni. Etichetta: {y.name}.")

# %% [markdown]
# ## Dati rumorosi
#
# Anche a parità di meteo il servizio non si ripete. Guarda i giorni tra 19 e 21 °C: i noleggi vanno
# dappertutto, e nessun modello potrà spiegare tutta questa variabilità.

# %%
plt.scatter(dati["temperatura"], dati["noleggi"], s=8, alpha=0.5)
plt.axvspan(19, 21, color="C1", alpha=0.2, label="19-21 °C")
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.legend()
plt.show()

vicini = dati[(dati["temperatura"] >= 19) & (dati["temperatura"] <= 21)]["noleggi"]
print(f"{len(vicini)} giorni tra 19 e 21 °C: noleggi da {vicini.min()} a {vicini.max()}, media {vicini.mean():.0f}")

# %% [markdown]
# ## Tocca a te 1: dal numero alla categoria
#
# Cambiando la domanda cambia il problema. Un giorno è **pieno** se ha almeno 400 noleggi: da un numero (regressione)
# si ricava una categoria (classificazione). Nella tabella degli abbonati, `rinnova` vale 1 se l'abbonato ha rinnovato.
#
# Scrivi in `n_pieni` quanti giorni sono pieni e in `quota_rinnova` la **frazione** (tra 0 e 1) degli abbonati che ha rinnovato.

# %% esercizio-1
# Tocca a te
n_pieni = None
quota_rinnova = None

# %%
controlla("giorni pieni", lambda: n_pieni == sum(1 for v in dati["noleggi"] if v >= 400),
          "dati['noleggi'] >= 400 dà una colonna di vero/falso: .sum() la conta.")
controlla("quota di rinnovi", lambda: np.isclose(quota_rinnova, np.count_nonzero(abbonati["rinnova"].to_numpy() == 1) / len(abbonati)),
          "abbonati['rinnova'].mean(): con valori 0 e 1 la media è già la frazione di 1.")

# %% [markdown]
# Se non hai sbagliato, la quota di rinnovi dice anche qualcosa di utile: un modello che prevede **sempre** "rinnova"
# ha ragione per quella frazione di abbonati. È il punto di riferimento che un modello vero deve battere.

# %%
if quota_rinnova is not None:
    print(f"Prevedere sempre 'rinnova' è giusto per il {100 * quota_rinnova:.1f} % degli abbonati.")
print(abbonati.groupby("zona")["rinnova"].mean().round(3).sort_values())

# %% [markdown]
# ## Tocca a te 2: dividere i giorni
#
# Un modello si giudica sui giorni che non ha mai visto. Prima di tutto si mette da parte il **test set**. Nel corso la divisione
# è a rotazione: del numero d'ordine di ogni giorno (0, 1, 2, …, 729) si guarda il **resto della divisione per 5**.
# Resto 0, 1 o 2: training. Resto 3: riserva, serve dal modulo 6. Resto 4: test.
#
# Scrivi in `indici_training` e `indici_test` le **posizioni** dei giorni (numeri da 0 a 729) di training e di test.
# Suggerimento: `np.arange(len(dati)) % 5` dà il resto di ogni giorno.

# %% esercizio-2
# Tocca a te
indici_training = None
indici_test = None

# %%
controlla("giorni di training", lambda: sorted(indici_training) == [i for i in range(len(dati)) if i % 5 < 3],
          "posto = np.arange(len(dati)) % 5; indici_training = np.flatnonzero(posto < 3)")
controlla("giorni di test", lambda: sorted(indici_test) == [i for i in range(len(dati)) if i % 5 == 4],
          "indici_test = np.flatnonzero(posto == 4): il resto 4, solo quello.")
if indici_training is not None and indici_test is not None:
    print(f"{len(indici_training)} giorni di training, {len(indici_test)} di test")

# %% [markdown]
# ## Dati non rappresentativi
#
# Che succede se i giorni di training sono tutti dello stesso tipo? Qui addestriamo una retta solo sui giorni d'estate
# e la mettiamo alla prova su quelli d'inverno. Le maschere `estate` e `inverno` dicono, per ogni giorno, se appartiene alla stagione.

# %%
y = dati["noleggi"].to_numpy()
estate = (dati["stagione"] == "estate").to_numpy()
inverno = (dati["stagione"] == "inverno").to_numpy()
print(f"{estate.sum()} giorni d'estate, {inverno.sum()} d'inverno")

# %% [markdown]
# ## Tocca a te 3: una retta che ha visto solo l'estate
#
# Addestra un `LinearRegression` sulla sola temperatura dei giorni d'estate (ricorda: `dati.loc[estate, ["temperatura"]]`,
# con due parentesi quadre). Chiamalo `modello_estate`.
# Poi calcola il suo RMSE sui giorni d'estate (`errore_su_estate`) e sui giorni d'inverno (`errore_su_inverno`),
# con `root_mean_squared_error(valori_veri, previsioni)`.

# %% esercizio-3
# Tocca a te
modello_estate = None
errore_su_estate = None
errore_su_inverno = None

# %%
_t = dati["temperatura"].to_numpy()
_retta = np.polyfit(_t[estate], y[estate], 1)
controlla("errore sull'estate", lambda: np.isclose(errore_su_estate, np.sqrt(np.mean((y[estate] - np.polyval(_retta, _t[estate])) ** 2))),
          "errore_su_estate = root_mean_squared_error(y[estate], modello_estate.predict(dati.loc[estate, ['temperatura']]))")
controlla("errore sull'inverno", lambda: np.isclose(errore_su_inverno, np.sqrt(np.mean((y[inverno] - np.polyval(_retta, _t[inverno])) ** 2))),
          "Come prima, ma con la maschera inverno: stesso modello, giorni diversi.")
if errore_su_estate is not None and errore_su_inverno is not None:
    print(f"Sull'estate sbaglia di {errore_su_estate:.0f} noleggi, sull'inverno di {errore_su_inverno:.0f}.")

# %% [markdown]
# ## Capire o ricordare
#
# Ora un confronto onesto. Tre modelli, tutti addestrati su **15 giorni** di training (uno ogni 30), con le quattro feature,
# e misurati due volte: sugli stessi 15 giorni e sui 146 giorni di test, mai visti.
#
# - **la media**: prevede sempre la media dei noleggi del training (troppo semplice);
# - **la retta** su quattro feature: un modello basato su modello, con cinque parametri;
# - **il modello a memoria**: per ogni giorno nuovo ripete i noleggi del giorno di training più simile (un k vicini con k = 1, nel modulo 2).

# %%
posto = np.arange(len(dati)) % 5
addestra = np.flatnonzero(posto < 3)[::30]
prova = np.flatnonzero(posto == 4)
print(f"{len(addestra)} giorni per addestrare, {len(prova)} per provare")

media_training = y[addestra].mean()
errore_media_training = np.sqrt(np.mean((y[addestra] - media_training) ** 2))
errore_media_test = np.sqrt(np.mean((y[prova] - media_training) ** 2))

# %% [markdown]
# ## Tocca a te 4: la retta su quattro feature
#
# Addestra `modello_lineare`, un `LinearRegression` sulle `FEATURE` dei giorni `addestra`, con l'etichetta `y[addestra]`.
# Poi scrivi il suo RMSE sul training (`errore_training_lineare`) e sul test (`errore_test_lineare`).

# %% esercizio-4
# Tocca a te
modello_lineare = None
errore_training_lineare = None
errore_test_lineare = None

# %%
def _lineare_vera(indici):
    A = np.column_stack([np.ones(len(addestra)), dati.loc[addestra, FEATURE].to_numpy()])
    theta = np.linalg.lstsq(A, y[addestra], rcond=None)[0]
    B = np.column_stack([np.ones(len(indici)), dati.loc[indici, FEATURE].to_numpy()])
    return np.sqrt(np.mean((y[indici] - B @ theta) ** 2))


controlla("errore della retta sul training", lambda: np.isclose(errore_training_lineare, _lineare_vera(addestra)),
          "modello_lineare = LinearRegression().fit(dati.loc[addestra, FEATURE], y[addestra]); poi root_mean_squared_error sui giorni addestra.")
controlla("errore della retta sul test", lambda: np.isclose(errore_test_lineare, _lineare_vera(prova)),
          "Lo stesso modello, ma sui giorni prova: root_mean_squared_error(y[prova], modello_lineare.predict(dati.loc[prova, FEATURE])).")

# %% [markdown]
# ## Tocca a te 5: il modello a memoria
#
# Il modello a memoria è un `KNeighborsRegressor(n_neighbors=1)`: per ogni giorno nuovo guarda il giorno di training più vicino
# e ripete i suoi noleggi. Le feature hanno unità diverse (gradi, millimetri, km/h), quindi prima si portano sulla stessa scala
# con `StandardScaler`: lo fa la pipeline `make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1))`. Il perché lo vedi nel modulo 3.
#
# Addestra la pipeline come `modello_memoria` sui giorni `addestra`, poi scrivi `errore_training_memoria` e `errore_test_memoria`.

# %% esercizio-5
# Tocca a te
modello_memoria = None
errore_training_memoria = None
errore_test_memoria = None

# %%
def _memoria_vera(indici):
    A = dati.loc[addestra, FEATURE].to_numpy(float)
    centro, scala = A.mean(axis=0), A.std(axis=0)
    A = (A - centro) / scala
    B = (dati.loc[indici, FEATURE].to_numpy(float) - centro) / scala
    vicino = np.argmin(((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2), axis=1)
    return np.sqrt(np.mean((y[indici] - y[addestra][vicino]) ** 2))


controlla("errore a memoria sul training", lambda: np.isclose(errore_training_memoria, _memoria_vera(addestra)),
          "modello_memoria = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1)).fit(dati.loc[addestra, FEATURE], y[addestra])")
controlla("errore a memoria sul test", lambda: np.isclose(errore_test_memoria, _memoria_vera(prova)),
          "root_mean_squared_error(y[prova], modello_memoria.predict(dati.loc[prova, FEATURE]))")

# %% [markdown]
# Se i controlli sono giusti, ecco il confronto. Guarda **due** colonne: la seconda dice quanto bene il modello ricorda, la terza quanto bene prevede.

# %%
if errore_test_lineare is not None and errore_test_memoria is not None:
    print(f"{'modello':<26}{'training':>10}{'test':>8}")
    print(f"{'sempre la media':<26}{errore_media_training:>10.0f}{errore_media_test:>8.0f}")
    print(f"{'retta su 4 feature':<26}{errore_training_lineare:>10.0f}{errore_test_lineare:>8.0f}")
    print(f"{'a memoria (1 vicino)':<26}{errore_training_memoria:>10.0f}{errore_test_memoria:>8.0f}")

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


ATTESI = 10
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/01-imparare-dai-dati.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai il confronto con **tutti** i 438 giorni di training invece di 15 (`np.flatnonzero(posto < 3)`): gli errori di test di retta e modello a memoria si avvicinano? Che cosa aiuta di più, più dati o un modello più semplice?
# - Fai lo stesso con gli abbonati: dividi con `np.arange(len(abbonati)) % 5` e confronta il "sempre rinnova" con un `LogisticRegression` su `corse_mese`, `reclami` e `usa_app` (da trasformare in 0 e 1). Il modello batte il punto di riferimento?
# - Il modulo 2 costruisce il modello a memoria con più di un vicino: prova a cambiare `n_neighbors` e guarda come si muovono i due errori.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# n_pieni = (dati["noleggi"] >= 400).sum()
# quota_rinnova = abbonati["rinnova"].mean()
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# posto = np.arange(len(dati)) % 5
# indici_training = np.flatnonzero(posto < 3)
# indici_test = np.flatnonzero(posto == 4)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# modello_estate = LinearRegression().fit(dati.loc[estate, ["temperatura"]], y[estate])
# errore_su_estate = root_mean_squared_error(y[estate], modello_estate.predict(dati.loc[estate, ["temperatura"]]))
# errore_su_inverno = root_mean_squared_error(y[inverno], modello_estate.predict(dati.loc[inverno, ["temperatura"]]))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# modello_lineare = LinearRegression().fit(dati.loc[addestra, FEATURE], y[addestra])
# errore_training_lineare = root_mean_squared_error(y[addestra], modello_lineare.predict(dati.loc[addestra, FEATURE]))
# errore_test_lineare = root_mean_squared_error(y[prova], modello_lineare.predict(dati.loc[prova, FEATURE]))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# modello_memoria = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1))
# modello_memoria.fit(dati.loc[addestra, FEATURE], y[addestra])
# errore_training_memoria = root_mean_squared_error(y[addestra], modello_memoria.predict(dati.loc[addestra, FEATURE]))
# errore_test_memoria = root_mean_squared_error(y[prova], modello_memoria.predict(dati.loc[prova, FEATURE]))
# ```

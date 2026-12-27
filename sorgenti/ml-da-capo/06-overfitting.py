# %% [markdown]
# # 6 · Overfitting e bias/varianza
#
# Notebook del modulo 6 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/overfitting).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo.
# La domanda è: quanto si può piegare una curva prima che smetta di capire il servizio e cominci a
# ricordare a memoria i giorni già visti? Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto
# un controllo. Alla fine, se i controlli sono tutti giusti, compare il codice da scrivere nel modulo.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara. Durata: 25-40 minuti.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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
# ## I dati
#
# Ogni riga è un giorno. Prevediamo `noleggi` dalla sola `temperatura`. Guarda la forma della nuvola:
# non è una retta, sale e poi scende.

# %%
x = dati["temperatura"].to_numpy()
y = dati["noleggi"].to_numpy()

plt.scatter(x, y, s=8, alpha=0.5)
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.show()

# %% [markdown]
# ## Tre insiemi di giorni
#
# Per misurare l'errore su giorni mai visti li teniamo da parte. Qui li dividiamo **a rotazione**: ogni
# cinque giorni di fila, tre vanno al training, uno alla validazione e uno al test. Di solito si mescolano
# a caso; la rotazione serve a ottenere sempre gli stessi numeri del modulo.
#
# Poi simuliamo chi ha pochi dati: dal training prendiamo un giorno ogni dodici, il `campione`.

# %%
posto = np.arange(len(dati)) % 5
ind_tr = np.flatnonzero(posto < 3)    # training
ind_va = np.flatnonzero(posto == 3)   # validazione: serve a scegliere
ind_te = np.flatnonzero(posto == 4)   # test: si guarda una volta sola
campione = ind_tr[::12]

print(f"training {len(ind_tr)} · validazione {len(ind_va)} · test {len(ind_te)} · campione {len(campione)}")

# %% [markdown]
# ## Tocca a te 1: le feature polinomiali
#
# Un polinomio di grado 3 è una regressione lineare su tre feature costruite dalla temperatura:
# $z$, $z^2$ e $z^3$. Prima standardizza la temperatura del `campione`, con la **sua** media e la **sua**
# deviazione standard (la funzione `std` di NumPy usa già la deviazione con $N$, come `StandardScaler`).
# Scrivi il risultato in `z`.
#
# Poi costruisci la matrice `X3`: una colonna di 1, poi $z$, $z^2$, $z^3$ (quattro colonne, un giorno per riga).

# %% esercizio-1
# Tocca a te: z e poi X3
z = None
X3 = None

# %%
_z = (x[campione] - x[campione].mean()) / x[campione].std()
controlla("temperatura standardizzata", lambda: np.allclose(z, _z),
          "z = (x[campione] - x[campione].mean()) / x[campione].std()")
controlla("matrice di grado 3", lambda: np.allclose(X3, np.vander(_z, 4, increasing=True)),
          "np.column_stack([np.ones(len(z)), z, z**2, z**3]): quattro colonne, una riga per giorno.")

# %% [markdown]
# ## Le funzioni del modulo
#
# Mettiamo il lavoro in tre funzioni: `potenze` costruisce la matrice di qualsiasi grado, `adatta`
# addestra il polinomio su certi giorni (standardizzando con **loro** media e deviazione) e `rmse` misura l'errore.

# %%
def potenze(z, grado):
    """Matrice [1, z, z², ..., z^grado]."""
    return np.vander(z, grado + 1, increasing=True)


def adatta(grado, idx):
    """Addestra un polinomio sui giorni idx e restituisce la funzione che prevede su altri giorni."""
    media, dev = x[idx].mean(), x[idx].std()
    theta = np.linalg.lstsq(potenze((x[idx] - media) / dev, grado), y[idx], rcond=None)[0]
    return lambda i: potenze((x[i] - media) / dev, grado) @ theta


def rmse(vero, previsto):
    return np.sqrt(np.mean((vero - previsto) ** 2))


# La retta, il grado 2 e il grado 9 sui 37 giorni del campione
griglia = np.linspace(x.min(), x.max(), 200)
plt.scatter(x[campione], y[campione], s=14, color="black", label="campione")
for grado in (1, 2, 9):
    modello = adatta(grado, campione)
    mostra = rmse(y[ind_va], modello(ind_va))
    media, dev = x[campione].mean(), x[campione].std()
    curva = potenze((griglia - media) / dev, grado) @ np.linalg.lstsq(
        potenze((x[campione] - media) / dev, grado), y[campione], rcond=None)[0]
    plt.plot(griglia, curva, label=f"grado {grado} (validazione {mostra:.0f})")
plt.ylim(0, 800)
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.legend()
plt.show()

# %% [markdown]
# Il grado 9 passa vicino a quasi tutti i punti del campione ma tra un punto e l'altro fa salti che nessun
# giorno vero ha. Il numero in legenda è l'errore sui 146 giorni di validazione.
#
# ## Tocca a te 2: l'errore per ogni grado
#
# Con `adatta` e `rmse`, per ogni grado da 1 a 10 addestra sul `campione` e calcola l'RMSE sul training
# (cioè sul `campione`) e sulla validazione (`ind_va`). Scrivi due liste, `errori_tr` ed `errori_va`, di 10
# numeri ciascuna (la posizione 0 è il grado 1).
#
# Poi scrivi in `grado_migliore` il grado con l'errore di validazione più basso (un numero da 1 a 10).

# %% esercizio-2
# Tocca a te: due liste e il grado migliore
errori_tr = None
errori_va = None
grado_migliore = None

# %%
def _rif(grado, addestra, valuta):
    """Riferimento indipendente: la stessa cosa con la pipeline di scikit-learn."""
    modello = make_pipeline(StandardScaler(), PolynomialFeatures(grado, include_bias=False), LinearRegression())
    modello.fit(dati[["temperatura"]].iloc[addestra], y[addestra])
    return root_mean_squared_error(y[valuta], modello.predict(dati[["temperatura"]].iloc[valuta]))


_rif_tr = [_rif(g, campione, campione) for g in range(1, 11)]
_rif_va = [_rif(g, campione, ind_va) for g in range(1, 11)]
controlla("errori per grado", lambda: len(errori_tr) == 10 and np.allclose(errori_tr, _rif_tr, rtol=1e-3) and np.allclose(errori_va, _rif_va, rtol=1e-3),
          "for grado in range(1, 11): modello = adatta(grado, campione); poi rmse(y[campione], modello(campione)) e rmse(y[ind_va], modello(ind_va)).")
controlla("grado migliore", lambda: grado_migliore == int(np.argmin(_rif_va)) + 1,
          "il grado ha il suo errore di validazione più basso: np.argmin(errori_va) dà la posizione, il grado è la posizione più 1.")

# %%
if errori_tr is not None and errori_va is not None:
    gradi = range(1, 11)
    plt.plot(gradi, errori_tr, "o-", label="training")
    plt.plot(gradi, errori_va, "s--", label="validazione")
    plt.yscale("log")
    plt.xlabel("grado del polinomio")
    plt.ylabel("RMSE (noleggi, scala logaritmica)")
    plt.legend()
    plt.show()
    print("Il training scende sempre; la validazione scende e poi risale.")

# %% [markdown]
# ## Tocca a te 3: il test, una volta sola
#
# Hai scelto il grado sulla validazione. Ora misura il modello scelto sui giorni di **test** (`ind_te`),
# addestrandolo sul `campione`. Scrivi l'errore in `rmse_test`. Se `grado_migliore` è ancora vuoto,
# fai prima l'esercizio 2.

# %% esercizio-3
# Tocca a te
rmse_test = None

# %%
controlla("errore sul test", lambda: np.isclose(rmse_test, _rif(grado_migliore, campione, ind_te), rtol=1e-3),
          "modello = adatta(grado_migliore, campione); rmse_test = rmse(y[ind_te], modello(ind_te))")
if rmse_test is not None:
    print(f"Sul test il grado {grado_migliore} sbaglia di {rmse_test:.1f} noleggi.")

# %% [markdown]
# ## Tocca a te 4: la curva di apprendimento
#
# Teniamo fisso il grado 6 e facciamo crescere il training. Prendi dal training un giorno ogni `passo`
# (`ind_tr[::passo]`), con `passo` in `[30, 12, 6, 3, 1]`: sono 15, 37, 73, 146 e 438 giorni.
# Per ognuno addestra il grado 6 e calcola l'RMSE sulla validazione.
#
# Scrivi i cinque errori, in quell'ordine, nella lista `errori_apprendimento`.

# %% esercizio-4
PASSI = [30, 12, 6, 3, 1]

# Tocca a te
errori_apprendimento = None

# %%
_rif_apprendimento = [_rif(6, ind_tr[::p], ind_va) for p in PASSI]
controlla("curva di apprendimento", lambda: len(errori_apprendimento) == 5 and np.allclose(errori_apprendimento, _rif_apprendimento, rtol=1e-3),
          "for passo in PASSI: giorni = ind_tr[::passo]; modello = adatta(6, giorni); rmse(y[ind_va], modello(ind_va)).")

# %%
if errori_apprendimento is not None:
    plt.plot([len(ind_tr[::p]) for p in PASSI], errori_apprendimento, "o-")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("giorni di training")
    plt.ylabel("RMSE di validazione (noleggi)")
    plt.show()
    print("Più dati chiudono il divario: la varianza cala.")

# %% [markdown]
# ## Tocca a te 5: con tutti i dati, quale grado?
#
# Ora addestra su **tutti** i giorni di training (`ind_tr`), per i gradi da 1 a 10, e guarda la validazione.
# Il minimo esatto non sempre è la scelta migliore: a parità (o quasi) si preferisce il modello più semplice.
# Scrivi in `grado_semplice` il grado **più basso** il cui errore di validazione è al massimo 2 noleggi sopra
# il minimo.

# %% esercizio-5
# Tocca a te
grado_semplice = None

# %%
_val_tutti = np.array([_rif(g, ind_tr, ind_va) for g in range(1, 11)])
_atteso = int(np.flatnonzero(_val_tutti <= _val_tutti.min() + 2)[0]) + 1
controlla("grado più semplice", lambda: grado_semplice == _atteso,
          "val = [rmse(y[ind_va], adatta(g, ind_tr)(ind_va)) for g in range(1, 11)]; il primo grado con val <= min(val) + 2.")
if grado_semplice is not None:
    print(f"Grado scelto: {grado_semplice}. Errori di validazione: {np.round(_val_tutti, 1)}")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/06-overfitting.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai la divisione mescolando i giorni (`train_test_split(..., random_state=0)`): i numeri cambiano? Il grado migliore resta lo stesso?
# - Nel notebook usiamo la sola temperatura, e sotto circa 90 noleggi di errore non si scende. Aggiungi `pioggia` e `festivo` come feature (senza potenze) e guarda dove va il pavimento.
# - Un grado alto è un modello flessibile: c'è un modo di tenerlo a bada senza abbassare il grado? È la regolarizzazione, nel modulo 7.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# z = (x[campione] - x[campione].mean()) / x[campione].std()
# X3 = np.column_stack([np.ones(len(z)), z, z**2, z**3])
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# errori_tr = []
# errori_va = []
# for grado in range(1, 11):
#     modello = adatta(grado, campione)
#     errori_tr.append(rmse(y[campione], modello(campione)))
#     errori_va.append(rmse(y[ind_va], modello(ind_va)))
#
# grado_migliore = int(np.argmin(errori_va)) + 1
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# modello = adatta(grado_migliore, campione)
# rmse_test = rmse(y[ind_te], modello(ind_te))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# PASSI = [30, 12, 6, 3, 1]
#
# errori_apprendimento = []
# for passo in PASSI:
#     giorni = ind_tr[::passo]
#     modello = adatta(6, giorni)
#     errori_apprendimento.append(rmse(y[ind_va], modello(ind_va)))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# validazione = [rmse(y[ind_va], adatta(g, ind_tr)(ind_va)) for g in range(1, 11)]
# soglia = min(validazione) + 2
# grado_semplice = next(g for g, v in enumerate(validazione, 1) if v <= soglia)
# ```

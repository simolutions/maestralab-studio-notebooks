# %% [markdown]
# # 15 · Misture gaussiane e anomalie
#
# Notebook del modulo 15 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/misture-anomalie).
#
# Usa i dati di *Borgofranco in bici*: 400 bici con i km del mese e la vibrazione misurata dai sensori. La domanda:
# **quali bici conviene far controllare prima al meccanico?** Il modello non vede mai la colonna `guasta`:
# la useremo solo alla fine, per controllare.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara. Tempo previsto: 30-40 minuti.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

LOCALE = Path("dati/bici.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/bici.csv"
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


print(f"{len(dati)} bici, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati
#
# Il modello userà solo `km_mese` e `vibrazione`. La colonna `guasta` (il controllo del meccanico) resta da parte.

# %%
X = dati[["km_mese", "vibrazione"]]
guasta = dati["guasta"].to_numpy()

print(X.describe().round(2))

plt.scatter(X["km_mese"], X["vibrazione"], s=10, alpha=0.6)
plt.xlabel("km percorsi nel mese")
plt.ylabel("vibrazione (mm/s)")
plt.show()

# %% [markdown]
# Si vedono due nuvole inclinate e qualche punto isolato. Una sola ellisse le coprirebbe male: proviamo con due,
# cioè con una **mistura gaussiana**.
#
# ## Un passo di EM, a mano
#
# Per avere numeri che si controllano facilmente partiamo da una dimensione sola: la vibrazione di cinque bici
# inventate, e due componenti, la A con media 2 e la B con media 5, entrambe con varianza 1 e peso 0,5.

# %%
vibrazioni = np.array([1.0, 2.0, 4.0, 5.0, 6.0])


def gaussiana(x, media, varianza):
    """Densità della gaussiana in una dimensione."""
    return np.exp(-((x - media) ** 2) / (2 * varianza)) / np.sqrt(2 * np.pi * varianza)


densita_A = 0.5 * gaussiana(vibrazioni, 2, 1)
densita_B = 0.5 * gaussiana(vibrazioni, 5, 1)
print("densità della mistura:", (densita_A + densita_B).round(3))

# %% [markdown]
# ## Tocca a te 1: le responsabilità
#
# La **responsabilità** della componente A per una bici è la sua parte della densità totale:
# `densita_A / (densita_A + densita_B)`. Calcolala per le cinque bici.
#
# Scrivi il vettore nella variabile `resp_A`.

# %% esercizio-1
# Tocca a te: la parte della densità che spetta alla A
resp_A = None

# %%
controlla("responsabilità della A",
          lambda: np.allclose(resp_A, 1 / (1 + np.exp(((vibrazioni - 2) ** 2 - (vibrazioni - 5) ** 2) / 2))),
          "resp_A = densita_A / (densita_A + densita_B), un valore per ognuna delle cinque bici.")

# %% [markdown]
# ## Tocca a te 2: il passo M
#
# Ora si ricalcolano i parametri della A usando le responsabilità come pesi. Qui sotto trovi `r_A`, le responsabilità
# arrotondate a quattro cifre (come nel modulo). Calcola:
#
# - `nuovo_peso_A`: la somma delle responsabilità divisa per il numero di bici;
# - `nuova_media_A`: la media delle vibrazioni **pesata** con le responsabilità.

# %% esercizio-2
r_A = np.array([0.9994, 0.9890, 0.1824, 0.0110, 0.0006])

# Tocca a te
nuovo_peso_A = None
nuova_media_A = None

# %%
controlla("nuovo peso della A", lambda: np.isclose(nuovo_peso_A, np.mean(r_A)),
          "nuovo_peso_A = r_A.sum() / len(r_A)")
controlla("nuova media della A", lambda: np.isclose(nuova_media_A, np.average(vibrazioni, weights=r_A)),
          "nuova_media_A = (r_A * vibrazioni).sum() / r_A.sum()")

# %% [markdown]
# Il peso scende da 0,5 a circa 0,44 e la media si sposta da 2 verso le bici a bassa vibrazione: è un passo di EM.
# Con le bici vere, in due dimensioni e con le ellissi, lo fa scikit-learn.

# %% [markdown]
# ## La mistura sulle 400 bici
#
# Adattiamo due componenti con covarianza piena. Le **partenze** sono scritte (pesi, medie e covarianze iniziali):
# così i numeri sono sempre gli stessi. La funzione `adatta(k)` ripete lo stesso lavoro con 1, 2 o 3 componenti.

# %%
PARTENZE = {
    1: ([1.0], [X.mean().to_numpy()], [np.diag([10000.0, 1.0])]),
    2: ([0.5, 0.5], [[150, 1.5], [400, 3.5]], [np.diag([2500.0, 0.25])] * 2),
    3: ([0.45, 0.45, 0.1], [[150, 1.5], [400, 3.5], [250, 4.5]], [np.diag([2500.0, 0.25])] * 3),
}


def adatta(k, iterazioni=100):
    """Mistura di k gaussiane con covarianza piena, partendo dai parametri di PARTENZE."""
    pesi, medie, covarianze = PARTENZE[k]
    modello = GaussianMixture(n_components=k, covariance_type="full", weights_init=pesi, means_init=medie,
                              precisions_init=np.array([np.linalg.inv(c) for c in covarianze]),
                              max_iter=iterazioni, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return modello.fit(X)


mistura = adatta(2)
print("iterazioni:", mistura.n_iter_)
print("pesi:", mistura.weights_.round(3))
print("medie (km, vibrazione):")
print(mistura.means_.round(2))

# %% [markdown]
# La log-verosimiglianza media misura quanto bene la mistura spiega i dati. A ogni iterazione di EM non scende mai:

# %%
for i in range(1, 6):
    print(f"dopo {i} iterazioni: {adatta(2, iterazioni=i).score(X):.3f}")


# %%
def disegna(modello, segnalate=None):
    """Bici colorate per componente, curve di livello della densità e (se ci sono) le bici segnalate."""
    km_g, vib_g = np.meshgrid(np.linspace(0, 560, 200), np.linspace(0.8, 6.5, 200))
    punti = pd.DataFrame(np.column_stack([km_g.ravel(), vib_g.ravel()]), columns=X.columns)
    log_densita = modello.score_samples(punti).reshape(km_g.shape)
    plt.contour(km_g, vib_g, log_densita, levels=[-16, -12, -9, -7, -5], colors="gray", linewidths=0.8)
    plt.scatter(X["km_mese"], X["vibrazione"], c=modello.predict(X), cmap="coolwarm", s=12, alpha=0.7)
    if segnalate is not None:
        plt.scatter(X["km_mese"][segnalate], X["vibrazione"][segnalate], s=90, facecolors="none", edgecolors="black", linewidths=1.4)
    plt.xlabel("km percorsi nel mese")
    plt.ylabel("vibrazione (mm/s)")
    plt.show()


disegna(mistura)

# %% [markdown]
# ## Tocca a te 3: le bici incerte
#
# `mistura.predict_proba(X)` dà, per ogni bici, le responsabilità delle due componenti. Quante bici sono **incerte**,
# cioè hanno la responsabilità più alta sotto il 90%?
#
# Scrivi il numero (un intero) nella variabile `n_incerte`.

# %% esercizio-3
# Tocca a te: la responsabilità più alta di ogni bici, poi quante sono sotto 0,9
n_incerte = None

# %%
def _incerte_a_mano():
    """Le responsabilità ricalcolate dalle formule, senza predict_proba."""
    dens = []
    for peso, media, cov in zip(mistura.weights_, mistura.means_, mistura.covariances_):
        d = X.to_numpy() - media
        esponente = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
        dens.append(peso * np.exp(esponente) / (2 * np.pi * np.sqrt(np.linalg.det(cov))))
    dens = np.array(dens).T
    return int(((dens / dens.sum(axis=1, keepdims=True)).max(axis=1) < 0.9).sum())


controlla("bici incerte", lambda: n_incerte == _incerte_a_mano(),
          "n_incerte = int((mistura.predict_proba(X).max(axis=1) < 0.9).sum())")

# %% [markdown]
# Per confronto, la colonna `tipo`, che il modello non ha visto: le due componenti coincidono quasi con muscolari ed elettriche.

# %%
print(pd.crosstab(dati["tipo"], mistura.predict(X), rownames=["tipo"], colnames=["componente"]))

# %% [markdown]
# ## Tocca a te 4: quante componenti?
#
# Il **BIC** premia la verosimiglianza e punisce i parametri: $\text{BIC} = -2\ln \hat{L} + p \ln m$. Con due feature
# e covarianza piena i parametri sono $p = 6K - 1$. `adatta(k).score(X)` dà la log-verosimiglianza **media**:
# moltiplicala per il numero di bici per avere quella totale.
#
# Calcola il BIC per $K = 1, 2, 3$ e scrivi i tre valori nella lista `bic_per_k`. Poi scrivi in `k_migliore` il numero
# di componenti con il BIC più basso.

# %% esercizio-4
# Tocca a te
bic_per_k = None
k_migliore = None

# %%
def _bic_a_mano(k):
    return -2 * adatta(k).score(X) * len(X) + (6 * k - 1) * np.log(len(X))


controlla("BIC per 1, 2 e 3 componenti", lambda: np.allclose(bic_per_k, [_bic_a_mano(k) for k in (1, 2, 3)]),
          "bic_per_k = [-2 * adatta(k).score(X) * len(X) + (6 * k - 1) * np.log(len(X)) for k in (1, 2, 3)]")
controlla("componenti col BIC più basso", lambda: k_migliore == 1 + int(np.argmin([_bic_a_mano(k) for k in (1, 2, 3)])),
          "k_migliore = 1 + int(np.argmin(bic_per_k)): la lista parte da K = 1.")

# %% [markdown]
# Se il controllo è giusto, il BIC più basso è con tre componenti. Ma **che cosa c'è nella terza?** Guarda il suo peso
# e, solo per controllare, la colonna `guasta`:

# %%
if bic_per_k is not None:
    print("BIC:", [round(float(b), 1) for b in bic_per_k])
    tre = adatta(3)
    print("pesi con tre componenti:", tre.weights_.round(3))
    print(pd.crosstab(guasta, tre.predict(X), rownames=["guasta"], colnames=["componente"]))

# %% [markdown]
# La terza componente ha peso 0,035, cioè 14 bici su 400, e sono **tutte e sole le guaste**. Il BIC ha premiato il modello
# che dedica un gruppo alle anomalie: dopo, quelle bici hanno una densità alta e non sembrano più anomalie.
# Per cercarle teniamo due componenti.

# %% [markdown]
# ## Tocca a te 5: le bici da segnalare
#
# Il meccanico può controllare 20 bici su 400 al mese, il 5%. Con la mistura a due componenti:
#
# 1. calcola la log-densità di ogni bici con `mistura.score_samples(X)`;
# 2. la soglia è il 5° percentile di quei valori (`np.percentile`);
# 3. segnala le bici con log-densità **sotto** la soglia.
#
# Scrivi in `segnalate` un vettore di vero/falso, uno per bici. La colonna `guasta` non serve: non si guarda per scegliere.

# %% esercizio-5
# Tocca a te
segnalate = None

# %%
controlla("20 bici segnalate", lambda: int(np.sum(segnalate)) == 20,
          "densita = mistura.score_samples(X); soglia = np.percentile(densita, 5); segnalate = densita < soglia")
controlla("sono le 14 con densità più bassa",
          lambda: np.array_equal(np.flatnonzero(segnalate), np.sort(np.argsort(mistura.score_samples(X))[:20])),
          "una bici è segnalata se la sua log-densità è sotto la soglia: densita < soglia")

# %% [markdown]
# Ora, e solo ora, il confronto con il meccanico:

# %%
if segnalate is not None:
    segnalate = np.asarray(segnalate, dtype=bool)
    print(f"bici segnalate: {segnalate.sum()}, di cui guaste: {guasta[segnalate].sum()} su {guasta.sum()}")
    disegna(mistura, segnalate)

# %% [markdown]
# Tra le 20 bici con densità più bassa ci sono tutte le 14 guaste. Qui le guaste sono così lontane da tutto che le trovano anche
# una mistura a tre componenti, alla stessa quota, e l'**Isolation Forest**, che non stima nessuna densità ma isola le bici con tagli casuali:

# %%
if segnalate is not None:
    densita3 = adatta(3).score_samples(X)
    segnalate3 = densita3 < np.percentile(densita3, 5)
    print(f"con tre componenti: {segnalate3.sum()} segnalate, {guasta[segnalate3].sum()} guaste")

    foresta = IsolationForest(contamination=0.05, random_state=0).fit(X)
    segnalate_if = foresta.predict(X) == -1
    print(f"Isolation Forest: {segnalate_if.sum()} segnalate, {guasta[segnalate_if].sum()} guaste")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/15-misture-anomalie.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Prova la mistura su `km_mese` e `vibrazione` **standardizzati** (`StandardScaler`), con partenze adattate: le responsabilità cambiano? E con un k-means a due gruppi, quanto cambiano i gruppi?
# - Alza la quota segnalata dal 5% al 10%: quante bici in regola finiscono dal meccanico? Quale quota sceglieresti se il meccanico potesse controllarne 40?
# - Prendi una domanda tua (quale bici controllare, quale abbonato chiamare) e portala da capo a fondo, con la sola valutazione alla fine: è il progetto del modulo 16.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# resp_A = densita_A / (densita_A + densita_B)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# r_A = np.array([0.9994, 0.9890, 0.1824, 0.0110, 0.0006])
#
# nuovo_peso_A = r_A.sum() / len(r_A)
# nuova_media_A = (r_A * vibrazioni).sum() / r_A.sum()
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# resp = mistura.predict_proba(X)
# n_incerte = int((resp.max(axis=1) < 0.9).sum())
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# bic_per_k = [-2 * adatta(k).score(X) * len(X) + (6 * k - 1) * np.log(len(X)) for k in (1, 2, 3)]
# k_migliore = 1 + int(np.argmin(bic_per_k))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# densita = mistura.score_samples(X)
# soglia = np.percentile(densita, 5)
# segnalate = densita < soglia
# ```

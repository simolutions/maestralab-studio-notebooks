# %% [markdown]
# # 3 · Preparare i dati
#
# Notebook del modulo 3 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/preparare-dati).
#
# Usa i dati di *Borgofranco in bici*: i 1200 abbonati di fine 2026 e se hanno rinnovato. La domanda è come preparare
# una tabella con buchi, unità diverse e parole perché un modello la usi bene, senza barare sulla misura finale.
# Il modello è un k-NN, già noto dal modulo 2: qui conta la preparazione.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: 20-40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("dati/abbonati.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/abbonati.csv"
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


print(f"{len(dati)} abbonati, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati
#
# Ogni riga è un abbonato. La colonna da prevedere è `rinnova` (1 se ha rinnovato). Guarda le prime righe e conta i buchi:
# `NaN` è il valore mancante di pandas.

# %%
print(dati.head())
print()
print("Valori mancanti per colonna:")
print(dati.isna().sum()[lambda s: s > 0])

# %% [markdown]
# ## Dividere per primo
#
# Prima di imparare qualunque cosa dai dati, si tengono da parte gli abbonati del test. Qui la divisione è a rotazione:
# il resto della posizione dell'abbonato diviso per 5: da 0 a 3 al training e 4 al test. Niente caso, quindi gli stessi
# numeri ogni volta.

# %%
NUMERICHE = ["eta", "mesi_abbonamento", "corse_mese", "km_medi", "reclami"]
CATEGORIE = ["zona", "studente", "usa_app"]

posto = np.arange(len(dati)) % 5
training = dati[posto < 4]
test = dati[posto == 4]

print(f"training: {len(training)} abbonati, test: {len(test)} abbonati")
print(f"Nel test rinnova il {test['rinnova'].mean():.3f}: è l'accuratezza di chi risponde sempre «rinnova».")

# %% [markdown]
# ## Tocca a te 1: i mancanti
#
# Due conti. Primo: la **mediana dell'età** del training (i `NaN` non contano), nella variabile `mediana_eta`.
# Secondo: quanti abbonati di tutto l'elenco hanno almeno un mancante tra `eta` e `km_medi`, nella variabile `righe_incomplete`.
# Sono le righe che butteresti se togliessi i buchi.

# %% esercizio-1
# Tocca a te
mediana_eta = None
righe_incomplete = None

# %%
controlla("mediana dell'età nel training", lambda: np.isclose(mediana_eta, np.nanmedian(training["eta"].to_numpy())),
          "training['eta'].median(): pandas salta da solo i NaN.")
controlla("abbonati con un mancante", lambda: righe_incomplete == len(dati) - len(dati.dropna(subset=["eta", "km_medi"])),
          "dati[['eta', 'km_medi']].isna().any(axis=1).sum()")

# %% [markdown]
# ## Riempire i buchi: imputazione
#
# `SimpleImputer` impara dal training un valore per colonna (qui la mediana) e lo mette al posto dei `NaN`.
# Si addestra con `fit` sul **solo training**, poi si applica con `transform` a training e test.

# %%
from sklearn.impute import SimpleImputer

riempi = SimpleImputer(strategy="median").fit(training[NUMERICHE])
Xtr = riempi.transform(training[NUMERICHE])
Xte = riempi.transform(test[NUMERICHE])

print("Mediane imparate dal training:")
for nome, m in zip(NUMERICHE, riempi.statistics_):
    print(f"  {nome}: {m}")
print(f"Mancanti rimasti: {np.isnan(Xtr).sum() + np.isnan(Xte).sum()}")

# %% [markdown]
# ## Quando le unità comandano
#
# Il k-NN guarda le distanze. Guarda quanto sono diverse le deviazioni standard delle cinque colonne numeriche:
# nella distanza grezza le colonne con i numeri più grandi decidono quasi da sole.

# %%
etichette = ["età", "mesi", "corse/mese", "km medi", "reclami"]
plt.bar(etichette, Xtr.std(axis=0))
plt.xlabel("feature numeriche degli abbonati")
plt.ylabel("deviazione standard (unità della feature)")
plt.show()

# %% [markdown]
# ## Tocca a te 2: standardizzare a mano
#
# Standardizza la colonna `corse_mese`: $z = \frac{x - \mu}{\sigma}$, con $\mu$ e $\sigma$ calcolati **sul training**
# e usati uguali per il test. Attenzione alla deviazione: la standardizzazione usa $m$ al denominatore (`ddof=0`),
# mentre il `.std()` di pandas usa $m - 1$ se non glielo dici.
#
# Scrivi i risultati in `corse_z_training` e `corse_z_test`.

# %% esercizio-2
# Tocca a te
corse_z_training = None
corse_z_test = None

# %%
from sklearn.preprocessing import StandardScaler

_scalatore = StandardScaler().fit(training[["corse_mese"]])
controlla("corse_mese standardizzate, training",
          lambda: np.allclose(np.asarray(corse_z_training, dtype=float), _scalatore.transform(training[["corse_mese"]]).ravel()),
          "media = training['corse_mese'].mean(); sigma = training['corse_mese'].std(ddof=0); (colonna - media) / sigma")
controlla("corse_mese standardizzate, test",
          lambda: np.allclose(np.asarray(corse_z_test, dtype=float), _scalatore.transform(test[["corse_mese"]]).ravel()),
          "Per il test usa la media e la sigma del TRAINING, non quelle del test.")

# %% [markdown]
# ## Il k-NN senza scalare
#
# La funzione `accuratezza` addestra un k-NN con $k = 15$ (non scelto: è lo stesso in tutti i confronti) sul training
# e misura la quota di abbonati del test che prevede bene. Prima prova: le cinque colonne riempite, ma non scalate.

# %%
from sklearn.neighbors import KNeighborsClassifier


def accuratezza(X_training, X_test, k=15):
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_training, training["rinnova"])
    return knn.score(X_test, test["rinnova"])


acc_grezzi = accuratezza(Xtr, Xte)
print(f"Senza scalare: {acc_grezzi:.3f}")

# %% [markdown]
# ## Tocca a te 3: il k-NN standardizzato
#
# Standardizza `Xtr` e `Xte` con uno `StandardScaler` imparato sul **solo training**, poi calcola l'accuratezza con la
# funzione `accuratezza`. Scrivila in `acc_standard`.

# %% esercizio-3
# Tocca a te
acc_standard = None

# %%
_mu, _sigma = Xtr.mean(axis=0), Xtr.std(axis=0)
controlla("accuratezza con la standardizzazione",
          lambda: np.isclose(acc_standard, accuratezza((Xtr - _mu) / _sigma, (Xte - _mu) / _sigma)),
          "scalatore = StandardScaler().fit(Xtr); poi accuratezza(scalatore.transform(Xtr), scalatore.transform(Xte))")
if acc_standard is not None:
    print(f"Senza scalare: {acc_grezzi:.3f} · standardizzato: {acc_standard:.3f}")

# %% [markdown]
# ## Il leakage, in due modi
#
# Primo, in piccolo: quattro giorni di training a 8, 10, 12 e 14 °C e un giorno di test a 30 °C.
# Con le cifre del solo training il giorno strano risulta lontanissimo; se la media include anche lui, no.

# %%
temp_training = np.array([8.0, 10.0, 12.0, 14.0])
z_corretto = (30 - temp_training.mean()) / temp_training.std()
tutti_e_cinque = np.append(temp_training, 30.0)
z_con_fuga = (30 - tutti_e_cinque.mean()) / tutti_e_cinque.std()
print(f"z del giorno di test, con le cifre del solo training: {z_corretto:.2f}")
print(f"z del giorno di test, con le cifre di tutti e cinque: {z_con_fuga:.2f}")

# %% [markdown]
# Secondo, sugli abbonati: imputazione e standardizzazione fatte su **tutti** i 1200, poi la stessa divisione.
# Guarda se il numero cambia. Se non cambia, non vuol dire che la fuga non esista: vuol dire che con 960 righe
# il test sposta poco media e deviazione.

# %%
X_fuga = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(dati[NUMERICHE]))
acc_fuga = accuratezza(X_fuga[posto < 4], X_fuga[posto == 4])
print(f"Con la fuga di informazioni: {acc_fuga:.3f}")
if acc_standard is not None:
    print(f"Senza fuga: {acc_standard:.3f}")

# %% [markdown]
# ## Tocca a te 4: la zona in one-hot
#
# La `zona` è una parola. Trasformala in colonne 0/1 con `OneHotEncoder`, imparato sul training, e scrivi il risultato
# per gli abbonati del training in `zona_onehot`: dovrebbe avere una colonna per zona. Il parametro `sparse_output=False`
# fa restituire una matrice normale.

# %% esercizio-4
from sklearn.preprocessing import OneHotEncoder

# Tocca a te
zona_onehot = None

# %%
controlla("zona in one-hot",
          lambda: np.array_equal(np.asarray(zona_onehot, dtype=float), pd.get_dummies(training["zona"]).to_numpy(dtype=float)),
          "codifica = OneHotEncoder(sparse_output=False).fit(training[['zona']]); poi codifica.transform(training[['zona']])")
if zona_onehot is not None:
    print("Forma:", np.asarray(zona_onehot).shape, "· una riga:", np.asarray(zona_onehot)[0])

# %% [markdown]
# ## Tocca a te 5: la pipeline
#
# Metti tutto in fila: le colonne numeriche con imputazione (mediana) e standardizzazione, le categorie
# `CATEGORIE` con `OneHotEncoder(handle_unknown="ignore")`, poi il k-NN con $k = 15$. Si fa con `ColumnTransformer`,
# `make_pipeline` e un solo `fit` sul training.
#
# Chiama `modello` la pipeline e scrivi la sua accuratezza sul test in `acc_pipeline`.

# %% esercizio-5
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

# Tocca a te
modello = None
acc_pipeline = None

# %%
def _accuratezza_pipeline_a_mano():
    mediane = training[NUMERICHE].median()
    n_tr, n_te = training[NUMERICHE].fillna(mediane), test[NUMERICHE].fillna(mediane)
    mu, sigma = n_tr.mean(), n_tr.std(ddof=0)
    categorie = pd.get_dummies(dati[CATEGORIE]).astype(float)
    X_tr = np.hstack([((n_tr - mu) / sigma).to_numpy(), categorie[posto < 4].to_numpy()])
    X_te = np.hstack([((n_te - mu) / sigma).to_numpy(), categorie[posto == 4].to_numpy()])
    return accuratezza(X_tr, X_te)


controlla("pipeline completa",
          lambda: np.isclose(acc_pipeline, _accuratezza_pipeline_a_mano()) and np.isclose(modello.score(test, test["rinnova"]), acc_pipeline),
          "prepara = ColumnTransformer([('numeri', make_pipeline(SimpleImputer(...), StandardScaler()), NUMERICHE), ('categorie', OneHotEncoder(...), CATEGORIE)]); poi make_pipeline(prepara, KNeighborsClassifier(...)) e fit sul training.")
if acc_pipeline is not None:
    print(f"Senza scalare, solo numeri: {acc_grezzi:.3f} · pipeline completa: {acc_pipeline:.3f}")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/03-preparare-dati.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Cambia `strategy="median"` in `"mean"` nell'imputazione: l'accuratezza cambia? Guarda le due cifre imparate per `km_medi`.
# - Rifai il confronto con e senza fuga su un training molto più piccolo (per esempio `training.iloc[::20]`, standardizzando
#   con le cifre di quei pochi abbonati o di tutti): con poche righe il test pesa di più nella media?
# - Il k-NN non impara pesi, memorizza gli abbonati. Il modulo 4 passa a un modello che impara un numero per ogni feature, la
#   regressione lineare: le feature scalate di questo notebook sono quelle che gli darai.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# mediana_eta = training["eta"].median()
# righe_incomplete = int(dati[["eta", "km_medi"]].isna().any(axis=1).sum())
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# media = training["corse_mese"].mean()
# sigma = training["corse_mese"].std(ddof=0)
# corse_z_training = (training["corse_mese"] - media) / sigma
# corse_z_test = (test["corse_mese"] - media) / sigma
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# scalatore = StandardScaler().fit(Xtr)
# acc_standard = accuratezza(scalatore.transform(Xtr), scalatore.transform(Xte))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# from sklearn.preprocessing import OneHotEncoder
#
# codifica = OneHotEncoder(sparse_output=False).fit(training[["zona"]])
# zona_onehot = codifica.transform(training[["zona"]])
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import make_pipeline
#
# prepara = ColumnTransformer([
#     ("numeri", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERICHE),
#     ("categorie", OneHotEncoder(handle_unknown="ignore"), CATEGORIE),
# ])
# modello = make_pipeline(prepara, KNeighborsClassifier(n_neighbors=15))
# modello.fit(training, training["rinnova"])
# acc_pipeline = modello.score(test, test["rinnova"])
# ```

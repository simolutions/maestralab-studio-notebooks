# %% [markdown]
# # 12 · Validazione incrociata e tuning
#
# Notebook del modulo 12 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/validazione-tuning).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026. La domanda è se un giorno sarà
# **pieno** (almeno 400 noleggi) e come si sceglie, senza ingannarsi, fino a che profondità può crescere un albero.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata attesa: 30-40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
# ## I dati, e il test chiuso in una scatola
#
# La classe da prevedere è `pieno`: 1 se il giorno ha almeno 400 noleggi. La divisione è quella del modulo 6, senza
# numeri casuali: si guarda il resto della posizione del giorno diviso per 5. I resti 0, 1 e 2 sono il **training**,
# il resto 4 è il **test**. Quelli con resto 3 qui non servono: la validazione incrociata ne prende il posto, dentro il training.
#
# Il test è in una variabile, `test`, e **non si tocca fino all'ultimo Tocca a te**.

# %%
dati["pieno"] = (dati["noleggi"] >= 400).astype(int)
posto = np.arange(len(dati)) % 5
training = dati[posto < 3]
test = dati[posto == 4]
FEATURE = ["temperatura", "pioggia"]

y_training = training["pieno"]
print(f"training: {len(training)} giorni, {y_training.sum()} pieni ({y_training.mean():.1%})")
print(f"test: {len(test)} giorni, chiuso")

# %% [markdown]
# ## Un solo insieme di validazione non basta
#
# Dividiamo il training in cinque gruppi (**fold**) con `StratifiedKFold`. Per ogni gruppo addestriamo un albero di
# profondità 1 sugli altri quattro e lo misuriamo sul quinto. Il punteggio è l'**accuratezza**: la quota di giorni
# classificati giusti.

# %%
cinque = StratifiedKFold(n_splits=5)
punteggi_uno = []
for indici_training, indici_validazione in cinque.split(training[FEATURE], y_training):
    albero = DecisionTreeClassifier(max_depth=1, random_state=0)
    albero.fit(training[FEATURE].iloc[indici_training], y_training.iloc[indici_training])
    punteggi_uno.append(albero.score(training[FEATURE].iloc[indici_validazione], y_training.iloc[indici_validazione]))

print("profondità 1, un punteggio per fold:", np.round(punteggi_uno, 3))
print(f"da {min(punteggi_uno):.3f} a {max(punteggi_uno):.3f}: lo stesso modello sembra pessimo o perfetto, secondo il gruppo che valida")

# %% [markdown]
# ## Tocca a te 1: `cross_val_score`
#
# Quel ciclo si scrive in una riga. Usa `cross_val_score` per l'albero di **profondità 4** (con `random_state=0`), sullo stesso
# training e con gli stessi fold `cinque`. Scrivi i cinque punteggi nell'array `punteggi_albero`.

# %% esercizio-1
albero_quattro = DecisionTreeClassifier(max_depth=4, random_state=0)

# Tocca a te: cross_val_score(modello, feature, etichetta, cv=...)
punteggi_albero = None

# %%
def _punteggi_albero_veri():
    veri = []
    for a, v in cinque.split(training[FEATURE], y_training):
        m = DecisionTreeClassifier(max_depth=4, random_state=0).fit(training[FEATURE].iloc[a], y_training.iloc[a])
        veri.append(m.score(training[FEATURE].iloc[v], y_training.iloc[v]))
    return veri


controlla("cinque punteggi con cross_val_score", lambda: np.allclose(punteggi_albero, _punteggi_albero_veri()),
          "punteggi_albero = cross_val_score(albero_quattro, training[FEATURE], y_training, cv=cinque)")
if punteggi_albero is not None:
    print(f"profondità 4: media {np.mean(punteggi_albero):.3f}, deviazione tra i fold {np.std(punteggi_albero):.3f}")

# %% [markdown]
# Lo stesso per più profondità: un punto per ogni fold, e la media.

# %%
profondita = [1, 2, 3, 4, 5, 6, 8, 10]
per_profondita = [cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), training[FEATURE], y_training, cv=cinque) for d in profondita]

for d, punteggi in zip(profondita, per_profondita):
    plt.scatter([d] * 5, punteggi, color="C0", alpha=0.6, s=18)
plt.plot(profondita, [p.mean() for p in per_profondita], color="C1", marker="o", label="media dei cinque fold")
plt.xlabel("profondità massima dell'albero")
plt.ylabel("accuratezza sul fold di validazione")
plt.legend()
plt.show()

# %% [markdown]
# ## Fold stratificati, e perché
#
# I giorni sono in ordine di data. Se i fold sono blocchi di giorni consecutivi (`KFold`), ogni fold è un pezzo di
# calendario: uno è quasi tutto d'inverno, un altro quasi tutto d'estate.

# %% [markdown]
# ## Tocca a te 2: quanti giorni pieni per fold
#
# Per i fold di `KFold(n_splits=5)`, senza mescolare, conta i giorni pieni che finiscono nella validazione di ogni fold.
# Scrivi la lista di cinque numeri in `pieni_per_fold`.

# %% esercizio-2
# Tocca a te: for ... in KFold(n_splits=5).split(...) e la somma di y_training sugli indici di validazione
pieni_per_fold = None

# %%
controlla("giorni pieni per fold, senza stratificare",
          lambda: list(pieni_per_fold) == [int(p.sum()) for p in np.array_split(y_training.to_numpy(), 5)],
          "for _, v in KFold(n_splits=5).split(training): pieni_per_fold.append(y_training.iloc[v].sum())")

# %%
stratificati = [int(y_training.iloc[v].sum()) for _, v in cinque.split(training[FEATURE], y_training)]
print("pieni per fold stratificato:", stratificati)
if pieni_per_fold is not None:
    print("pieni per fold senza stratificare:", list(pieni_per_fold))

# %% [markdown]
# Anche con i fold stratificati i punteggi variano, perché ogni fold resta un periodo diverso dell'anno. Mescolare i
# giorni prima di dividerli (`shuffle=True`, con un `random_state` per non cambiare a ogni esecuzione) riduce la variabilità.
# Attenzione: per prevedere il futuro dal passato mescolare non è sempre lecito, perché si addestra con giorni successivi a
# quelli da validare.

# %%
mescolati = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
punteggi_mescolati = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=0), training[FEATURE], y_training, cv=mescolati)
print(f"profondità 4, fold in ordine: deviazione {np.std(_punteggi_albero_veri()):.3f}")
print(f"profondità 4, fold mescolati: deviazione {np.std(punteggi_mescolati):.3f}")

# %% [markdown]
# ## La ricerca a griglia
#
# La profondità e la foglia minima sono **iperparametri**: non si imparano, si scelgono provando. `GridSearchCV` prova
# tutte le combinazioni, le valuta con la validazione incrociata e alla fine riaddestra la migliore su tutto il training.
# Qui sono 8 profondità per 4 foglie minime, cioè 32 celle da 5 fold ciascuna.

# %%
GRIGLIA_ALBERO = {"max_depth": [1, 2, 3, 4, 5, 6, 8, 10], "min_samples_leaf": [1, 5, 10, 20]}

# %% [markdown]
# ## Tocca a te 3: la griglia sull'albero
#
# Crea `ricerca_albero`, un `GridSearchCV` su `DecisionTreeClassifier(random_state=0)` con `GRIGLIA_ALBERO` e `cv=cinque`,
# e addestralo (`fit`) sul training. Poi scrivi in `cella_migliore` il dizionario della combinazione scelta (`best_params_`).

# %% esercizio-3
# Tocca a te
ricerca_albero = None
cella_migliore = None

# %%
def _medie_vere():
    medie = {}
    for profondita in GRIGLIA_ALBERO["max_depth"]:
        for foglia in GRIGLIA_ALBERO["min_samples_leaf"]:
            modello = DecisionTreeClassifier(max_depth=profondita, min_samples_leaf=foglia, random_state=0)
            medie[(profondita, foglia)] = cross_val_score(modello, training[FEATURE], y_training, cv=cinque).mean()
    return medie


controlla("la griglia è stata addestrata sul training", lambda: ricerca_albero.n_features_in_ == 2 and len(ricerca_albero.cv_results_["params"]) == 32,
          "ricerca_albero = GridSearchCV(DecisionTreeClassifier(random_state=0), GRIGLIA_ALBERO, cv=cinque) e poi ricerca_albero.fit(training[FEATURE], y_training)")
controlla("la cella migliore", lambda: (lambda m: cella_migliore == dict(zip(["max_depth", "min_samples_leaf"], max(m, key=m.get))))(_medie_vere()),
          "cella_migliore = ricerca_albero.best_params_")

# %%
if ricerca_albero is not None:
    risultati = pd.DataFrame(ricerca_albero.cv_results_)
    tabella = risultati.pivot(index="param_max_depth", columns="param_min_samples_leaf", values="mean_test_score")
    print(tabella.round(3))
    scelta = risultati.iloc[ricerca_albero.best_index_]
    print(f"\ncella scelta {ricerca_albero.best_params_}: media {scelta['mean_test_score']:.3f}, deviazione {scelta['std_test_score']:.3f}")
    pari_merito = (risultati["mean_test_score"] == risultati["mean_test_score"].max()).sum()
    print(f"celle a pari merito con la migliore: {pari_merito} (si prende la prima, e a parità conviene la più semplice)")

# %% [markdown]
# Leggi la tabella per colonne: con foglia minima 20 la profondità smette di contare a un certo punto. E guarda la
# deviazione della cella scelta: le medie delle celle migliori differiscono di meno.

# %% [markdown]
# ## La ricerca casuale
#
# Con molti iperparametri la griglia diventa troppo cara. `RandomizedSearchCV` estrae un numero fisso di combinazioni
# (`n_iter`), anche da intervalli, e le valuta con gli stessi fold. Il seme (`random_state`) rende l'estrazione riproducibile.

# %%
casuale = RandomizedSearchCV(DecisionTreeClassifier(random_state=0),
                             {"max_depth": randint(1, 12), "min_samples_leaf": randint(1, 40)},
                             n_iter=10, cv=cinque, random_state=0)
casuale.fit(training[FEATURE], y_training)
print(f"addestramenti: {10 * 5} (la griglia completa: {32 * 5})")
print("migliore:", casuale.best_params_, f"media {casuale.best_score_:.3f}")

# %% [markdown]
# ## Il tuning dentro una pipeline
#
# Il k-NN ha bisogno dello scaling e, con l'umidità, anche di un'imputazione: sono numeri imparati dai dati, quindi vanno
# imparati dentro ogni fold. Una `Pipeline` passata a `cross_val_score` o a `GridSearchCV` lo fa da sola.

# %% [markdown]
# ## Tocca a te 4: una pipeline per il k-NN
#
# Con `FEATURE_KNN` (temperatura, pioggia, umidità), costruisci in `pipeline_knn` una pipeline con tre passi:
# `SimpleImputer(strategy="median")`, `StandardScaler()` e `KNeighborsClassifier(n_neighbors=25)`.
# Poi scrivi in `punteggi_pipeline` i cinque punteggi di validazione incrociata con i fold `cinque`.

# %% esercizio-4
FEATURE_KNN = ["temperatura", "pioggia", "umidita"]

# Tocca a te
pipeline_knn = None
punteggi_pipeline = None

# %%
def _punteggi_pipeline_veri():
    veri = []
    for a, v in cinque.split(training[FEATURE_KNN], y_training):
        Xa, Xv = training[FEATURE_KNN].iloc[a], training[FEATURE_KNN].iloc[v]
        mediane = Xa.median()
        Xa, Xv = Xa.fillna(mediane), Xv.fillna(mediane)
        media, deviazione = Xa.mean(), Xa.std(ddof=0)
        modello = KNeighborsClassifier(n_neighbors=25).fit((Xa - media) / deviazione, y_training.iloc[a])
        veri.append(modello.score((Xv - media) / deviazione, y_training.iloc[v]))
    return veri


controlla("la pipeline ha imputazione, scaling e k-NN",
          lambda: [type(p).__name__ for _, p in pipeline_knn.steps] == ["SimpleImputer", "StandardScaler", "KNeighborsClassifier"],
          "pipeline_knn = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), KNeighborsClassifier(n_neighbors=25))")
controlla("punteggi della pipeline", lambda: np.allclose(punteggi_pipeline, _punteggi_pipeline_veri()),
          "punteggi_pipeline = cross_val_score(pipeline_knn, training[FEATURE_KNN], y_training, cv=cinque)")
if punteggi_pipeline is not None:
    print(f"k = 25 con la pipeline: media {np.mean(punteggi_pipeline):.3f}, deviazione {np.std(punteggi_pipeline):.3f}")

# %% [markdown]
# Ora la stessa cosa **sbagliata**: imputare e standardizzare tutto il training prima di dividere in fold. Ogni fold di
# validazione ha contribuito a calcolare la media con cui viene poi misurato (leakage, modulo 3). Confronta anche con
# nessuno scaling.

# %%
mediane = training[FEATURE_KNN].median()
completi = training[FEATURE_KNN].fillna(mediane)
prima = (completi - completi.mean()) / completi.std(ddof=0)
sbagliato = cross_val_score(KNeighborsClassifier(n_neighbors=25), prima, y_training, cv=cinque)
senza_scaling = cross_val_score(make_pipeline(SimpleImputer(strategy="median"), KNeighborsClassifier(n_neighbors=25)),
                                training[FEATURE_KNN], y_training, cv=cinque)
print(f"scaler imparato su tutto il training (leakage): {sbagliato.mean():.3f}")
print(f"senza scaling:                                  {senza_scaling.mean():.3f}")
if punteggi_pipeline is not None:
    print(f"pipeline giusta:                                {np.mean(punteggi_pipeline):.3f}")

# %% [markdown]
# Il leakage qui costa pochissimo, meno della deviazione tra i fold: ma non c'è modo di saperlo prima, e con la pipeline
# giusta non costa niente. Lo scaling, invece, vale parecchi punti.

# %% [markdown]
# ## Tocca a te 5: il test, una volta sola
#
# La cella migliore è scelta, il test non è mai stato toccato. Apri il test **una sola volta**: calcola in `accuratezza_test`
# l'accuratezza di `ricerca_albero` (che ha già riaddestrato la combinazione migliore su tutto il training) sui giorni di `test`.
# Poi scrivi in `giorni_sbagliati` quanti giorni del test sbaglia.

# %% esercizio-5
# Tocca a te
accuratezza_test = None
giorni_sbagliati = None

# %%
def _test_vero():
    cella = max(_medie_vere().items(), key=lambda kv: kv[1])[0]
    m = DecisionTreeClassifier(max_depth=cella[0], min_samples_leaf=cella[1], random_state=0).fit(training[FEATURE], y_training)
    return (m.predict(test[FEATURE]) != test["pieno"]).sum(), m.score(test[FEATURE], test["pieno"])


controlla("accuratezza sul test", lambda: np.isclose(accuratezza_test, _test_vero()[1]),
          "accuratezza_test = ricerca_albero.score(test[FEATURE], test['pieno'])")
controlla("giorni sbagliati sul test", lambda: giorni_sbagliati == _test_vero()[0],
          "giorni_sbagliati = len(test) - round(accuratezza_test * len(test))")
if accuratezza_test is not None:
    print(f"accuratezza sul test: {accuratezza_test:.3f}. Un solo giorno di test sposta l'accuratezza di {100 / len(test):.1f} punti.")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/12-validazione-tuning.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Ripeti la ricerca con `RepeatedStratifiedKFold` (cinque fold ripetuti tre volte con semi diversi): la cella scelta cambia?
# - Aggiungi `umidita` all'albero dopo un `SimpleImputer`, dentro una pipeline: la cella migliore e la sua deviazione cambiano?
# - Un albero è solo uno dei modelli del confronto: nel modulo 13 si passa a quello che si fa quando le colonne sono troppe, con la PCA.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# albero_quattro = DecisionTreeClassifier(max_depth=4, random_state=0)
#
# punteggi_albero = cross_val_score(albero_quattro, training[FEATURE], y_training, cv=cinque)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# pieni_per_fold = []
# for _, indici_validazione in KFold(n_splits=5).split(training):
#     pieni_per_fold.append(int(y_training.iloc[indici_validazione].sum()))
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# ricerca_albero = GridSearchCV(DecisionTreeClassifier(random_state=0), GRIGLIA_ALBERO, cv=cinque)
# ricerca_albero.fit(training[FEATURE], y_training)
#
# cella_migliore = ricerca_albero.best_params_
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# FEATURE_KNN = ["temperatura", "pioggia", "umidita"]
#
# pipeline_knn = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=25))
# punteggi_pipeline = cross_val_score(pipeline_knn, training[FEATURE_KNN], y_training, cv=cinque)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# accuratezza_test = ricerca_albero.score(test[FEATURE], test["pieno"])
# giorni_sbagliati = len(test) - round(accuratezza_test * len(test))
# ```

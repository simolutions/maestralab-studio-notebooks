# %% [markdown]
# # 16 · Progetto end-to-end
#
# Notebook del modulo 16 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/progetto).
#
# Usa i dati di *Borgofranco in bici*: i 1200 abbonati a fine 2026 e se hanno rinnovato. La domanda di chi gestisce il
# servizio è **chi chiamare prima**, tra chi rischia di non rinnovare. Qui non c'è un algoritmo nuovo: si rifà tutto il
# percorso del corso, dalla domanda alla stima finale, e si scrivono i numeri da mettere in una relazione.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata attesa: 35-45 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
# ## 1. La domanda, la metrica, i dati divisi
#
# Chi gestisce il servizio ha tempo per telefonare a **50 abbonati** e vuole chiamare chi ha più probabilità di **non**
# rinnovare. Quindi l'etichetta è `non_rinnova` (1 se non ha rinnovato), e conta l'**ordine**: chi sta in cima alla lista.
# Per questo la metrica con cui si confrontano i modelli è l'**AUC** (modulo 9): non dipende da una soglia e misura
# proprio quanto bene il modello mette in cima chi non rinnova.
#
# La divisione è quella dei moduli 8 e 9, senza numeri casuali: il resto della posizione diviso per 5. I resti 0, 1, 2 e 3
# sono lo **sviluppo** (si impara e si sceglie qui, con la validazione incrociata), il resto 4 è il **test**, chiuso
# in una variabile fino all'ultimo Tocca a te.

# %%
dati["non_rinnova"] = 1 - dati["rinnova"]
posto = np.arange(len(dati)) % 5
sviluppo = dati[posto < 4]
test = dati[posto == 4]

NUMERI = ["eta", "mesi_abbonamento", "corse_mese", "km_medi", "reclami"]
CATEGORIE = ["zona", "studente", "usa_app"]
FEATURE = NUMERI + CATEGORIE

X_sviluppo, y_sviluppo = sviluppo[FEATURE], sviluppo["non_rinnova"]
X_test, y_test = test[FEATURE], test["non_rinnova"]

print(f"sviluppo: {len(sviluppo)} abbonati, {y_sviluppo.sum()} non rinnovano ({y_sviluppo.mean():.1%})")
print(f"test: {len(test)} abbonati, chiuso")
print("mancanti nello sviluppo:", dict(X_sviluppo[NUMERI].isna().sum()[lambda s: s > 0]))

# %% [markdown]
# ## Tocca a te 1: il modello che non sa niente
#
# Prima di ogni modello serve un riferimento. Scrivi in `accuratezza_sempre_rinnova` l'accuratezza di chi dice
# "rinnova" a **tutti** gli abbonati dello sviluppo (cioè prevede `non_rinnova = 0` per ogni riga), come numero tra 0 e 1.
# Poi scrivi in `trovati_a_caso` quanti non rinnovanti ti aspetti tra 50 abbonati chiamati **a caso**.

# %% esercizio-1
# Tocca a te: confronta la previsione "sempre 0" con y_sviluppo; poi usa la quota di non rinnovanti
accuratezza_sempre_rinnova = None
trovati_a_caso = None

# %%
controlla("accuratezza di chi dice sempre rinnova", lambda: np.isclose(accuratezza_sempre_rinnova, np.mean(y_sviluppo.to_numpy() == 0)),
          "accuratezza_sempre_rinnova = (y_sviluppo == 0).mean()")
controlla("non rinnovanti attesi chiamando a caso", lambda: np.isclose(trovati_a_caso, 50 * y_sviluppo.mean()),
          "trovati_a_caso = 50 * y_sviluppo.mean()")
if accuratezza_sempre_rinnova is not None and trovati_a_caso is not None:
    print(f"Chi non sa niente ha accuratezza {accuratezza_sempre_rinnova:.3f} e trova {trovati_a_caso:.1f} non rinnovanti su 50: da qui si parte.")

# %% [markdown]
# ## 2. La preparazione, dentro una pipeline
#
# Cinque colonne sono numeri (con qualche mancante in `eta` e `km_medi`) e tre sono categorie. Servono una mediana per i mancanti,
# la standardizzazione (modulo 3) e la codifica one-hot. Sono tutti numeri **imparati dai dati**: vanno imparati sul solo
# training di ogni fold, quindi dentro la pipeline, mai prima di dividere.

# %% [markdown]
# ## Tocca a te 2: la preparazione
#
# Costruisci in `preparazione` un `ColumnTransformer` con due blocchi, **in questo ordine**:
# - `"numeri"`: una pipeline con `SimpleImputer(strategy="median")` e poi `StandardScaler()`, sulle colonne `NUMERI`;
# - `"categorie"`: `OneHotEncoder(handle_unknown="ignore")`, sulle colonne `CATEGORIE`.
#
# Non serve addestrarlo: lo farà la pipeline, fold per fold.

# %% esercizio-2
# Tocca a te: ColumnTransformer([(nome, trasformazione, colonne), ...])
preparazione = None

# %%
def _matrice_vera(X):
    """La preparazione rifatta a mano con pandas, sui numeri di X: mediana, standardizzazione con N, one-hot in ordine alfabetico."""
    numeri = X[NUMERI].fillna(X[NUMERI].median())
    numeri = (numeri - numeri.mean()) / numeri.std(ddof=0)
    categorie = [pd.get_dummies(X[c], dtype=float) for c in CATEGORIE]
    return np.hstack([numeri.to_numpy()] + [c.to_numpy() for c in categorie])


def _densa(m):
    return np.asarray(m.toarray() if hasattr(m, "toarray") else m, dtype=float)


controlla("la preparazione dà 14 colonne", lambda: _densa(preparazione.fit_transform(X_sviluppo)).shape == (len(sviluppo), 14),
          "5 numeri + 5 zone + 2 (studente) + 2 (usa_app): ColumnTransformer([('numeri', Pipeline(...), NUMERI), ('categorie', OneHotEncoder(...), CATEGORIE)])")
controlla("la preparazione fa quello che serve", lambda: np.allclose(_densa(preparazione.fit_transform(X_sviluppo)), _matrice_vera(X_sviluppo)),
          "mediana e StandardScaler nel blocco 'numeri' (prima la mediana), OneHotEncoder nel blocco 'categorie', in quest'ordine")

# %% [markdown]
# Ora la preparazione e il modello stanno in un'unica catena. La funzione `costruisci` mette il modello dopo la
# preparazione: `cross_val_score` e `GridSearchCV` la riaddestrano da capo a ogni fold.

# %%
cinque = StratifiedKFold(n_splits=5)


def costruisci(modello):
    return Pipeline([("preparazione", preparazione), ("modello", modello)])


# %% [markdown]
# ## 3. Tre modelli a confronto
#
# Con le impostazioni di partenza: una logistica (`C=1`), un k-NN (`k=5`) e un albero lasciato crescere senza limiti.
# Si usano gli stessi cinque fold stratificati, e il punteggio è l'AUC di ogni fold.

# %%
if preparazione is not None:
    MODELLI = {
        "logistica": LogisticRegression(),
        "k-NN": KNeighborsClassifier(),
        "albero": DecisionTreeClassifier(random_state=0),
    }
    punteggi = {nome: cross_val_score(costruisci(m), X_sviluppo, y_sviluppo, cv=cinque, scoring="roc_auc") for nome, m in MODELLI.items()}
    for nome, p in punteggi.items():
        print(f"{nome:10s} AUC per fold {np.round(p, 3)}  media {p.mean():.3f}  deviazione {p.std():.3f}")

    sul_training = costruisci(DecisionTreeClassifier(random_state=0)).fit(X_sviluppo, y_sviluppo)
    print(f"\nl'albero senza limiti, sugli stessi dati con cui è stato addestrato: AUC {roc_auc_score(y_sviluppo, sul_training.predict_proba(X_sviluppo)[:, 1]):.3f}")

# %% [markdown]
# L'albero sul training è perfetto e in validazione scende molto: è l'overfitting del modulo 6. La logistica e il k-NN, con
# le impostazioni di partenza, sono già più stabili.

# %% [markdown]
# ## 4. Il tuning, un modello alla volta
#
# Ogni modello ha i suoi iperparametri. Si provano con la ricerca a griglia sugli stessi fold, sempre con l'AUC.
# La griglia della logistica è sul parametro `C` (in scikit-learn `C` grande = regolarizzazione **debole**).

# %%
GRIGLIA_LOGISTICA = {"modello__C": [0.001, 0.01, 0.1, 1, 10, 100]}

# %% [markdown]
# ## Tocca a te 3: la ricerca per la logistica
#
# Crea `ricerca_logistica`, un `GridSearchCV` su `costruisci(LogisticRegression())` con `GRIGLIA_LOGISTICA`, `cv=cinque` e
# `scoring="roc_auc"`, e addestralo sullo sviluppo (`X_sviluppo`, `y_sviluppo`). Poi scrivi in `C_scelto` il valore di `C`
# che ha scelto.

# %% esercizio-3
# Tocca a te: GridSearchCV(pipeline, griglia, cv=..., scoring=...) e poi .fit(...)
ricerca_logistica = None
C_scelto = None

# %%
def _pipeline_vera(modello):
    """Una pipeline fatta a parte, uguale a quella da costruire, per i controlli."""
    prep = ColumnTransformer([
        ("numeri", Pipeline([("m", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUMERI),
        ("categorie", OneHotEncoder(handle_unknown="ignore"), CATEGORIE),
    ])
    return Pipeline([("p", prep), ("m", modello)])


def _medie_vere():
    return [cross_val_score(_pipeline_vera(LogisticRegression(C=c)), X_sviluppo, y_sviluppo, cv=cinque, scoring="roc_auc").mean()
            for c in GRIGLIA_LOGISTICA["modello__C"]]


controlla("la ricerca ha provato le 6 celle", lambda: len(ricerca_logistica.cv_results_["params"]) == 6 and ricerca_logistica.scoring == "roc_auc",
          "ricerca_logistica = GridSearchCV(costruisci(LogisticRegression()), GRIGLIA_LOGISTICA, cv=cinque, scoring='roc_auc') e poi .fit(X_sviluppo, y_sviluppo)")
controlla("il C scelto", lambda: C_scelto == GRIGLIA_LOGISTICA["modello__C"][int(np.argmax(_medie_vere()))],
          "C_scelto = ricerca_logistica.best_params_['modello__C']")

# %%
if ricerca_logistica is not None:
    risultati = pd.DataFrame(ricerca_logistica.cv_results_)[["param_modello__C", "mean_test_score", "std_test_score"]]
    print(risultati.round(4).to_string(index=False))
    print("\nIl punteggio quasi non cambia: C pesa poco, su questi dati.")

# %% [markdown]
# Per gli altri due modelli la ricerca è la stessa, con le loro griglie: i vicini da 5 a 200, e l'albero con profondità e
# foglia minima (qui `random_state=0` fissa gli spareggi).

# %%
ricerche = {}
if preparazione is not None:
    ricerche = {
        "k-NN": GridSearchCV(costruisci(KNeighborsClassifier()), {"modello__n_neighbors": [5, 15, 25, 50, 100, 200]}, cv=cinque, scoring="roc_auc"),
        "albero": GridSearchCV(costruisci(DecisionTreeClassifier(random_state=0)),
                               {"modello__max_depth": [2, 3, 4, 5, 6, 8], "modello__min_samples_leaf": [1, 10, 30]}, cv=cinque, scoring="roc_auc"),
    }
    for r in ricerche.values():
        r.fit(X_sviluppo, y_sviluppo)
    if ricerca_logistica is not None:
        ricerche = {"logistica": ricerca_logistica, **ricerche}

    celle = sum(len(r.cv_results_["params"]) for r in ricerche.values())
    print(f"celle provate: {celle}, addestramenti: {celle * 5} (più uno finale per modello)\n")
    for nome, r in ricerche.items():
        i = r.best_index_
        print(f"{nome:10s} migliore {r.best_params_}  media {r.cv_results_['mean_test_score'][i]:.3f}  deviazione {r.cv_results_['std_test_score'][i]:.3f}")

# %% [markdown]
# Si legge così: la media dice chi è davanti, la deviazione dice se la distanza conta. Se la differenza tra due modelli è
# più piccola della deviazione tra i fold, con questi dati non si distinguono con sicurezza, e a parità conviene il
# modello più semplice da spiegare.

# %%
if len(ricerche) == 3:
    for nome, r in ricerche.items():
        i = r.best_index_
        medie = r.cv_results_["mean_test_score"]
        punti = [r.cv_results_[f"split{k}_test_score"][i] for k in range(5)]
        plt.scatter(punti, [nome] * 5, color="C0", alpha=0.6)
        plt.scatter([medie[i]], [nome], color="C1", marker="D", zorder=3)
    plt.xlabel("AUC sul fold di validazione (rombo = media dei cinque fold)")
    plt.show()

# %% [markdown]
# ## Tocca a te 4: la preparazione fuori dalla pipeline
#
# Adesso l'errore più comune, fatto apposta. Prepara **tutto** lo sviluppo una volta (`preparazione.fit_transform`),
# e solo dopo calcola la validazione incrociata di `LogisticRegression()` (con `C=1`, i fold `cinque` e l'AUC) sui dati già preparati.
# Scrivi la media dei cinque punteggi in `auc_con_leakage`: ogni fold di validazione ha contribuito a calcolare la mediana
# e la media con cui viene poi misurato.

# %% esercizio-4
# Tocca a te: prima fit_transform su tutto lo sviluppo, poi cross_val_score sul risultato
auc_con_leakage = None

# %%
controlla("l'AUC con la preparazione fuori dai fold",
          lambda: np.isclose(auc_con_leakage, cross_val_score(LogisticRegression(), _matrice_vera(X_sviluppo), y_sviluppo, cv=cinque, scoring="roc_auc").mean()),
          "preparati = preparazione.fit_transform(X_sviluppo); auc_con_leakage = cross_val_score(LogisticRegression(), preparati, y_sviluppo, cv=cinque, scoring='roc_auc').mean()")
if auc_con_leakage is not None and preparazione is not None:
    giusto = cross_val_score(costruisci(LogisticRegression()), X_sviluppo, y_sviluppo, cv=cinque, scoring="roc_auc").mean()
    print(f"AUC con la preparazione fuori dai fold: {auc_con_leakage:.4f}")
    print(f"AUC con la pipeline:                    {giusto:.4f}")
    print("La differenza è minuscola: il danno non si vede, ma non c'è modo di saperlo prima. Con la pipeline non costa niente.")

# %% [markdown]
# ## 5. Il test, una volta sola
#
# La scelta è fatta: tra i tre modelli, la logistica ha la media migliore e quella più semplice da spiegare, con la
# differenza dal k-NN più piccola della deviazione. Il test non ha deciso niente. `ricerca_logistica` ha già riaddestrato la
# cella scelta su **tutto** lo sviluppo, quindi si può misurare.

# %% [markdown]
# ## Tocca a te 5: aprire il test
#
# Con `ricerca_logistica` scrivi in `auc_test` l'AUC sul test, e in `trovati_nei_50` quanti dei **50 abbonati con la probabilità
# più alta di non rinnovare** (tra i 240 del test) non hanno davvero rinnovato.

# %% esercizio-5
# Tocca a te: predict_proba(X_test)[:, 1] per le probabilità; np.argsort(-p)[:50] per i 50 con la probabilità più alta
auc_test = None
trovati_nei_50 = None

# %%
def _test_vero():
    c = GRIGLIA_LOGISTICA["modello__C"][int(np.argmax(_medie_vere()))]
    p = _pipeline_vera(LogisticRegression(C=c)).fit(X_sviluppo, y_sviluppo).predict_proba(X_test)[:, 1]
    primi = np.argsort(-p, kind="stable")[:50]
    return roc_auc_score(y_test, p), int(y_test.to_numpy()[primi].sum())


controlla("AUC sul test", lambda: np.isclose(auc_test, _test_vero()[0]),
          "auc_test = ricerca_logistica.score(X_test, y_test)  (con scoring='roc_auc' score dà l'AUC)")
controlla("non rinnovanti trovati nei 50 chiamati", lambda: trovati_nei_50 == _test_vero()[1],
          "p = ricerca_logistica.predict_proba(X_test)[:, 1]; primi = np.argsort(-p)[:50]; trovati_nei_50 = y_test.to_numpy()[primi].sum()")

# %%
if auc_test is not None and trovati_nei_50 is not None:
    positivi, negativi = int(y_test.sum()), int((y_test == 0).sum())
    q1, q2 = auc_test / (2 - auc_test), 2 * auc_test**2 / (1 + auc_test)
    errore_standard = np.sqrt((auc_test * (1 - auc_test) + (positivi - 1) * (q1 - auc_test**2) + (negativi - 1) * (q2 - auc_test**2)) / (positivi * negativi))
    a_caso = 50 * y_test.mean()
    print("Per la relazione:")
    print(f"- AUC sul test: {auc_test:.3f}, con errore standard circa {errore_standard:.3f} ({positivi} non rinnovanti e {negativi} che rinnovano nel test)")
    print(f"- chiamando i 50 più a rischio ne troviamo {trovati_nei_50} ({trovati_nei_50 / 50:.0%}); a caso se ne troverebbero circa {a_caso:.1f}")
    print(f"- il guadagno sul caso (lift) è {trovati_nei_50 / a_caso:.2f}")

    p = ricerca_logistica.predict_proba(X_test)[:, 1]
    falsi, veri, _ = roc_curve(y_test, p)
    plt.plot(falsi, veri, label=f"modello finale, AUC {auc_test:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="a caso")
    plt.xlabel("quota di chi rinnova segnalato per sbaglio")
    plt.ylabel("quota di chi non rinnova trovato")
    plt.legend()
    plt.show()

# %% [markdown]
# Il test dice una sola cosa, una volta: da qui in poi, se cambi qualcosa guardando questo numero, il test è diventato una
# validazione e te ne servirebbe un altro.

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


ATTESI = 9
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/16-progetto.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Aggiungi una Random Forest (modulo 11) al confronto, con `random_state=0`: supera la logistica? E la differenza è più grande della deviazione tra i fold?
# - Sostituisci l'AUC con la precisione nei primi 50 dentro la validazione incrociata (con `make_scorer`): la scelta del modello cambia?
# - La logistica che hai appena scelto è, dentro, un neurone con una sigmoide: il corso sulle reti neurali parte da qui, con la stessa struttura di progetto (divisione, pipeline, validazione, test una volta).

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# accuratezza_sempre_rinnova = (y_sviluppo == 0).mean()
# trovati_a_caso = 50 * y_sviluppo.mean()
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# preparazione = ColumnTransformer([
#     ("numeri", Pipeline([("mediana", SimpleImputer(strategy="median")), ("scala", StandardScaler())]), NUMERI),
#     ("categorie", OneHotEncoder(handle_unknown="ignore"), CATEGORIE),
# ])
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# ricerca_logistica = GridSearchCV(costruisci(LogisticRegression()), GRIGLIA_LOGISTICA, cv=cinque, scoring="roc_auc")
# ricerca_logistica.fit(X_sviluppo, y_sviluppo)
#
# C_scelto = ricerca_logistica.best_params_["modello__C"]
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# preparati = preparazione.fit_transform(X_sviluppo)
# auc_con_leakage = cross_val_score(LogisticRegression(), preparati, y_sviluppo, cv=cinque, scoring="roc_auc").mean()
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# auc_test = ricerca_logistica.score(X_test, y_test)
#
# p = ricerca_logistica.predict_proba(X_test)[:, 1]
# primi = np.argsort(-p)[:50]
# trovati_nei_50 = int(y_test.to_numpy()[primi].sum())
# ```

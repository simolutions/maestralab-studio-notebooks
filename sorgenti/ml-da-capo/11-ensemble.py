# %% [markdown]
# # 11 · Metodi ensemble
#
# Notebook del modulo 11 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/ensemble).
#
# Usa i giorni di noleggio di *Borgofranco in bici*: chi gestisce il servizio vuole sapere se un giorno sarà **pieno**
# (almeno 400 noleggi). Un albero decisionale da solo è instabile: qui metti insieme molti alberi, con il voto
# (bagging e Random Forest) e con la correzione degli errori (AdaBoost e gradient boosting).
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
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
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
# ## I dati: quali giorni sono pieni
#
# Un giorno è **pieno** se ha almeno 400 noleggi: è l'etichetta (1 = pieno, 0 = no). Le feature sono la
# temperatura, la pioggia e l'umidità. L'umidità manca in qualche giorno: la sostituiamo con la **mediana**
# del training (modulo 3), imparata solo sul training.
#
# Dividiamo i giorni **per posizione**, senza caso, come negli altri moduli: il resto della divisione per 5
# vale 0, 1 o 2 per il training, 3 per la validazione. Il resto 4 è il test: qui non lo apriamo.

# %%
dati["pieno"] = (dati["noleggi"] >= 400).astype(int)
FEATURE = ["temperatura", "pioggia", "umidita"]

posto = np.arange(len(dati)) % 5
training = dati[posto < 3]
validazione = dati[posto == 3]

imputatore = SimpleImputer(strategy="median").fit(training[FEATURE])
X_training = imputatore.transform(training[FEATURE])
X_validazione = imputatore.transform(validazione[FEATURE])
y_training = training["pieno"].to_numpy()
y_validazione = validazione["pieno"].to_numpy()

print(f"training: {len(training)} giorni, di cui pieni {y_training.mean():.1%}")
print(f"validazione: {len(validazione)} giorni, di cui pieni {y_validazione.mean():.1%}")
print(f"dire sempre 'pieno' darebbe un'accuratezza di {y_validazione.mean():.3f} sulla validazione")

# %% [markdown]
# ## Un albero solo
#
# Un albero senza limiti (modulo 10) continua a dividere finché ogni foglia è pura: sul training non sbaglia
# quasi mai. Ma sui giorni nuovi?

# %%
albero = DecisionTreeClassifier(random_state=0).fit(X_training, y_training)
print(f"albero pieno: profondità {albero.get_depth()}, {albero.get_n_leaves()} foglie")
print(f"  accuratezza training {albero.score(X_training, y_training):.3f}, validazione {albero.score(X_validazione, y_validazione):.3f}")

piccolo = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_training, y_training)
print(f"albero con un solo taglio: training {piccolo.score(X_training, y_training):.3f}, validazione {piccolo.score(X_validazione, y_validazione):.3f}")

# %% [markdown]
# ## Il bootstrap
#
# Per avere alberi diversi, ognuno vede un campione diverso: si estraggono $m$ giorni **con reinserimento**
# dai $m$ del training. Alcuni escono più volte, altri mai. Su sei giorni, numerati da 0 a 5:

# %%
piccolo_rng = np.random.default_rng(3)
estratti = piccolo_rng.integers(0, 6, size=6)
print("giorni estratti:", estratti)
print("giorni mai estratti (fuori dal sacco):", sorted(set(range(6)) - set(estratti)))

# %% [markdown]
# ## Tocca a te 1: la quota fuori dal sacco
#
# Fai un bootstrap del training: estrai `n` indici tra 0 e `n - 1` con `rng.integers(0, n, size=n)` e scrivili in `indici`.
# Poi calcola la **quota di giorni mai estratti**, un numero tra 0 e 1, e scrivila in `quota_fuori`.
#
# Il modulo ti ha detto quanto dovrebbe venire per $m$ grande: controlla che sia vicino.

# %% esercizio-1
n = len(y_training)
rng = np.random.default_rng(0)

# Tocca a te
indici = None
quota_fuori = None

# %%
controlla("un bootstrap del training", lambda: len(indici) == n and indici.min() >= 0 and indici.max() < n,
          "indici = rng.integers(0, n, size=n): n estrazioni con reinserimento.")
controlla("quota di giorni fuori dal sacco",
          lambda: np.isclose(quota_fuori, len(set(range(n)) - set(indici.tolist())) / n) and abs(quota_fuori - 1 / np.e) < 0.05,
          "I giorni mai estratti sono quelli che non compaiono in indici: n - len(np.unique(indici)). Dividi per n.")
if quota_fuori is not None:
    print(f"fuori dal sacco: {quota_fuori:.3f} (il limite teorico è {1 / np.e:.3f})")

# %% [markdown]
# ## Il bagging a mano
#
# Ora mettiamo insieme venticinque alberi, ognuno addestrato su un bootstrap diverso e con tutte le feature, e
# facciamo votare. Guarda quanto sono diversi i singoli alberi e quanto vale il voto.

# %%
rng_bagging = np.random.default_rng(0)
n_alberi = 25
accuratezze_singole = []
voti = np.zeros(len(y_validazione))

for _ in range(n_alberi):
    scelti = rng_bagging.integers(0, len(y_training), size=len(y_training))
    singolo = DecisionTreeClassifier(random_state=0).fit(X_training[scelti], y_training[scelti])
    previsti = singolo.predict(X_validazione)
    accuratezze_singole.append(np.mean(previsti == y_validazione))
    voti += previsti

voto_maggioranza = (voti > n_alberi / 2).astype(int)
print(f"alberi singoli: da {min(accuratezze_singole):.3f} a {max(accuratezze_singole):.3f}, in media {np.mean(accuratezze_singole):.3f}")
print(f"voto di {n_alberi} alberi: {np.mean(voto_maggioranza == y_validazione):.3f}")

# %% [markdown]
# ## Tocca a te 2: una foresta
#
# Una **Random Forest** fa lo stesso lavoro, con una differenza: a ogni nodo ogni albero guarda solo
# alcune feature, scelte a caso. Addestra una `RandomForestClassifier` di 100 alberi (`random_state=0`)
# sul training e scrivila in `foresta`. Poi scrivi in `accuratezza_foresta` la sua accuratezza sulla validazione.

# %% esercizio-2
# Tocca a te
foresta = None
accuratezza_foresta = None

# %%
controlla("foresta di 100 alberi",
          lambda: len(foresta.estimators_) == 100 and foresta.n_features_in_ == 3 and foresta.score(X_training, y_training) > 0.95,
          "foresta = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_training, y_training)")
controlla("accuratezza della foresta sulla validazione",
          lambda: np.isclose(accuratezza_foresta, np.mean(foresta.predict(X_validazione) == y_validazione)),
          "accuratezza_foresta = foresta.score(X_validazione, y_validazione)")
if accuratezza_foresta is not None:
    print(f"albero pieno: {albero.score(X_validazione, y_validazione):.3f} · foresta: {accuratezza_foresta:.3f}")

# %% [markdown]
# ## Quanti alberi servono
#
# Aggiungere alberi non fa overfitting: l'accuratezza cresce e poi si stabilizza. Guarda la curva
# (sono differenze di pochi giorni su 146: non fidarti dei dettagli).

# %%
quanti = [1, 2, 5, 10, 25, 50, 100, 200, 300]
curva = [RandomForestClassifier(n_estimators=q, random_state=0).fit(X_training, y_training).score(X_validazione, y_validazione) for q in quanti]

plt.plot(quanti, curva, marker="o", label="foresta")
plt.axhline(albero.score(X_validazione, y_validazione), color="C1", linestyle="--", label="albero pieno")
plt.xscale("log")
plt.xlabel("numero di alberi")
plt.ylabel("accuratezza sulla validazione")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 3: fuori dal sacco e importanza
#
# I giorni che un albero non ha mai visto servono da validazione gratuita: è l'errore **fuori dal sacco**.
# Addestra una foresta di 300 alberi (`random_state=0`) con `oob_score=True`, chiamala `foresta_oob`,
# e scrivi in `oob` la sua accuratezza fuori dal sacco (l'attributo `oob_score_`).
#
# Poi scrivi in `piu_importante` il **nome** della feature con l'importanza più alta (`feature_importances_`).

# %% esercizio-3
# Tocca a te
foresta_oob = None
oob = None
piu_importante = None

# %%
def _oob_vero():
    p = foresta_oob.oob_decision_function_
    ok = ~np.isnan(p).any(axis=1)
    return np.mean(p[ok].argmax(axis=1) == y_training[ok])


controlla("accuratezza fuori dal sacco", lambda: foresta_oob.oob_score and np.isclose(oob, _oob_vero()),
          "foresta_oob = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(...); oob = foresta_oob.oob_score_")
controlla("feature più importante",
          lambda: piu_importante == FEATURE[int(np.argmax(np.mean([a.feature_importances_ for a in foresta_oob.estimators_], axis=0)))],
          "FEATURE[np.argmax(foresta_oob.feature_importances_)] dà il nome della feature con l'importanza più alta.")

# %%
if foresta_oob is not None:
    print(f"fuori dal sacco: {oob:.3f} · validazione: {foresta_oob.score(X_validazione, y_validazione):.3f}")
    for nome, imp in zip(FEATURE, foresta_oob.feature_importances_):
        print(f"  importanza di {nome}: {imp:.2f}")
    print("Attenzione: l'importanza dice quanto la feature serve al modello, non che sia la causa dei noleggi.")

# %% [markdown]
# ## AdaBoost: i giorni sbagliati pesano di più
#
# Il **boosting** costruisce gli alberi uno dopo l'altro. **AdaBoost** parte da alberi piccoli (un solo taglio) e,
# dopo ogni albero, aumenta il peso dei giorni che ha sbagliato: il prossimo albero deve occuparsi di quelli.
# Ogni albero vota con un peso $\alpha$ tanto più grande quanto meno sbaglia.

# %% [markdown]
# ## Tocca a te 4: un passo di gradient boosting
#
# Il **gradient boosting** per la regressione fa una cosa semplice: parte dalla media, e a ogni passo un albero
# piccolo impara i **residui**, cioè quello che manca. Qui prevedi i `noleggi` dalla sola `temperatura`.
# Fai il primo passo a mano, con learning rate `eta = 0.3` e un albero di profondità 1:
#
# 1. `residui`: noleggi veri meno la media del training;
# 2. `albero_residui`: un `DecisionTreeRegressor(max_depth=1)` addestrato sui residui;
# 3. `previsione_1`: media + `eta` per la stima dell'albero, sui giorni di training;
# 4. `rmse_1`: l'RMSE di quella previsione sui giorni di **validazione**.

# %% esercizio-4
from sklearn.tree import DecisionTreeRegressor

x_t = training[["temperatura"]]
y_t = training["noleggi"]
x_v = validazione[["temperatura"]]
y_v = validazione["noleggi"]
eta = 0.3
media_training = y_t.mean()

# Tocca a te
residui = None
albero_residui = None
previsione_1 = None
rmse_1 = None

# %%
def _gb_vero():
    return GradientBoostingRegressor(n_estimators=1, learning_rate=eta, max_depth=1, random_state=0).fit(x_t, y_t)


controlla("previsione dopo il primo albero", lambda: np.allclose(previsione_1, _gb_vero().predict(x_t)),
          "previsione_1 = media_training + eta * albero_residui.predict(x_t), con albero_residui addestrato su residui = y_t - media_training.")
controlla("RMSE sulla validazione dopo il primo albero",
          lambda: np.isclose(rmse_1, root_mean_squared_error(y_v, _gb_vero().predict(x_v))),
          "Stessa formula sulla validazione: media_training + eta * albero_residui.predict(x_v), poi root_mean_squared_error(y_v, ...).")
if rmse_1 is not None:
    print(f"RMSE di chi prevede sempre la media: {root_mean_squared_error(y_v, np.full(len(y_v), media_training)):.1f} · dopo un albero: {rmse_1:.1f}")

# %% [markdown]
# ## Troppi passi, tasso troppo alto
#
# Con `GradientBoostingRegressor` tutti i passi si fanno in una volta, e `staged_predict` dà la previsione
# dopo ogni albero. Confrontiamo tre scelte di profondità e learning rate sulla validazione: come nel modulo 6,
# il training scende sempre, la validazione no.

# %%
configurazioni = [(1, 0.3), (1, 1.0), (3, 1.0)]
for profondita, tasso in configurazioni:
    g = GradientBoostingRegressor(n_estimators=300, max_depth=profondita, learning_rate=tasso, random_state=0).fit(x_t, y_t)
    errore_validazione = [root_mean_squared_error(y_v, p) for p in g.staged_predict(x_v)]
    migliore = int(np.argmin(errore_validazione)) + 1
    plt.plot(range(1, 301), errore_validazione, label=f"profondità {profondita}, tasso {tasso}")
    print(f"profondità {profondita}, tasso {tasso}: validazione migliore al passo {migliore} ({min(errore_validazione):.1f}), al passo 300 {errore_validazione[-1]:.1f}")

plt.xlabel("numero di alberi")
plt.ylabel("RMSE sulla validazione")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 5: quanti stimatori per AdaBoost
#
# Addestra un `AdaBoostClassifier` di 200 stimatori (`random_state=0`) sul training e chiamalo `ada`.
# `staged_score(X, y)` dà l'accuratezza dopo ogni stimatore: scrivila sulla validazione in `accuratezze`
# (una lista di 200 numeri), e in `n_migliore` il numero di stimatori che la rende più alta.
# A parità, vale il primo.

# %% esercizio-5
# Tocca a te
ada = None
accuratezze = None
n_migliore = None

# %%
def _accuratezze_vere():
    voti_alberi = np.array([e.predict(X_validazione) for e in ada.estimators_])
    pesi = ada.estimator_weights_
    vere = []
    for k in range(1, len(pesi) + 1):
        punteggio = (pesi[:k, None] * np.where(voti_alberi[:k] == 1, 1, -1)).sum(axis=0)
        vere.append(np.mean((punteggio > 0).astype(int) == y_validazione))
    return np.array(vere)


controlla("AdaBoost con 200 stimatori e le sue accuratezze",
          lambda: len(ada.estimators_) == 200 and np.allclose(accuratezze, _accuratezze_vere()),
          "ada = AdaBoostClassifier(n_estimators=200, random_state=0).fit(X_training, y_training); accuratezze = list(ada.staged_score(X_validazione, y_validazione))")
controlla("numero di stimatori migliore",
          lambda: n_migliore == int(np.argmax(_accuratezze_vere())) + 1,
          "np.argmax dà la posizione (da 0) del primo massimo: aggiungi 1 per contare gli stimatori.")
if accuratezze is not None:
    print(f"migliore con {n_migliore} stimatori: {accuratezze[n_migliore - 1]:.3f}; con 200: {accuratezze[-1]:.3f}")

# %% [markdown]
# Se i controlli sono giusti, l'accuratezza di AdaBoost sale con i primi stimatori e poi, con troppi, può calare: è l'overfitting del boosting. Guarda l'intera curva:

# %%
if accuratezze is not None:
    plt.plot(range(1, 201), accuratezze)
    plt.xlabel("numero di stimatori")
    plt.ylabel("accuratezza sulla validazione")
    plt.show()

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/11-ensemble.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai la foresta con `max_features=None` (bagging puro) e poi con `bootstrap=False`: gli alberi diventano più simili? L'accuratezza cambia? Il modulo spiega perché la diversità è tutto.
# - Confronta `foresta_oob.feature_importances_` con `sklearn.inspection.permutation_importance` calcolata sulla validazione: dicono la stessa cosa? Prova a togliere la `pioggia` e guarda se l'umidità prende il suo posto.
# - Hai scelto numero di alberi, profondità e tasso guardando una sola validazione di 146 giorni: è rumorosa. Il modulo 12 mostra come sceglierli bene, con la validazione incrociata e la ricerca a griglia.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# n = len(y_training)
# rng = np.random.default_rng(0)
#
# indici = rng.integers(0, n, size=n)
# quota_fuori = (n - len(np.unique(indici))) / n
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# foresta = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_training, y_training)
# accuratezza_foresta = foresta.score(X_validazione, y_validazione)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# foresta_oob = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X_training, y_training)
# oob = foresta_oob.oob_score_
# piu_importante = FEATURE[int(np.argmax(foresta_oob.feature_importances_))]
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# from sklearn.tree import DecisionTreeRegressor
#
# x_t = training[["temperatura"]]
# y_t = training["noleggi"]
# x_v = validazione[["temperatura"]]
# y_v = validazione["noleggi"]
# eta = 0.3
# media_training = y_t.mean()
#
# residui = y_t - media_training
# albero_residui = DecisionTreeRegressor(max_depth=1).fit(x_t, residui)
# previsione_1 = media_training + eta * albero_residui.predict(x_t)
# rmse_1 = root_mean_squared_error(y_v, media_training + eta * albero_residui.predict(x_v))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# ada = AdaBoostClassifier(n_estimators=200, random_state=0).fit(X_training, y_training)
# accuratezze = list(ada.staged_score(X_validazione, y_validazione))
# n_migliore = int(np.argmax(accuratezze)) + 1
# ```

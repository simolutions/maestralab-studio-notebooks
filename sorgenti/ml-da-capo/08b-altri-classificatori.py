# %% [markdown]
# # 8b · Altri classificatori: SVM e Naive Bayes
#
# Notebook del modulo 8b (facoltativo) di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/altri-classificatori).
#
# Usa gli abbonati di *Borgofranco in bici*, con la stessa divisione del modulo 8. Dopo la regressione logistica ci sono altri due
# modi classici di separare chi rinnova da chi no: la **SVM**, che cerca la retta con il margine più largo, e il **Naive Bayes**,
# che conta e applica la regola di Bayes. Li costruisci a mano su pochi punti, poi li confronti sui dati veri.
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
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
# ## I dati e la divisione
#
# Come nel modulo 8: quattro feature (corse al mese, mesi di abbonamento, reclami, uso dell'app), etichetta `rinnova`.
# Si divide per posizione: il resto della divisione per 5 vale 0, 1 o 2 per il training, 3 per la validazione.
# Per la SVM le feature si **standardizzano sul training**; le versioni nelle unità originali le teniamo da parte: ci servono.

# %%
dati["usa_app"] = (dati["usa_app"] == "si").astype(int)
FEATURE = ["corse_mese", "mesi_abbonamento", "reclami", "usa_app"]

posto = np.arange(len(dati)) % 5
training = dati[posto < 3]
validazione = dati[posto == 3]

scalatore = StandardScaler().fit(training[FEATURE])
X_tr = scalatore.transform(training[FEATURE])
X_va = scalatore.transform(validazione[FEATURE])
y_tr = training["rinnova"].to_numpy()
y_va = validazione["rinnova"].to_numpy()

print(f"{len(y_tr)} abbonati di training, {len(y_va)} di validazione")
print(f"Dicendo sempre «rinnova» si indovina il {100 * y_va.mean():.1f}% della validazione")

# %% [markdown]
# ## SVM: otto abbonati inventati
#
# Due feature su scale confrontabili: le corse al mese in decine e i mesi di abbonamento in anni. I primi quattro punti
# non rinnovano, gli altri quattro sì. Con `C` molto grande la SVM non ammette punti dentro il margine ("margine rigido").
# Il modello ha il punteggio $z = w \cdot x + b$: `coef_` sono i pesi $w$, `intercept_` è $b$.

# %%
X_gioc = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [3, 3], [4, 3], [3, 4], [4, 4]])
y_gioc = np.array([0, 0, 0, 0, 1, 1, 1, 1])

giocattolo = SVC(kernel="linear", C=1000).fit(X_gioc, y_gioc)
w = giocattolo.coef_[0]
b = giocattolo.intercept_[0]
print("pesi w:", np.round(w, 3), " termine noto b:", round(b, 3))
print("vettori di supporto:", giocattolo.support_vectors_.tolist())

# %%
# I punti, il confine (z = 0) e i bordi del margine (z = ±1)
x1 = np.linspace(0, 5, 50)
for livello, stile in [(0, "-"), (1, ":"), (-1, ":")]:
    x2 = (livello - b - w[0] * x1) / w[1]
    plt.plot(x1, x2, "k" + stile)
plt.scatter(*X_gioc[y_gioc == 0].T, facecolors="none", edgecolors="tab:blue", label="non rinnova")
plt.scatter(*X_gioc[y_gioc == 1].T, color="tab:orange", label="rinnova")
plt.xlim(0, 5)
plt.ylim(0, 5)
plt.xlabel("corse al mese (decine)")
plt.ylabel("mesi di abbonamento (anni)")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 1: punteggio e larghezza del margine
#
# Con `w` e `b` appena trovati, calcola `punteggi`, il punteggio $w \cdot x + b$ degli otto punti (un vettore di otto numeri,
# **senza** usare `decision_function`), e `larghezza`, la larghezza del margine: $\frac{2}{\lVert w \rVert}$.
# `np.linalg.norm(w)` è la norma di $w$.

# %% esercizio-1
# Tocca a te
punteggi = None
larghezza = None

# %%
_sv = giocattolo.support_vectors_
controlla("punteggio di ogni punto", lambda: np.allclose(punteggi, giocattolo.decision_function(X_gioc)),
          "punteggi = X_gioc @ w + b: un prodotto scalare per ogni riga, più il termine noto")
controlla("larghezza del margine", lambda: np.isclose(larghezza, abs(np.dot(_sv[0] - _sv[1], w)) / np.linalg.norm(w)),
          "larghezza = 2 / np.linalg.norm(w)")
if punteggi is not None:
    print("punteggi:", np.round(punteggi, 2), " larghezza:", round(float(larghezza), 3))

# %% [markdown]
# ## La hinge loss e la log-loss
#
# Il margine morbido ammette punti dentro il margine, ma li fa pagare con la **hinge loss** $\max(0,\ 1 - s\,z)$, dove
# $s = +1$ per chi rinnova e $s = -1$ per chi no. Sotto la confrontiamo con la log-loss del modulo 8, leggendo il punteggio
# come un logit: la hinge arriva a zero e si ferma, la log-loss non è mai zero.

# %%
sz = np.linspace(-2, 3, 200)
plt.plot(sz, np.maximum(0, 1 - sz), label="hinge loss")
plt.plot(sz, np.log(1 + np.exp(-sz)), label="log-loss")
plt.axvline(1, color="gray", linestyle=":")
plt.xlabel("s · z (positivo: classe giusta)")
plt.ylabel("costo di un esempio")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 2: hinge loss e costo
#
# Quattro abbonati: `y_es = [1, 1, 0, 0]` e punteggi `z_es = [2.0, 0.3, -0.5, 0.4]`. Scrivi in `hinge` la hinge loss di ciascuno
# (un vettore di quattro numeri) e in `costo` il costo della SVM $\frac{1}{2}\lVert w \rVert^2 + C \sum \text{hinge}$ con
# `w_es = [0.6, 0.8]` e `C_es = 2`.

# %% esercizio-2
y_es = np.array([1, 1, 0, 0])
z_es = np.array([2.0, 0.3, -0.5, 0.4])
w_es = np.array([0.6, 0.8])
C_es = 2

# Tocca a te
hinge = None
costo = None

# %%
_h = [max(0.0, 1 - (1 if yy == 1 else -1) * zz) for yy, zz in zip(y_es, z_es)]
controlla("hinge loss di ogni abbonato", lambda: np.allclose(hinge, _h),
          "s = np.where(y_es == 1, 1, -1); hinge = np.maximum(0, 1 - s * z_es)")
controlla("costo della SVM", lambda: np.isclose(costo, 0.5 * sum(v * v for v in w_es) + C_es * sum(_h)),
          "costo = 0.5 * np.sum(w_es ** 2) + C_es * np.sum(hinge)")
if hinge is not None:
    print("hinge:", np.round(hinge, 2), " costo:", None if costo is None else round(float(costo), 3))

# %% [markdown]
# ## La SVM sugli abbonati veri
#
# Con `C = 1` e le quattro feature standardizzate: accuratezza in validazione, vettori di supporto e il punteggio (`decision_function`),
# che non è una probabilità. Poi la logistica del modulo 8, per confronto.

# %%
svm = SVC(kernel="linear", C=1).fit(X_tr, y_tr)
punteggio_va = svm.decision_function(X_va)
logistica = LogisticRegression(C=1).fit(X_tr, y_tr)

print(f"SVM: accuratezza di validazione {svm.score(X_va, y_va):.3f}, {len(svm.support_)} vettori di supporto su {len(y_tr)}")
print(f"Larghezza del margine: {2 / np.linalg.norm(svm.coef_[0]):.2f}")
print(f"Punteggi di validazione: da {punteggio_va.min():.2f} a {punteggio_va.max():.2f}")
print("Pesi della SVM:      ", np.round(svm.coef_[0], 2))
print("Pesi della logistica:", np.round(logistica.coef_[0], 2))

# %% [markdown]
# ## Tocca a te 3: il parametro C
#
# Per ogni `C` di `VALORI_C` addestra `SVC(kernel="linear", C=c)` sul training. Scrivi in `supporto_per_c` un dizionario
# `{C: numero di vettori di supporto}` e in `C_piu_supporto` il valore di `C` con **più** vettori di supporto.
# (Con `C` piccolo il margine è largo e molti punti ci cadono dentro.)

# %% esercizio-3
VALORI_C = [10, 1, 0.1, 0.01, 0.001]

# Tocca a te
supporto_per_c = None
C_piu_supporto = None

# %%
def _conta(c):
    modello_c = SVC(kernel="linear", C=c).fit(X_tr, y_tr)
    segno = np.where(y_tr == 1, 1, -1)
    return int(np.sum(segno * modello_c.decision_function(X_tr) <= 1 + 1e-3))


_vero = {c: _conta(c) for c in VALORI_C}
controlla("vettori di supporto per ogni C", lambda: set(supporto_per_c) == set(VALORI_C) and all(abs(supporto_per_c[c] - _vero[c]) <= 3 for c in VALORI_C),
          "len(modello_c.support_) per ogni c, messi in un dizionario {c: n}")
controlla("C con più vettori di supporto", lambda: C_piu_supporto == max(_vero, key=_vero.get),
          "max(supporto_per_c, key=supporto_per_c.get)")
if supporto_per_c is not None:
    print(supporto_per_c)

# %% [markdown]
# ## Lo scaling conta per la SVM
#
# Stesso modello, ma senza standardizzare, e poi con i mesi di abbonamento scritti in giorni (×30) invece che in mesi. Il Naive Bayes
# gaussiano, invece, non ha bisogno di scaling. Guarda i numeri: accuratezza e quanto ci mette la SVM ad addestrarsi.

# %%
import time

GRIGIO_TR = training[FEATURE].to_numpy().astype(float)
GRIGIO_VA = validazione[FEATURE].to_numpy().astype(float)
IN_GIORNI = np.array([1, 30, 1, 1])

for nome, A, B in [("standardizzate", X_tr, X_va), ("unità originali", GRIGIO_TR, GRIGIO_VA), ("mesi in giorni", GRIGIO_TR * IN_GIORNI, GRIGIO_VA * IN_GIORNI)]:
    inizio = time.time()
    m_svm = SVC(kernel="linear", C=1).fit(A, y_tr)
    secondi = time.time() - inizio
    m_nb = GaussianNB().fit(A, y_tr)
    print(f"{nome:>16}: SVM {m_svm.score(B, y_va):.3f} ({secondi:.2f} s), Naive Bayes {m_nb.score(B, y_va):.3f}")

# %% [markdown]
# ## Naive Bayes: media, varianza e prior
#
# Per fare il conto a mano usiamo due sole feature, nelle loro unità: corse al mese e mesi di abbonamento. Il Naive Bayes stima,
# per ogni classe, il **prior** (la frequenza della classe) e la media e la varianza di ogni feature; poi applica Bayes.

# %%
X2_tr = training[["corse_mese", "mesi_abbonamento"]].to_numpy().astype(float)
X2_va = validazione[["corse_mese", "mesi_abbonamento"]].to_numpy().astype(float)
print("Rinnova:", int(y_tr.sum()), "su", len(y_tr), "abbonati del training")

# %% [markdown]
# ## Tocca a te 4: le statistiche del Naive Bayes
#
# Scrivi in `prior` i due prior (`prior[0]` per chi non rinnova, `prior[1]` per chi rinnova), in `medie` e `varianze` due matrici
# 2×2: una riga per classe (0 poi 1), una colonna per feature (corse poi mesi). La varianza è quella con $n$ al denominatore
# (`np.var` fa già così).

# %% esercizio-4
# Tocca a te
prior = None
medie = None
varianze = None

# %%
_gnb = GaussianNB().fit(X2_tr, y_tr)
controlla("prior", lambda: np.allclose(prior, _gnb.class_prior_),
          "la frequenza di ogni classe: np.array([np.mean(y_tr == 0), np.mean(y_tr == 1)])")
controlla("medie", lambda: np.allclose(medie, _gnb.theta_),
          "per ogni classe, X2_tr[y_tr == c].mean(axis=0)")
controlla("varianze", lambda: np.allclose(varianze, _gnb.var_, rtol=1e-4),
          "per ogni classe, X2_tr[y_tr == c].var(axis=0)")
if prior is not None and medie is not None:
    print("prior:", np.round(prior, 3), " medie:", np.round(medie, 2).tolist())

# %% [markdown]
# ## Tocca a te 5: un abbonato con 12 corse e 6 mesi
#
# Per `x_nuovo = [12, 6]` calcola, usando `prior`, `medie` e `varianze` appena scritti: in `numeratori` i due numeratori di Bayes
# (prior × densità della prima feature × densità della seconda, uno per classe) e in `prob_rinnova` la probabilità di rinnovare,
# dopo la normalizzazione. La densità gaussiana è $\frac{1}{\sqrt{2\pi\sigma^2}}\,e^{-\frac{(x-\mu)^2}{2\sigma^2}}$.

# %% esercizio-5
x_nuovo = np.array([12.0, 6.0])

# Tocca a te
numeratori = None
prob_rinnova = None

# %%
def _log_num(c):
    m, v = _gnb.theta_[c], _gnb.var_[c]
    return np.log(_gnb.class_prior_[c]) + np.sum(-0.5 * np.log(2 * np.pi * v) - (x_nuovo - m) ** 2 / (2 * v))


controlla("numeratori di Bayes", lambda: np.allclose(numeratori, [np.exp(_log_num(0)), np.exp(_log_num(1))], rtol=1e-3),
          "per ogni classe: prior[c] * dens_corse * dens_mesi, con dens = 1 / np.sqrt(2 * np.pi * var) * np.exp(-(x - media) ** 2 / (2 * var))")
controlla("probabilità di rinnovare", lambda: np.isclose(prob_rinnova, _gnb.predict_proba([x_nuovo])[0, 1], atol=1e-4),
          "prob_rinnova = numeratori[1] / numeratori.sum()")
if numeratori is not None and prob_rinnova is not None:
    print("numeratori:", np.round(numeratori, 6), " probabilità di rinnovare:", round(float(prob_rinnova), 3))

# %% [markdown]
# ## Il confronto sugli stessi abbonati
#
# Logistica, SVM e Naive Bayes sui dati di validazione. Poi guardiamo le probabilità: quanti abbonati ricevono $p \geq 0{,}9$ di
# rinnovare, e quanti di loro rinnovano davvero? Le probabilità del Naive Bayes sono troppo estreme, perché le feature non sono
# indipendenti dentro le classi.

# %%
bayes = GaussianNB().fit(X_tr, y_tr)
for nome, modello in [("Logistica", logistica), ("SVM", svm), ("Naive Bayes", bayes)]:
    print(f"{nome:>12}: accuratezza di validazione {modello.score(X_va, y_va):.3f}")

for nome, modello in [("Logistica", logistica), ("Naive Bayes", bayes)]:
    p = modello.predict_proba(X_va)[:, 1]
    alti = p >= 0.9
    print(f"{nome:>12}: p ≥ 0.9 a {int(alti.sum())} abbonati, ne rinnova il {100 * y_va[alti].mean():.1f}%")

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


ATTESI = 11
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/08b-altri-classificatori.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Prova `SVC(kernel="rbf")` al posto del kernel lineare, con `C=1` e `gamma="scale"`: l'accuratezza di validazione cambia? Il confine non è più una retta.
# - Con `SVC(kernel="linear", probability=True)` esiste `predict_proba`. Confronta le sue probabilità con quelle della logistica e conta, come sopra, quanti abbonati hanno $p \geq 0{,}9$.
# - L'accuratezza è solo una metrica: nel modulo 9 vedi precisione, recall e la soglia di decisione. Calcola la matrice di confusione dei tre modelli con `confusion_matrix` e guarda dove sbagliano.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# punteggi = X_gioc @ w + b
# larghezza = 2 / np.linalg.norm(w)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# y_es = np.array([1, 1, 0, 0])
# z_es = np.array([2.0, 0.3, -0.5, 0.4])
# w_es = np.array([0.6, 0.8])
# C_es = 2
#
# s = np.where(y_es == 1, 1, -1)
# hinge = np.maximum(0, 1 - s * z_es)
# costo = 0.5 * np.sum(w_es ** 2) + C_es * np.sum(hinge)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# VALORI_C = [10, 1, 0.1, 0.01, 0.001]
#
# supporto_per_c = {}
# for c in VALORI_C:
#     modello_c = SVC(kernel="linear", C=c).fit(X_tr, y_tr)
#     supporto_per_c[c] = len(modello_c.support_)
#
# C_piu_supporto = max(supporto_per_c, key=supporto_per_c.get)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# classi = [0, 1]
# prior = np.array([np.mean(y_tr == c) for c in classi])
# medie = np.array([X2_tr[y_tr == c].mean(axis=0) for c in classi])
# varianze = np.array([X2_tr[y_tr == c].var(axis=0) for c in classi])
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# x_nuovo = np.array([12.0, 6.0])
#
# numeratori = np.zeros(2)
# for c in [0, 1]:
#     densita = 1 / np.sqrt(2 * np.pi * varianze[c]) * np.exp(-(x_nuovo - medie[c]) ** 2 / (2 * varianze[c]))
#     numeratori[c] = prior[c] * np.prod(densita)
# prob_rinnova = numeratori[1] / numeratori.sum()
# ```

# %% [markdown]
# # 8 · Regressione logistica
#
# Notebook del modulo 8 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/regressione-logistica).
#
# Usa i dati degli abbonati di *Borgofranco in bici*: chi gestisce il servizio vuole sapere, per ogni abbonato,
# **quanto è probabile che rinnovi**. Costruisci la sigmoide, la log-loss e un passo di discesa del gradiente, poi
# confronti il tuo modello con `LogisticRegression` di scikit-learn e il suo parametro `C`.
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
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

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
# ## I dati: chi rinnova
#
# La colonna `rinnova` vale 1 se l'abbonato ha rinnovato e 0 se no: è l'**etichetta**. Prendiamo quattro feature:
# le corse al mese, i mesi di abbonamento, i reclami e l'uso dell'app (che è "si" o "no": la trasformiamo in 1 o 0).
#
# Dividiamo gli abbonati **per posizione**, senza caso, così i numeri sono sempre gli stessi: il resto della divisione
# per 5 vale 0, 1 o 2 per il training, 3 per la validazione. Media e deviazione standard le impariamo **solo sul training**.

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
m = len(y_tr)

print(f"{m} abbonati di training, {len(y_va)} di validazione")
print(f"Rinnovano: {100 * dati['rinnova'].mean():.1f}% su tutti, {100 * y_tr.mean():.1f}% nel training")

# %% [markdown]
# ## Perché non basta una retta
#
# Proviamo la regressione lineare del modulo 4 sulle sole corse al mese, con l'etichetta 0 o 1 al posto dei noleggi.
# Che cosa prevede per chi fa pochissime corse e per chi ne fa moltissime?

# %%
retta = LinearRegression().fit(training[["corse_mese"]], y_tr)
corse_prova = pd.DataFrame({"corse_mese": [0, 10, 40]})
for corse, prev in zip(corse_prova["corse_mese"], retta.predict(corse_prova)):
    print(f"{corse:>2} corse al mese: la retta prevede {prev:.2f}")

# %% [markdown]
# Una "probabilità" fuori dall'intervallo da 0 a 1 non ha senso. Serve una funzione che prenda un punteggio
# qualunque e lo schiacci tra 0 e 1: la **sigmoide**, $\sigma(z) = \frac{1}{1 + e^{-z}}$.

# %%
def sigmoide(z):
    return 1 / (1 + np.exp(-z))


z = np.linspace(-6, 6, 200)
plt.plot(z, sigmoide(z))
plt.axhline(0.5, color="gray", linestyle=":")
plt.axvline(0, color="gray", linestyle=":")
plt.xlabel("punteggio z")
plt.ylabel("σ(z)")
plt.show()

# %% [markdown]
# ## Tocca a te 1: la tua sigmoide
#
# Scrivi la funzione `mia_sigmoide(z)` (con NumPy, deve funzionare anche su un vettore). Poi usala su tre abbonati, con il
# modello a mano $z = -4 + 0{,}5 \cdot \text{corse} - \text{reclami}$: calcola `p_mano`, le tre probabilità, per
# 12 corse e 0 reclami, 8 corse e 2 reclami, 9 corse e 1 reclamo.

# %% esercizio-1
corse = np.array([12, 8, 9])
reclami = np.array([0, 2, 1])

# Tocca a te: la funzione e le probabilità
mia_sigmoide = None
p_mano = None

# %%
_z = np.array([-30.0, -2.0, 0.0, 2.0, 30.0])
controlla("la sigmoide", lambda: np.allclose(mia_sigmoide(_z), 0.5 * (1 + np.tanh(_z / 2))),
          "def mia_sigmoide(z): return 1 / (1 + np.exp(-z))")
controlla("probabilità dei tre abbonati", lambda: np.allclose(p_mano, 0.5 * (1 + np.tanh((-4 + 0.5 * corse - reclami) / 2))),
          "z = -4 + 0.5 * corse - reclami, poi p_mano = mia_sigmoide(z)")
if p_mano is not None:
    print("probabilità:", np.round(p_mano, 3))

# %% [markdown]
# ## La log-loss
#
# Per addestrare serve un costo. La **log-loss** conta $-\ln p$ se l'abbonato rinnova e $-\ln(1 - p)$ se non rinnova:
# vicina a zero se il modello è sicuro e ha ragione, enorme se è sicuro e ha torto. Il riferimento più semplice
# è dare a tutti la frequenza dei rinnovi del training.

# %%
def log_loss_media(y, p):
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


p_base = np.full(len(y_va), y_tr.mean())
print(f"Frequenza dei rinnovi nel training: {y_tr.mean():.3f}")
print(f"Log-loss di validazione con la sola frequenza: {log_loss_media(y_va, p_base):.3f}")
print(f"Controllo con scikit-learn: {log_loss(y_va, p_base):.3f}")

# %% [markdown]
# ## Tocca a te 2: la log-loss a mano
#
# Quattro abbonati: `y_es = [1, 1, 0, 0]` e il modello dà `p_es = [0.8, 0.3, 0.1, 0.6]` (la probabilità di rinnovare).
# Scrivi in `costi` il costo di ognuno (un vettore di quattro numeri) e in `log_loss_mano` la loro media.

# %% esercizio-2
y_es = np.array([1, 1, 0, 0])
p_es = np.array([0.8, 0.3, 0.1, 0.6])

# Tocca a te
costi = None
log_loss_mano = None

# %%
controlla("costo di ogni abbonato", lambda: np.allclose(costi, [-np.log(0.8), -np.log(0.3), -np.log(0.9), -np.log(0.4)]),
          "per chi rinnova -np.log(p), per chi non rinnova -np.log(1 - p): np.where(y_es == 1, -np.log(p_es), -np.log(1 - p_es))")
controlla("log-loss media", lambda: np.isclose(log_loss_mano, log_loss(y_es, p_es)),
          "la media dei quattro costi: np.mean(costi)")

# %% [markdown]
# ## Il gradiente
#
# Il gradiente della log-loss rispetto ai pesi ha la stessa forma di quello dell'MSE (modulo 5), con la differenza
# $p - y$ al posto del residuo: per ogni peso $\theta_j$ è la media di $(p - y)\,x_j$, e per il termine noto
# la media di $p - y$. Aggiungiamo una colonna di 1 alle feature per trattare tutto allo stesso modo.

# %%
Xb_tr = np.column_stack([np.ones(m), X_tr])
Xb_va = np.column_stack([np.ones(len(y_va)), X_va])

# %% [markdown]
# ## Tocca a te 3: un passo di discesa
#
# Parti da tutti i pesi a zero (`theta`, cinque numeri: il termine noto e uno per feature). Con $\eta = 0{,}5$ calcola
# `gradiente` della log-loss sul training (le probabilità sono $p = \sigma(X_b\,\theta)$) e `theta_dopo`, i pesi dopo un passo.

# %% esercizio-3
ETA = 0.5
theta = np.zeros(Xb_tr.shape[1])

# Tocca a te: le probabilità, il gradiente, il passo
gradiente = None
theta_dopo = None

# %%
def _costo(t):
    return log_loss_media(y_tr, sigmoide(Xb_tr @ t))


def _gradiente_numerico(t, h=1e-6):
    g = np.zeros_like(t)
    for j in range(len(t)):
        su, giu = t.copy(), t.copy()
        su[j] += h
        giu[j] -= h
        g[j] = (_costo(su) - _costo(giu)) / (2 * h)
    return g


_g_vero = _gradiente_numerico(theta)
controlla("gradiente della log-loss", lambda: np.allclose(gradiente, _g_vero, atol=1e-6),
          "p = sigmoide(Xb_tr @ theta); gradiente = Xb_tr.T @ (p - y_tr) / m")
controlla("pesi dopo un passo", lambda: np.allclose(theta_dopo, theta - ETA * _g_vero, atol=1e-6),
          "theta_dopo = theta - ETA * gradiente")
if theta_dopo is not None:
    print("log-loss prima:", round(_costo(theta), 4), "dopo:", round(_costo(theta_dopo), 4))

# %% [markdown]
# ## L'addestramento completo
#
# Ripetendo il passo molte volte la log-loss scende fino al minimo (è convessa: ce n'è uno solo). Ecco la discesa completa,
# e il confronto con `LogisticRegression`. Con `C` enorme la penalità sparisce e i due modelli devono coincidere.

# %%
def addestra(Xb, y, eta=0.5, passi=3000):
    theta = np.zeros(Xb.shape[1])
    storia = []
    for _ in range(passi):
        p = sigmoide(Xb @ theta)
        theta = theta - eta * Xb.T @ (p - y) / len(y)
        storia.append(log_loss_media(y, sigmoide(Xb @ theta)))
    return theta, storia


theta_finale, storia = addestra(Xb_tr, y_tr)
senza_penalita = LogisticRegression(C=1e6, max_iter=1000).fit(X_tr, y_tr)

print("discesa:       ", np.round(theta_finale, 3))
print("scikit-learn:  ", np.round(np.r_[senza_penalita.intercept_, senza_penalita.coef_[0]], 3))
print(f"Log-loss di training: {storia[0]:.3f} al primo passo, {storia[-1]:.3f} dopo {len(storia)} passi")

plt.plot(storia)
plt.xscale("log")
plt.xlabel("passo (scala logaritmica)")
plt.ylabel("log-loss di training")
plt.show()

# %% [markdown]
# ## C: l'inverso della forza
#
# `LogisticRegression` regolarizza sempre. Il suo parametro `C` è l'**inverso** della forza: $\alpha = 1/C$, quindi
# $C$ grande vuol dire penalità debole e $C$ piccolo penalità forte. Il valore predefinito è `C=1`. Ecco il modello con
# `C=1`, sui dati già standardizzati: pesi, log-loss e accuratezza di validazione.

# %%
modello = LogisticRegression(C=1).fit(X_tr, y_tr)
p_va = modello.predict_proba(X_va)[:, 1]

print("termine noto:", np.round(modello.intercept_, 3), "pesi (nell'ordine di FEATURE):", np.round(modello.coef_[0], 3))
print(f"Log-loss di validazione: {log_loss(y_va, p_va):.3f}")
print(f"Accuratezza di validazione: {modello.score(X_va, y_va):.3f}")

# %% [markdown]
# ## Tocca a te 4: scegliere C
#
# Per ogni valore di `VALORI_C` addestra `LogisticRegression(C=c)` sul training e misura la log-loss sulla **validazione**
# (con `log_loss`, sulle probabilità di `predict_proba`). Scrivi in `C_migliore` il valore con la log-loss più bassa e
# in `ll_migliore` quella log-loss.

# %% esercizio-4
VALORI_C = [100, 1, 0.1, 0.01, 0.001]

# Tocca a te
C_migliore = None
ll_migliore = None

# %%
def _ll_con(c):
    return log_loss(y_va, LogisticRegression(C=c, solver="newton-cg", tol=1e-10, max_iter=1000).fit(X_tr, y_tr).predict_proba(X_va)[:, 1])


_ll = {c: _ll_con(c) for c in VALORI_C}
controlla("C scelto sulla validazione", lambda: C_migliore in _ll and _ll[C_migliore] <= min(_ll.values()) + 1e-4,
          "metti le log-loss in un dizionario {c: ll} e prendi la chiave con il valore minimo: min(ll, key=ll.get)")
controlla("log-loss con il C scelto", lambda: abs(ll_migliore - min(_ll.values())) < 1e-3,
          "ll_migliore = ll[C_migliore]")
if C_migliore is not None:
    print({c: round(v, 3) for c, v in _ll.items()})

# %% [markdown]
# ## Tocca a te 5: la probabilità è una probabilità
#
# Prendi le probabilità di validazione del modello con `C=1` (`p_va`). Scrivi in `n_alti` quanti abbonati di validazione
# hanno $p \geq 0{,}7$ e in `quota_alti` la **frazione** di loro che ha davvero rinnovato.
# Se le probabilità sono oneste, la frazione sarà vicina a $0{,}7$ o più.

# %% esercizio-5
# Tocca a te
n_alti = None
quota_alti = None

# %%
_p_vera = sigmoide(X_va @ modello.coef_[0] + modello.intercept_[0])
_alti = _p_vera >= 0.7
controlla("abbonati con p ≥ 0,7", lambda: n_alti == _alti.sum(),
          "alti = p_va >= 0.7; n_alti = int(alti.sum())")
controlla("quota di chi rinnova tra loro", lambda: np.isclose(quota_alti, y_va[_alti].mean()),
          "y_va[alti].mean(): la media di 0 e 1 è la frazione di 1")
if n_alti is not None:
    print(f"{n_alti} abbonati con p ≥ 0,7, ne rinnova il {100 * quota_alti:.1f}%")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/08-regressione-logistica.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Riporta la soglia da 0,5 a 0,3 e a 0,7 (`p_va >= soglia`) e conta quanti abbonati diventano "rinnova": perché cambia l'accuratezza? È il tema del modulo 9.
# - Prova `LogisticRegression` con `penalty="l1"` e `solver="liblinear"`: con `C` piccolo, quali pesi si azzerano? Ricorda il Lasso del modulo 7.
# - Con più di due classi la sigmoide diventa la softmax. Prova a predire la `zona` degli abbonati dalle stesse feature: `LogisticRegression` con cinque classi dà una probabilità per ciascuna, e le cinque sommano a 1. Il neurone del secondo corso è questa stessa idea.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# corse = np.array([12, 8, 9])
# reclami = np.array([0, 2, 1])
#
#
# def mia_sigmoide(z):
#     return 1 / (1 + np.exp(-z))
#
#
# z_mano = -4 + 0.5 * corse - reclami
# p_mano = mia_sigmoide(z_mano)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# y_es = np.array([1, 1, 0, 0])
# p_es = np.array([0.8, 0.3, 0.1, 0.6])
#
# costi = np.where(y_es == 1, -np.log(p_es), -np.log(1 - p_es))
# log_loss_mano = np.mean(costi)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# ETA = 0.5
# theta = np.zeros(Xb_tr.shape[1])
#
# p = sigmoide(Xb_tr @ theta)
# gradiente = Xb_tr.T @ (p - y_tr) / m
# theta_dopo = theta - ETA * gradiente
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# VALORI_C = [100, 1, 0.1, 0.01, 0.001]
#
# ll = {}
# for c in VALORI_C:
#     modello_c = LogisticRegression(C=c).fit(X_tr, y_tr)
#     ll[c] = log_loss(y_va, modello_c.predict_proba(X_va)[:, 1])
#
# C_migliore = min(ll, key=ll.get)
# ll_migliore = ll[C_migliore]
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# alti = p_va >= 0.7
# n_alti = int(alti.sum())
# quota_alti = y_va[alti].mean()
# ```

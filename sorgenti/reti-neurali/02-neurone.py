# %% [markdown]
# # 2 · Il neurone
#
# Notebook del modulo 2 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/neurone).
#
# La domanda è: **domani sarà un giorno pieno (almeno 400 noleggi), sapendo solo temperatura e pioggia previste?**
# Costruisci in NumPy un neurone, ne disegni il confine di decisione, scrivi la regola del percettrone e la
# fai girare sui giorni di *Borgofranco in bici*, e ritrovi nel neurone con la sigmoide la regressione logistica.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 30 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

LOCALE = Path("../ml-da-capo/dati/noleggi.csv")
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


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


print(f"{len(dati)} giorni, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I giorni di Borgofranco
#
# Sono i giorni del corso 1 (due anni). Un giorno è **pieno** se ha almeno 400 noleggi. Gli ingressi del neurone sono due:
# la temperatura (°C) e la pioggia (mm). La divisione è quella del corso 1: il resto della posizione diviso per 5, da 0 a 2
# training, 3 validazione. Il training serve a imparare i pesi, la validazione a controllare.

# %%
dati["pieno"] = (dati["noleggi"] >= 400).astype(int)
posto = np.arange(len(dati)) % 5
training, validazione = dati[posto < 3], dati[posto == 3]

X_tr = training[["temperatura", "pioggia"]].to_numpy()
y_tr = training["pieno"].to_numpy()
X_va = validazione[["temperatura", "pioggia"]].to_numpy()
y_va = validazione["pieno"].to_numpy()
print(f"training: {len(y_tr)} giorni ({y_tr.mean():.1%} pieni), validazione: {len(y_va)} giorni ({y_va.mean():.1%} pieni)")

# %% [markdown]
# ## Un neurone a mano
#
# Un neurone calcola un **punteggio** $z = w_1 x_1 + w_2 x_2 + b$ e lo passa a un'attivazione. Con il **gradino** l'uscita è 1 se $z \geq 0$ e 0
# altrimenti; con la **sigmoide** è un numero tra 0 e 1, che si legge come una probabilità. Usiamo i pesi semplici del modulo:
# $w = (0{,}4;\ -0{,}5)$ e $b = -4$. Ogni grado alza il punteggio di 0,4, ogni millimetro di pioggia lo abbassa di 0,5.

# %%
w = np.array([0.4, -0.5])
b = -4.0
x_giorno = np.array([18.0, 3.0])   # un giorno di 18 °C e 3 mm

# %% [markdown]
# ## Tocca a te 1: un giorno, un neurone
#
# Per il giorno `x_giorno` calcola `z` (il punteggio, con `w @ x_giorno + b`), `y_gradino` (l'uscita del gradino: 1 se `z >= 0`, altrimenti 0)
# e `y_sigmoide` (l'uscita della sigmoide, con la funzione `sigmoide` della cella di preparazione). Nel modulo viene $z = 1{,}7$.

# %% esercizio-1
# Tocca a te: tre righe
z = None
y_gradino = None
y_sigmoide = None

# %%
controlla("il punteggio e le due uscite",
          lambda: np.isclose(z, 0.4 * 18 - 0.5 * 3 - 4) and y_gradino == 1
          and np.isclose(y_sigmoide, 1 / (1 + np.exp(-1.7))),
          "z = w @ x_giorno + b; y_gradino = int(z >= 0); y_sigmoide = sigmoide(z)")

# %% [markdown]
# ## Il confine di decisione
#
# I giorni con $z = 0$ stanno sul **confine**: la retta $0{,}4\,x_1 - 0{,}5\,x_2 - 4 = 0$, cioè $x_2 = 0{,}8\,x_1 - 8$.
# Sotto la retta il punteggio è positivo (il neurone dice "pieno"), sopra è negativo. Ecco i giorni di training con la retta.

# %%
def disegna(w, b, X, y, titolo):
    """I giorni (pieni in blu, non pieni vuoti) e il confine w[0]*x1 + w[1]*x2 + b = 0."""
    plt.figure(figsize=(6, 4))
    plt.scatter(X[y == 1, 0], X[y == 1, 1], s=14, color="tab:blue", label="pieno")
    plt.scatter(X[y == 0, 0], X[y == 0, 1], s=14, facecolors="none", edgecolors="tab:orange", label="non pieno")
    t = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
    plt.plot(t, -(w[0] * t + b) / w[1], color="black", label="confine")
    plt.ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)
    plt.xlabel("temperatura (°C)")
    plt.ylabel("pioggia (mm)")
    plt.title(titolo)
    plt.legend()
    plt.show()


disegna(w, b, X_tr, y_tr, "Il neurone a mano")

# %% [markdown]
# ## Tocca a te 2: tutti i giorni insieme
#
# Scrivi la funzione `punteggi(X, w, b)`: riceve una matrice `X` con un giorno per riga e restituisce il vettore dei punteggi, uno per giorno
# (senza cicli: basta un prodotto tra matrice e vettore). Poi calcola `acc_a_mano`: la frazione di giorni di training in cui il gradino
# (1 se il punteggio è $\geq 0$) indovina la classe `y_tr`.

# %% esercizio-2
# Tocca a te: la funzione e l'accuratezza
punteggi = None
acc_a_mano = None

# %%
def _prova_punteggi():
    rng = np.random.default_rng(2)
    for n, k in [(5, 2), (7, 3), (1, 4)]:
        X_, w_, b_ = rng.normal(size=(n, k)), rng.normal(size=k), float(rng.normal())
        atteso = np.array([sum(w_[j] * X_[i, j] for j in range(k)) + b_ for i in range(n)])
        if not np.allclose(punteggi(X_, w_, b_), atteso):
            return False
    return True


def _acc_a_mano():
    z_ = np.array([w[0] * x[0] + w[1] * x[1] + b for x in X_tr])
    return np.mean((z_ >= 0).astype(int) == y_tr)


controlla("i punteggi di tutti i giorni", _prova_punteggi,
          "def punteggi(X, w, b): return X @ w + b")
controlla("l'accuratezza del neurone a mano", lambda: np.isclose(acc_a_mano, _acc_a_mano()),
          "acc_a_mano = np.mean((punteggi(X_tr, w, b) >= 0) == y_tr)")

# %%
if acc_a_mano is not None:
    print(f"il neurone a mano indovina il {acc_a_mano:.1%} dei giorni di training")

# %% [markdown]
# ## Tocca a te 3: un passo del percettrone
#
# Il **percettrone** impara i pesi dagli esempi, un giorno alla volta. Se il gradino indovina, non cambia niente. Se sbaglia:
# $w \leftarrow w + \eta\,(y - \hat{y})\,x$ e $b \leftarrow b + \eta\,(y - \hat{y})$, dove $\hat{y}$ è l'uscita del gradino.
#
# Scrivi `passo_percettrone(w, b, x, y, eta=1.0)` che restituisce i **nuovi** `w` e `b`, in quest'ordine, senza modificare quelli che riceve.
# Nel modulo, da $w = (0;\ 0)$, $b = 0$ e il giorno $x = (0{,}5;\ 3)$ non pieno, vengono $w = (-0{,}5;\ -3)$ e $b = -1$.

# %% esercizio-3
# Tocca a te: la funzione
passo_percettrone = None

# %%
def _prova_passo():
    rng = np.random.default_rng(3)
    for _ in range(20):
        w_, b_ = rng.normal(size=2), float(rng.normal())
        x_, y_, eta_ = rng.normal(size=2), int(rng.integers(0, 2)), float(rng.choice([0.5, 1.0, 2.0]))
        w0, b0 = w_.copy(), b_
        y_hat = 1 if x_ @ w_ + b_ >= 0 else 0
        w_nuovo, b_nuovo = passo_percettrone(w_, b_, x_, y_, eta_)
        if not (np.allclose(w_nuovo, w_ + eta_ * (y_ - y_hat) * x_) and np.isclose(b_nuovo, b_ + eta_ * (y_ - y_hat))
                and np.array_equal(w_, w0) and b_ == b0):
            return False
    w_, b_ = passo_percettrone(np.zeros(2), 0.0, np.array([0.5, 3.0]), 0)
    return np.allclose(w_, [-0.5, -3.0]) and np.isclose(b_, -1.0)


controlla("un passo del percettrone", _prova_passo,
          "y_hat = int(x @ w + b >= 0); return w + eta * (y - y_hat) * x, b + eta * (y - y_hat)")

# %% [markdown]
# ## Tocca a te 4: le epoche
#
# Un giro su tutti i giorni è un'**epoca**. Scrivi `percettrone(X, y, epoche)`: parte da `w` a zero (un vettore lungo quanto le colonne di `X`)
# e `b = 0`, fa `epoche` epoche con `eta = 1` usando il tuo `passo_percettrone`, e restituisce `w`, `b` e la lista `errori`, con il numero di giorni
# sbagliati in ciascuna epoca (uno sbaglio è un giorno in cui il gradino non indovina, contato **prima** dell'aggiornamento).

# %% esercizio-4
# Tocca a te: la funzione
percettrone = None

# %%
def _percettrone_rif(X, y, epoche):
    w_, b_, errori_ = np.zeros(X.shape[1]), 0.0, []
    for _ in range(epoche):
        n = 0
        for i in range(len(y)):
            y_hat = 1 if X[i] @ w_ + b_ >= 0 else 0
            if y_hat != y[i]:
                n += 1
                w_ = w_ + (y[i] - y_hat) * X[i]
                b_ = b_ + (y[i] - y_hat)
        errori_.append(n)
    return w_, b_, errori_


def _giorni_separabili():
    rng = np.random.default_rng(0)
    X_ = rng.normal(size=(300, 2))
    punteggio_ = X_ @ np.array([1.5, -1.0]) + 0.3
    sicuri = np.abs(punteggio_) > 0.4          # un margine: i due gruppi non si toccano
    return X_[sicuri][:60], (punteggio_[sicuri][:60] > 0).astype(int)


media, dev = X_tr.mean(axis=0), X_tr.std(axis=0)
Xs_tr = (X_tr - media) / dev                    # ingressi standardizzati col training

controlla("il percettrone si ferma sui dati separabili",
          lambda: (lambda r: r[2][-1] == 0 and r[2] == _percettrone_rif(*_giorni_separabili(), 200)[2])(percettrone(*_giorni_separabili(), 200)),
          "ogni epoca: errori = 0; per ogni (x_i, y_i): conta l'errore se int(x_i @ w + b >= 0) != y_i, poi w, b = passo_percettrone(...)")
controlla("i giorni di Borgofranco non si fermano",
          lambda: (lambda r: r[2] == _percettrone_rif(Xs_tr, y_tr, 30)[2] and min(r[2]) > 0)(percettrone(Xs_tr, y_tr, 30)),
          "restituisci w, b, errori: gli errori per epoca devono coincidere con quelli del riferimento, e non arrivare mai a 0")

# %%
if percettrone is not None:
    _, _, errori = percettrone(Xs_tr, y_tr, 30)
    print("errori per epoca:", errori)
    print(f"minimo: {min(errori)} giorni su {len(y_tr)}, mai zero: i dati non sono linearmente separabili")
    plt.figure(figsize=(6, 3))
    plt.bar(range(1, len(errori) + 1), errori, color="tab:blue")
    plt.xlabel("epoca")
    plt.ylabel("giorni sbagliati")
    plt.show()

# %% [markdown]
# Due giorni con gli stessi ingressi e classi diverse non si separano con nessuna retta. Eccoli, nel training:

# %%
gruppi = training.groupby(["temperatura", "pioggia"])["pieno"].agg(["count", "nunique"])
print(f"{(gruppi['nunique'] > 1).sum()} coppie (temperatura, pioggia) compaiono con giorni pieni e non pieni")
print(training[(training["temperatura"] == 23.7) & (training["pioggia"] == 0)][["data", "temperatura", "pioggia", "noleggi", "pieno"]].to_string(index=False))

# %% [markdown]
# ## Il neurone con la sigmoide è la regressione logistica
#
# Il percettrone non trova un buon confine perché non si ferma mai. La regressione logistica del corso 1 lo trova con un costo liscio:
# calcola un punteggio $w \cdot x + b$ e lo passa alla sigmoide. È **lo stesso neurone**. La addestriamo sui giorni di training
# (ingressi in °C e mm, `C=1`):

# %%
modello = LogisticRegression(C=1).fit(X_tr, y_tr)
print("pesi:", modello.coef_[0].round(3), " bias:", modello.intercept_.round(3))

# %% [markdown]
# ## Tocca a te 5: il neurone dentro la logistica
#
# Prendi i pesi e il bias dal modello: `w_log` (i due coefficienti, `modello.coef_[0]`) e `b_log` (il termine noto, `modello.intercept_[0]`).
# Poi, **senza** chiamare `predict_proba`, calcola per i giorni di validazione `p_neurone` (le probabilità: la sigmoide del punteggio
# di ogni giorno) e `classi_va` (la classe 1 quando la probabilità è almeno 0,5). Devono coincidere con quelle di scikit-learn.

# %% esercizio-5
# Tocca a te: quattro righe
w_log = None
b_log = None
p_neurone = None
classi_va = None

# %%
controlla("i pesi e il bias della logistica",
          lambda: np.allclose(w_log, modello.coef_[0]) and np.isclose(b_log, modello.intercept_[0]),
          "w_log = modello.coef_[0]; b_log = modello.intercept_[0]")
controlla("la logistica è un neurone con la sigmoide",
          lambda: np.allclose(p_neurone, modello.predict_proba(X_va)[:, 1])
          and np.array_equal(classi_va, modello.predict(X_va)),
          "p_neurone = sigmoide(X_va @ w_log + b_log); classi_va = (p_neurone >= 0.5).astype(int)")

# %%
if classi_va is not None:
    print(f"accuratezza sulla validazione: {np.mean(classi_va == y_va):.3f}  (rispondere sempre «pieno»: {y_va.mean():.3f})")
    disegna(w_log, b_log, X_tr, y_tr, "Il neurone con la sigmoide (la logistica)")

# %% [markdown]
# ## Tocca a te 6: senza bias
#
# Il bias sposta il confine. Senza, il confine passa dall'origine (0 °C e 0 mm). Addestra la stessa logistica con `fit_intercept=False`
# e `C=1` sui giorni di training: `modello_senza_bias`. Poi calcola `acc_senza_bias`, l'accuratezza sul **training**, con il metodo
# `score` del modello. Confrontala con quella del modello con il bias.

# %% esercizio-6
# Tocca a te: due righe
modello_senza_bias = None
acc_senza_bias = None

# %%
def _senza_bias():
    m = LogisticRegression(C=1, fit_intercept=False).fit(X_tr, y_tr)
    return m.score(X_tr, y_tr)


controlla("la logistica senza bias",
          lambda: np.allclose(modello_senza_bias.intercept_, 0) and np.isclose(acc_senza_bias, _senza_bias()),
          "modello_senza_bias = LogisticRegression(C=1, fit_intercept=False).fit(X_tr, y_tr); acc_senza_bias = modello_senza_bias.score(X_tr, y_tr)")

# %%
if acc_senza_bias is not None:
    print(f"training: con il bias {modello.score(X_tr, y_tr):.3f}, senza {acc_senza_bias:.3f}")
    print(f"validazione: con il bias {modello.score(X_va, y_va):.3f}, senza {modello_senza_bias.score(X_va, y_va):.3f}")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/02-neurone.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai il percettrone con `eta = 0.1` e con `eta = 10`, partendo da zero: gli errori per epoca cambiano? Perché?
# - Aggiungi al neurone un terzo ingresso, `vento`, e guarda se la regressione logistica fa meglio: quanti dei giorni «impossibili» si separano?
# - Il percettrone e la logistica mettono la classe sul segno di $z$, ma solo la logistica ha un costo da ridurre: il modulo 4 lo scrive, il 5 ne calcola il gradiente.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# z = w @ x_giorno + b
# y_gradino = int(z >= 0)
# y_sigmoide = sigmoide(z)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def punteggi(X, w, b):
#     return X @ w + b
#
# acc_a_mano = np.mean((punteggi(X_tr, w, b) >= 0) == y_tr)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def passo_percettrone(w, b, x, y, eta=1.0):
#     y_hat = int(x @ w + b >= 0)
#     return w + eta * (y - y_hat) * x, b + eta * (y - y_hat)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def percettrone(X, y, epoche, eta=1.0):
#     w, b = np.zeros(X.shape[1]), 0.0
#     errori = []
#     for _ in range(epoche):
#         n = 0
#         for x_i, y_i in zip(X, y):
#             if int(x_i @ w + b >= 0) != y_i:
#                 n += 1
#             w, b = passo_percettrone(w, b, x_i, y_i, eta)
#         errori.append(n)
#     return w, b, errori
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# w_log = modello.coef_[0]
# b_log = modello.intercept_[0]
# p_neurone = sigmoide(X_va @ w_log + b_log)
# classi_va = (p_neurone >= 0.5).astype(int)
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# modello_senza_bias = LogisticRegression(C=1, fit_intercept=False).fit(X_tr, y_tr)
# acc_senza_bias = modello_senza_bias.score(X_tr, y_tr)
# ```

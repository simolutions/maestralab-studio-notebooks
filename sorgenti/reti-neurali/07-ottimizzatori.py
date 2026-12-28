# %% [markdown]
# # 7 · Ottimizzatori
#
# Notebook del modulo 7 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/ottimizzatori).
#
# La domanda è: **come si sceglie il passo con cui una rete impara, e si può fare meglio di "learning rate per gradiente"?**
# Parti da una valle stretta in due dimensioni, dove la discesa semplice inciampa, poi scrivi in NumPy il passo di quattro ottimizzatori
# (SGD, SGD con momentum, RMSProp, Adam) e li metti in gara su una rete vera: 4-32-16-1, sulle ore di *Borgofranco in bici*.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("dati/noleggi_ora.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/reti-neurali/dati/noleggi_ora.csv"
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


print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati e la rete
#
# Si divide per **giorno**, così le 24 ore di un giorno stanno dalla stessa parte: i giorni con resto 0, 1 o 2 (dividendo per 5)
# sono il training, quelli con resto 3 la validazione. I quattro ingressi (ora, feriale, temperatura, pioggia) e i noleggi
# vengono standardizzati con media e deviazione **del solo training**. La rete è la 4-32-16-1 con la ReLU: la backpropagation
# a matrici è del modulo 6, la scala dei pesi iniziali (la He) è del modulo 8. Qui sono già scritte: il lavoro di questo notebook è il **passo**.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione = posto <= 2, posto == 3

colonne = ["ora", "feriale", "temperatura", "pioggia"]
X = dati[colonne].to_numpy(dtype=float)
y = dati["noleggi"].to_numpy(dtype=float)
media_X, dev_X = X[training].mean(axis=0), X[training].std(axis=0)
media_y, dev_y = y[training].mean(), y[training].std()

Xt, Yt = (X[training] - media_X) / dev_X, (y[training] - media_y) / dev_y
Xv, Yv = (X[validazione] - media_X) / dev_X, (y[validazione] - media_y) / dev_y


def crea_rete(rng):
    """I parametri come lista di sei array: W1, b1, W2, b2, W3, b3 (W: uscite × ingressi)."""
    P = []
    for ingressi, uscite in [(4, 32), (32, 16), (16, 1)]:
        P += [rng.normal(0, np.sqrt(2 / ingressi), size=(uscite, ingressi)), np.zeros(uscite)]
    return P


def costo_e_gradienti(P, X_, Y_):
    """Costo medio (MSE) su un mini-batch e i gradienti dei sei array, con un passaggio all'indietro."""
    W1, b1, W2, b2, W3, b3 = P
    H1 = np.maximum(0, X_ @ W1.T + b1)
    H2 = np.maximum(0, H1 @ W2.T + b2)
    E = (H2 @ W3.T + b3)[:, 0] - Y_
    dY = (2 * E / len(Y_))[:, None]
    dZ2 = (dY @ W3) * (H2 > 0)
    dZ1 = (dZ2 @ W2) * (H1 > 0)
    return np.mean(E ** 2), [dZ1.T @ X_, dZ1.sum(axis=0), dZ2.T @ H1, dZ2.sum(axis=0), dY.T @ H2, dY.sum(axis=0)]


def rmse_noleggi(P, X_, Y_):
    """L'errore tipico della rete, in noleggi all'ora."""
    W1, b1, W2, b2, W3, b3 = P
    H2 = np.maximum(0, np.maximum(0, X_ @ W1.T + b1) @ W2.T + b2)
    return float(np.sqrt(np.mean(((H2 @ W3.T + b3)[:, 0] - Y_) ** 2)) * dev_y)


print(f"training {Xt.shape}, validazione {Xv.shape}; la rete ha {sum(p.size for p in crea_rete(np.random.default_rng(0)))} parametri")

# %% [markdown]
# ## La valle stretta
#
# Prima di una rete vera, una superficie in due dimensioni che si legge a occhio: $f(x, y) = \tfrac12 (x^2 + 10\,y^2)$.
# Il minimo è in $(0, 0)$; lungo $y$ la superficie è dieci volte più ripida che lungo $x$, come una valle stretta.
# Il gradiente è $(x,\ 10\,y)$ e la discesa semplice fa $\theta \leftarrow \theta - \eta\, g$. Partiamo da $(4, 1)$ con quattro valori di $\eta$.

# %%
def f_valle(p):
    return 0.5 * (p[0] ** 2 + 10 * p[1] ** 2)


def gradiente_valle(p):
    return np.array([p[0], 10 * p[1]])


def percorso(passo, stato, passi=40, partenza=(4.0, 1.0)):
    """I punti toccati da un ottimizzatore sulla valle: passo(p, g, stato) restituisce (p nuovo, stato nuovo)."""
    p = np.array(partenza)
    punti = [p]
    for _ in range(passi):
        p, stato = passo(p, gradiente_valle(p), stato)
        punti.append(p)
    return np.array(punti)


def sgd(eta):
    return lambda p, g, s: (p - eta * g, s)


for eta in [0.05, 0.15, 0.19, 0.21]:
    fine = percorso(sgd(eta), 0.0)[-1]
    print(f"η = {eta:<4}  dopo 40 passi: x = {fine[0]:9.3f}, y = {fine[1]:12.3f}, f = {f_valle(fine):.4g}")

# %% [markdown]
# Con $\eta = 0{,}21$ la $y$ esplode: il passo è troppo grande per la direzione ripida, e ogni passo la allontana di più. Con $\eta = 0{,}19$ la $y$
# cambia segno a ogni passo e si spegne a fatica. Con $\eta = 0{,}05$ la $y$ scende liscia, ma la $x$ è ancora lontana. Il passo massimo è deciso dalla direzione
# più ripida, e la direzione dolce ne soffre. Il disegno mostra due percorsi:

# %%
def disegna_valle(percorsi, titoli):
    xs, ys = np.meshgrid(np.linspace(-1, 5, 200), np.linspace(-1.6, 1.6, 200))
    fig, assi = plt.subplots(1, len(percorsi), figsize=(4.2 * len(percorsi), 3.2), sharey=True)
    assi = np.atleast_1d(assi)
    for ax, punti, titolo in zip(assi, percorsi, titoli):
        ax.contour(xs, ys, 0.5 * (xs ** 2 + 10 * ys ** 2), levels=[0.1, 0.5, 1, 2, 4, 8], colors="0.75")
        ax.plot(punti[:, 0], punti[:, 1], "o-", ms=3, lw=1)
        ax.set_title(titolo)
        ax.set_xlabel("x")
        ax.set_aspect("equal")
    assi[0].set_ylabel("y")
    plt.tight_layout()
    plt.show()


disegna_valle([percorso(sgd(0.05), 0.0, 25), percorso(sgd(0.19), 0.0, 25)], ["SGD, η = 0,05", "SGD, η = 0,19"])

# %% [markdown]
# ## Tocca a te 1: i mini-batch
#
# Prima di addestrare la rete serve il pezzo che prepara i lotti. Scrivi la funzione `lotti(n, dimensione, rng)` che **mescola** gli indici da 0 a
# `n - 1` (con `rng.permutation(n)`) e li restituisce divisi in lotti da `dimensione` indici: una lista di array. L'ultimo lotto può essere più corto.
# Una **epoca** è un giro completo su tutti i lotti.

# %% esercizio-1
# Tocca a te: la funzione
lotti = None

# %%
def _prova_lotti():
    for n, d in [(100, 10), (101, 10), (5256, 32), (7, 20)]:
        elenco = lotti(n, d, np.random.default_rng(1))
        tutti = np.concatenate(elenco)
        if not (len(elenco) == -(-n // d) and np.array_equal(np.sort(tutti), np.arange(n))
                and all(len(a) == d for a in elenco[:-1]) and len(elenco[-1]) == n - d * (len(elenco) - 1)):
            return False
    return not np.array_equal(np.concatenate(lotti(50, 5, np.random.default_rng(1))), np.arange(50))


controlla("i lotti", _prova_lotti,
          "def lotti(n, dimensione, rng): indici = rng.permutation(n); return [indici[i:i + dimensione] for i in range(0, n, dimensione)]")

# %% [markdown]
# Quanti aggiornamenti per epoca fa la rete, sul training di Borgofranco, con lotti da 32 ore?

# %%
if lotti is not None:
    print(f"{len(Yt)} ore di training, lotti da 32: {len(lotti(len(Yt), 32, np.random.default_rng(0)))} aggiornamenti per epoca")

# %% [markdown]
# ## Il ciclo di addestramento
#
# La funzione `addestra` fa quello che farà PyTorch nel modulo 13: per ogni epoca mescola le ore, scorre i lotti e per ognuno calcola il gradiente
# e lo dà all'ottimizzatore, **un array di parametri alla volta**. Un ottimizzatore è una funzione `passo(p, g, stato)` che restituisce il parametro nuovo e lo stato nuovo
# (il momentum, le medie dei quadrati...). Restituisce l'errore di validazione dopo ogni epoca, in noleggi all'ora.
# Il primo ottimizzatore è la SGD semplice, senza stato.

# %%
def addestra(nuovo_passo, stato0, eta, epoche=30, dimensione=32, calendario=None, seme=0):
    """Addestra la rete 4-32-16-1 sul training e restituisce la RMSE di validazione dopo ogni epoca.

    nuovo_passo(eta) restituisce la funzione passo(p, g, stato); calendario(epoca, epoche, eta) dà il learning rate di ogni epoca."""
    rng = np.random.default_rng(seme)
    P = crea_rete(np.random.default_rng(0))
    stati = [stato0 for _ in P]
    storia = []
    with np.errstate(all="ignore"):
        for epoca in range(epoche):
            passo = nuovo_passo(eta if calendario is None else calendario(epoca, epoche, eta))
            for j in lotti(len(Yt), dimensione, rng):
                _, G = costo_e_gradienti(P, Xt[j], Yt[j])
                for k in range(len(P)):
                    P[k], stati[k] = passo(P[k], G[k], stati[k])
            storia.append(rmse_noleggi(P, Xv, Yv))
    return storia


def tabella(risultati):
    for nome, storia in risultati.items():
        print(f"{nome:<24} epoca 1: {storia[0]:7.2f}   epoca 10: {storia[9]:7.2f}   epoca {len(storia)}: {storia[-1]:7.2f}")


if lotti is not None:
    risultati = {f"SGD, η = {eta}": addestra(sgd, 0.0, eta) for eta in [0.01, 0.1, 0.5]}
    print(f"RMSE di validazione, in noleggi all'ora (per confronto, indovinare sempre la media del training dà {np.sqrt(np.mean((y[validazione] - media_y) ** 2)):.1f}):")
    tabella(risultati)

# %% [markdown]
# Con $\eta = 0{,}5$ il costo va a `nan`: il passo è troppo grande e i numeri esplodono. Con $0{,}01$ la rete impara, ma piano. Il modulo spiega perché
# **un solo learning rate** per tutti i parametri è una scelta difficile. Ora tocca ai tre ottimizzatori che provano a correggerla.
#
# ## Tocca a te 2: il momentum
#
# Il momentum tiene una **velocità** $v$ che media i gradienti recenti. La formula è quella di `torch.optim.SGD`:
#
# $$v \leftarrow \mu\, v + g, \qquad \theta \leftarrow \theta - \eta\, v$$
#
# Scrivi la funzione `passo_momentum(theta, g, v, eta, mu)` che restituisce la coppia `(theta, v)` nuovi. Vale per qualunque forma di array.

# %% esercizio-2
# Tocca a te: la funzione
passo_momentum = None

# %%
def _prova_momentum():
    sequenza = [np.array([1.0, -2.0]), np.array([0.5, 1.0]), np.array([-1.0, 0.3]), np.array([2.0, 2.0])]
    eta, mu = 0.1, 0.9
    theta, v = np.array([1.0, 1.0]), np.zeros(2)
    for g in sequenza:
        theta, v = passo_momentum(theta, g, v, eta, mu)
    # forma chiusa: v_t = somma di mu^(t-k) g_k, e theta si sposta di eta * v_t a ogni passo
    atteso = np.array([1.0, 1.0])
    for t in range(1, 5):
        atteso = atteso - eta * sum(mu ** (t - k) * sequenza[k - 1] for k in range(1, t + 1))
    return np.allclose(theta, atteso) and np.allclose(v, sum(mu ** (4 - k) * sequenza[k - 1] for k in range(1, 5)))


controlla("il momentum", _prova_momentum,
          "v = mu * v + g; theta = theta - eta * v; return theta, v")
controlla("il momentum con un gradiente costante",
          lambda: np.isclose(passo_momentum(0.0, 2.0, 3.8, 0.1, 0.9)[1], 5.42),
          "con gradiente 2 e mu = 0,9 la velocità va 2, 3,8, 5,42, ...: tende a 2 / (1 - mu) = 20, dieci volte il gradiente")

# %% [markdown]
# ## Tocca a te 3: RMSProp
#
# RMSProp tiene una media mobile dei **quadrati** del gradiente, $s$, e divide il passo per la sua radice: i parametri con gradienti grandi fanno passi più piccoli.
# Nella formula di PyTorch (con $\alpha = 0{,}99$ e $\varepsilon = 10^{-8}$):
#
# $$s \leftarrow \alpha\, s + (1 - \alpha)\, g^2, \qquad \theta \leftarrow \theta - \eta\, \frac{g}{\sqrt{s} + \varepsilon}$$
#
# Scrivi `passo_rmsprop(theta, g, s, eta, alpha=0.99, eps=1e-8)` che restituisce `(theta, s)` nuovi. Il quadrato e la radice si fanno elemento per elemento.

# %% esercizio-3
# Tocca a te: la funzione
passo_rmsprop = None

# %%
def _prova_rmsprop():
    sequenza = [np.array([1.0, -2.0, 0.01]), np.array([0.5, 1.0, 0.02]), np.array([-1.0, 0.3, 0.0]), np.array([2.0, 2.0, 0.05])]
    eta, alfa, eps = 0.01, 0.99, 1e-8
    theta, s = np.array([1.0, 1.0, 1.0]), np.zeros(3)
    for g in sequenza:
        theta, s = passo_rmsprop(theta, g, s, eta, alfa, eps)
    # forma chiusa: s_t = (1 - alfa) * somma di alfa^(t-k) g_k^2
    atteso = np.array([1.0, 1.0, 1.0])
    for t in range(1, 5):
        s_t = (1 - alfa) * sum(alfa ** (t - k) * sequenza[k - 1] ** 2 for k in range(1, t + 1))
        atteso = atteso - eta * sequenza[t - 1] / (np.sqrt(s_t) + eps)
    return np.allclose(theta, atteso) and np.allclose(s, s_t)


controlla("RMSProp", _prova_rmsprop,
          "s = alpha * s + (1 - alpha) * g ** 2; theta = theta - eta * g / (np.sqrt(s) + eps); return theta, s")

# %% [markdown]
# ## Tocca a te 4: Adam
#
# Adam mette insieme le due idee: la media mobile del gradiente, $m$ (come il momentum), e quella dei quadrati, $v$ (come RMSProp),
# con una **correzione** perché partono da zero. Al passo $t$ (contando da 1):
#
# $$m \leftarrow \beta_1 m + (1 - \beta_1) g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2) g^2$$
# $$\hat m = \frac{m}{1 - \beta_1^{\,t}}, \qquad \hat v = \frac{v}{1 - \beta_2^{\,t}}, \qquad \theta \leftarrow \theta - \eta\, \frac{\hat m}{\sqrt{\hat v} + \varepsilon}$$
#
# Scrivi `passo_adam(theta, g, m, v, t, eta, b1=0.9, b2=0.999, eps=1e-8)` che restituisce `(theta, m, v)` nuovi. Chi lo chiama passa già `t` (1 al primo passo).

# %% esercizio-4
# Tocca a te: la funzione
passo_adam = None

# %%
def _prova_adam():
    sequenza = [np.array([1.0, -2.0, 0.01]), np.array([0.5, 1.0, 0.02]), np.array([-1.0, 0.3, 0.0]), np.array([2.0, 2.0, 0.05])]
    eta, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
    theta, m, v = np.array([1.0, 1.0, 1.0]), np.zeros(3), np.zeros(3)
    for t, g in enumerate(sequenza, start=1):
        theta, m, v = passo_adam(theta, g, m, v, t, eta, b1, b2, eps)
    # forma chiusa: m_t = (1 - b1) * somma di b1^(t-k) g_k, e lo stesso per v con b2 e g^2
    atteso = np.array([1.0, 1.0, 1.0])
    for t in range(1, 5):
        m_t = (1 - b1) * sum(b1 ** (t - k) * sequenza[k - 1] for k in range(1, t + 1))
        v_t = (1 - b2) * sum(b2 ** (t - k) * sequenza[k - 1] ** 2 for k in range(1, t + 1))
        atteso = atteso - eta * (m_t / (1 - b1 ** t)) / (np.sqrt(v_t / (1 - b2 ** t)) + eps)
    return np.allclose(theta, atteso) and np.allclose(m, m_t) and np.allclose(v, v_t)


def _primo_passo_adam():
    # qualunque sia la scala del gradiente, il primo passo vale circa eta (con il segno del gradiente)
    passi = [abs(passo_adam(np.zeros(1), np.array([g]), np.zeros(1), np.zeros(1), 1, 0.1)[0][0]) for g in [1000.0, 1.0, 0.001]]
    return np.allclose(passi, 0.1, rtol=1e-3)


controlla("Adam su una sequenza di gradienti", _prova_adam,
          "m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g ** 2; poi m_cap = m / (1 - b1 ** t), v_cap = v / (1 - b2 ** t) e theta - eta * m_cap / (np.sqrt(v_cap) + eps)")
controlla("il primo passo di Adam vale circa η", _primo_passo_adam,
          "al passo 1, m_cap = g e np.sqrt(v_cap) = |g|: il passo è eta * g / |g|, qualunque sia la scala di g. Controlla la correzione con 1 - b ** t")

# %% [markdown]
# ## I quattro in gara
#
# Gli ottimizzatori dei modelli sono funzioni `passo(p, g, stato)`: qui sotto gli adattatori che usano le tue funzioni e tengono lo stato
# (la velocità $v$, la media $s$, la coppia $(m, v)$ con il numero del passo). Prima sulla valle, con lo stesso $\eta$, poi sulla rete.

# %%
def nuovo_momentum(eta, mu=0.9):
    return lambda p, g, v: passo_momentum(p, g, v, eta, mu)


def nuovo_rmsprop(eta):
    return lambda p, g, s: passo_rmsprop(p, g, s, eta)


def nuovo_adam(eta):
    def passo(p, g, stato):
        m, v, t = stato
        p, m, v = passo_adam(p, g, m, v, t + 1, eta)
        return p, (m, v, t + 1)
    return passo


if passo_momentum is not None and passo_rmsprop is not None and passo_adam is not None:
    prova = [("SGD", sgd(0.05), 0.0), ("momentum", nuovo_momentum(0.05), 0.0), ("RMSProp", nuovo_rmsprop(0.05), 0.0), ("Adam", nuovo_adam(0.05), (0.0, 0.0, 0))]
    percorsi_valle = [percorso(passo, stato, 40) for _, passo, stato in prova]
    for (nome, _, _), punti in zip(prova, percorsi_valle):
        print(f"{nome:<9} η = 0,05, dopo 40 passi: f = {f_valle(punti[-1]):.4g}")
    disegna_valle(percorsi_valle, [nome for nome, _, _ in prova])

# %% [markdown]
# Guarda chi è arrivato più in basso e chi no. Adam, con questo $\eta$, fa passi di circa $0{,}05$ **per coordinata** qualunque sia il gradiente:
# per coprire i 4 della $x$ servono circa 80 passi. Non è un difetto di Adam, ma del learning rate: $\eta = 0{,}05$ è una scala da SGD, non da Adam.
#
# Sulla rete dei noleggi, ognuno con il suo learning rate (il modulo dice perché non è lo stesso): quanto vale l'errore di validazione, in noleggi all'ora?

# %%
if lotti is not None and passo_momentum is not None and passo_rmsprop is not None and passo_adam is not None:
    risultati = {
        "SGD, η = 0,1": addestra(sgd, 0.0, 0.1),
        "momentum, η = 0,01": addestra(nuovo_momentum, 0.0, 0.01),
        "RMSProp, η = 0,001": addestra(nuovo_rmsprop, 0.0, 0.001),
        "Adam, η = 0,001": addestra(nuovo_adam, (0.0, 0.0, 0), 0.001),
        "Adam, η = 0,01": addestra(nuovo_adam, (0.0, 0.0, 0), 0.01),
    }
    tabella(risultati)
    for nome, storia in risultati.items():
        plt.plot(range(1, len(storia) + 1), storia, label=nome)
    plt.xlabel("epoca")
    plt.ylabel("errore di validazione (noleggi/ora)")
    plt.ylim(3, 16)
    plt.legend()
    plt.show()

# %% [markdown]
# ## Tocca a te 5: un calendario per il learning rate
#
# Si può far **scendere** il learning rate durante l'addestramento: grande all'inizio per correre, piccolo alla fine per fermarsi senza ballare.
# Il calendario a coseno scende da $\eta_0$ a 0 lungo mezzo coseno, in $T$ epoche:
#
# $$\eta_t = \eta_0\, \frac{1 + \cos(\pi\, t / T)}{2}$$
#
# Scrivi `lr_coseno(t, T, lr0)`, con la stessa firma che si aspetta `addestra` (`calendario(epoca, epoche, eta)`).

# %% esercizio-5
# Tocca a te: la funzione
lr_coseno = None

# %%
def _prova_coseno():
    T = 40
    valori = np.array([lr_coseno(t, T, 0.1) for t in range(T + 1)])
    return (np.isclose(valori[0], 0.1) and np.isclose(valori[T], 0.0, atol=1e-12) and np.isclose(valori[T // 2], 0.05)
            and np.all(np.diff(valori) <= 1e-15) and np.allclose(valori + valori[::-1], 0.1))


controlla("il calendario a coseno", _prova_coseno,
          "lr0 * (1 + np.cos(np.pi * t / T)) / 2: vale lr0 per t = 0, la metà per t = T / 2 e 0 per t = T")

# %%
if lotti is not None and passo_adam is not None and lr_coseno is not None:
    fisso = addestra(nuovo_adam, (0.0, 0.0, 0), 0.01)
    coseno = addestra(nuovo_adam, (0.0, 0.0, 0), 0.01, calendario=lr_coseno)
    tabella({"Adam, η = 0,01 fisso": fisso, "Adam, η = 0,01 a coseno": coseno})
    plt.plot(range(1, 31), fisso, label="η fisso")
    plt.plot(range(1, 31), coseno, label="η a coseno")
    plt.xlabel("epoca")
    plt.ylabel("errore di validazione (noleggi/ora)")
    plt.ylim(3, 8)
    plt.legend()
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


ATTESI = 7
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/07-ottimizzatori.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai la gara con tre learning rate per ottimizzatore (per esempio 0,001, 0,01 e 0,1): quale ottimizzatore perdona di più un learning rate sbagliato?
# - Prova il calendario **a gradini** (per esempio $\eta \times 0{,}1$ ogni 10 epoche) o un riscaldamento nelle prime 3 epoche: che cosa cambia per Adam?
# - Nella rete, `crea_rete` usa pesi con deviazione $\sqrt{2/n}$. Prova con deviazione 1 e guarda come reagiscono SGD e Adam: è il tema del modulo 8, l'inizializzazione.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def lotti(n, dimensione, rng):
#     indici = rng.permutation(n)
#     return [indici[i:i + dimensione] for i in range(0, n, dimensione)]
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def passo_momentum(theta, g, v, eta, mu):
#     v = mu * v + g
#     theta = theta - eta * v
#     return theta, v
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def passo_rmsprop(theta, g, s, eta, alpha=0.99, eps=1e-8):
#     s = alpha * s + (1 - alpha) * g ** 2
#     theta = theta - eta * g / (np.sqrt(s) + eps)
#     return theta, s
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def passo_adam(theta, g, m, v, t, eta, b1=0.9, b2=0.999, eps=1e-8):
#     m = b1 * m + (1 - b1) * g
#     v = b2 * v + (1 - b2) * g ** 2
#     m_cap = m / (1 - b1 ** t)
#     v_cap = v / (1 - b2 ** t)
#     theta = theta - eta * m_cap / (np.sqrt(v_cap) + eps)
#     return theta, m, v
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def lr_coseno(t, T, lr0):
#     return lr0 * (1 + np.cos(np.pi * t / T)) / 2
# ```

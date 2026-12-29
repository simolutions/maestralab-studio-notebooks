# %% [markdown]
# # 11 · Diagnosticare l'addestramento
#
# Notebook del modulo 11 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/diagnosticare).
#
# La domanda è: **quando una rete non impara, come si capisce che cosa non va senza tirare a indovinare?**
# Addestri la rete 4-32-16-1 dei noleggi all'ora di *Borgofranco in bici* in sei modi diversi, ne leggi le curve di costo, e scrivi i controlli
# del modulo: il costo di partenza, la prova su un solo mini-batch, la ricerca del learning rate, una funzione che legge le curve e il controllo
# del gradiente con le differenze finite. Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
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
# Si divide per **giorno**, così le 24 ore di un giorno stanno dalla stessa parte: i giorni con resto 0, 1 o 2 (dividendo per 5) sono il
# training, quelli con resto 3 la validazione. Ingressi (ora, feriale, temperatura, pioggia) e noleggi sono standardizzati con media e deviazione
# **del solo training**. La rete è la 4-32-16-1 con la ReLU, con i pesi iniziali He del modulo 8. Il passaggio all'indietro a matrici è quello del modulo 6
# e i due ottimizzatori (SGD e Adam) quelli del modulo 7: qui sono già scritti, il lavoro di questo notebook è **guardare e controllare**.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione = posto <= 2, posto == 3

colonne = ["ora", "feriale", "temperatura", "pioggia"]
X = dati[colonne].to_numpy(dtype=float)
y = dati["noleggi"].to_numpy(dtype=float)
media_X, dev_X = X[training].mean(axis=0), X[training].std(axis=0)
media_y, dev_y = y[training].mean(), y[training].std()

Xt, yt = (X[training] - media_X) / dev_X, (y[training] - media_y) / dev_y
Xv, yv = (X[validazione] - media_X) / dev_X, (y[validazione] - media_y) / dev_y


def crea_rete(rng):
    """I parametri come lista di sei array: W1, b1, W2, b2, W3, b3 (W: uscite × ingressi)."""
    P = []
    for ingressi, uscite in [(4, 32), (32, 16), (16, 1)]:
        P += [rng.normal(0, np.sqrt(2 / ingressi), size=(uscite, ingressi)), np.zeros(uscite)]
    return P


def uscite(P, X_):
    """Le previsioni della rete (noleggi standardizzati), una per ora."""
    W1, b1, W2, b2, W3, b3 = P
    H2 = np.maximum(0, np.maximum(0, X_ @ W1.T + b1) @ W2.T + b2)
    return (H2 @ W3.T + b3)[:, 0]


def costo(P, X_, Y_):
    """Il costo medio (MSE) della rete su X_, Y_."""
    return float(np.mean((uscite(P, X_) - Y_) ** 2))


def costo_e_gradienti(P, X_, Y_):
    """Costo medio e gradienti dei sei array, con un passaggio all'indietro (modulo 6)."""
    W1, b1, W2, b2, W3, b3 = P
    H1 = np.maximum(0, X_ @ W1.T + b1)
    H2 = np.maximum(0, H1 @ W2.T + b2)
    E = (H2 @ W3.T + b3)[:, 0] - Y_
    dY = (2 * E / len(Y_))[:, None]
    dZ2 = (dY @ W3) * (H2 > 0)
    dZ1 = (dZ2 @ W2) * (H1 > 0)
    return np.mean(E ** 2), [dZ1.T @ X_, dZ1.sum(axis=0), dZ2.T @ H1, dZ2.sum(axis=0), dY.T @ H2, dY.sum(axis=0)]


def sgd(eta):
    """Il passo della discesa semplice: passo(p, g, stato) restituisce (p nuovo, stato nuovo)."""
    return lambda p, g, s: (p - eta * g, s)


def adam(eta, b1=0.9, b2=0.999, eps=1e-8):
    """Il passo di Adam; lo stato è la terna (m, v, t)."""
    def passo(p, g, stato):
        m, v, t = stato
        t += 1
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        return p - eta * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps), (m, v, t)
    return passo


STATO_ADAM = (0.0, 0.0, 0)


def addestra(passo, stato0, epoche=10, lotto=32, seme=0, X_=Xt, Y_=yt):
    """Addestra la rete dagli stessi pesi iniziali (seme 0) e restituisce la rete e i due costi di ogni epoca: training e validazione."""
    rng = np.random.default_rng(seme)
    P = crea_rete(np.random.default_rng(0))
    stati = [stato0 for _ in P]
    costi_training, costi_validazione = [], []
    with np.errstate(all="ignore"):
        for _ in range(epoche):
            ordine = rng.permutation(len(Y_))
            for i in range(0, len(Y_), lotto):
                j = ordine[i:i + lotto]
                _, G = costo_e_gradienti(P, X_[j], Y_[j])
                for k in range(len(P)):
                    P[k], stati[k] = passo(P[k], G[k], stati[k])
            costi_training.append(costo(P, X_, Y_))
            costi_validazione.append(costo(P, Xv, yv))
    return P, costi_training, costi_validazione


print(f"training {Xt.shape}, validazione {Xv.shape}; la rete ha {sum(p.size for p in crea_rete(np.random.default_rng(0)))} parametri")

# %% [markdown]
# ## Il punto di riferimento
#
# Un costo da solo non dice niente: serve un riferimento. Il più semplice è la rete che **prevede sempre la media** dei noleggi del training:
# con i noleggi standardizzati il suo costo in training è la varianza, cioè 1. E una rete appena creata, con pesi a caso, che costo ha?
#
# ## Tocca a te 1: da dove si parte
#
# Calcola tre numeri:
#
# - `baseline_validazione`: il costo medio (MSE) in validazione di chi prevede sempre la media del training. `yt.mean()` è la media (standardizzata, quindi quasi 0);
# - `costo_iniziale`: il costo della rete appena creata, `crea_rete(np.random.default_rng(0))`, sul training. C'è la funzione `costo(P, X_, Y_)`;
# - `costo_atteso_10`: il costo che ti aspetti, all'inizio, da una rete che classifica **10 classi** con uscite quasi uguali (modulo 11: $-\ln(1/K)$). Si usa `np.log`.

# %% esercizio-1
# Tocca a te: tre righe
baseline_validazione = None
costo_iniziale = None
costo_atteso_10 = None

# %%
def _costo_a_mano(P, X_, Y_):
    """Il passaggio in avanti scritto strato per strato: serve solo ai controlli."""
    a = X_
    for W, b, ultimo in [(P[0], P[1], False), (P[2], P[3], False), (P[4], P[5], True)]:
        z = a @ W.T + b
        a = z if ultimo else np.maximum(0, z)
    return float(np.mean((a[:, 0] - Y_) ** 2))


_BASELINE = float(np.mean((y[validazione] - y[training].mean()) ** 2) / y[training].var())

controlla("la baseline e il costo iniziale",
          lambda: np.isclose(baseline_validazione, _BASELINE)
          and np.isclose(costo_iniziale, _costo_a_mano(crea_rete(np.random.default_rng(0)), Xt, yt)),
          "baseline_validazione = np.mean((yv - yt.mean()) ** 2); costo_iniziale = costo(crea_rete(np.random.default_rng(0)), Xt, yt)")
controlla("il costo atteso con 10 classi", lambda: np.isclose(costo_atteso_10, np.log(10)),
          "una rete con uscite uguali dà probabilità 1/10 a ogni classe: il costo è -np.log(1 / 10), cioè np.log(10)")

# %%
if baseline_validazione is not None and costo_iniziale is not None:
    print(f"prevedere sempre la media: costo di validazione {baseline_validazione:.3f}, errore tipico {np.sqrt(baseline_validazione) * dev_y:.1f} noleggi all'ora")
    print(f"la rete appena creata: costo di training {costo_iniziale:.2f}")
    print("Una rete che non scende sotto la baseline non ha imparato niente.")

# %% [markdown]
# ## Sei addestramenti, sei curve
#
# La stessa rete, dagli stessi pesi iniziali, per 10 epoche con lotti da 32 ore. Cambiano solo l'ottimizzatore e il learning rate. A ogni epoca
# si misura il costo su tutto il training e su tutta la validazione: sono le **curve di apprendimento**.

# %%
lanci = {
    "Adam, η = 0,00001": (adam(1e-5), STATO_ADAM),
    "Adam, η = 0,001": (adam(1e-3), STATO_ADAM),
    "Adam, η = 0,01": (adam(1e-2), STATO_ADAM),
    "Adam, η = 0,1": (adam(1e-1), STATO_ADAM),
    "Adam, η = 1": (adam(1.0), STATO_ADAM),
    "SGD, η = 0,5": (sgd(0.5), 0.0),
}
risultati = {}
for nome, (passo, stato0) in lanci.items():
    P, ct, cv = addestra(passo, stato0)
    risultati[nome] = (ct, cv)
    print(f"{nome:<18} training {ct[0]:.2f} → {ct[-1]:.2f}   validazione {cv[-1]:.2f}   deviazione delle previsioni {np.std(uscite(P, Xv)):.2f}")

# %%
fig, assi = plt.subplots(2, 3, figsize=(11, 5.5), sharey=True)
for asse, (nome, (ct, cv)) in zip(assi.ravel(), risultati.items()):
    asse.plot(range(1, 11), ct, "--", label="training")
    asse.plot(range(1, 11), cv, "-", label="validazione")
    asse.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
    asse.set_title(nome)
    asse.set_ylim(0, 1.6)
    asse.set_xlabel("epoca")
assi[0, 0].set_ylabel("costo (MSE)")
assi[1, 0].set_ylabel("costo (MSE)")
assi[0, 0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Leggi le sei figure (la riga punteggiata è il costo della media):
#
# - **η = 0,00001**: scende regolare, ma dopo 10 epoche il training è ancora vicino a 1. Troppo piano.
# - **η = 0,001**: scende regolare e non ha finito. **η = 0,01**: le due curve scendono insieme, fino a circa 0,09. È la rete sana.
# - **η = 0,1**: il costo salta su e giù a ogni epoca. Troppo alto.
# - **η = 1**: il costo resta a 1 per tutte le epoche e la deviazione delle previsioni è 0: la rete dice la stessa cosa a ogni ora. È un costo **fermo**, non finito.
# - **SGD con η = 0,5**: `nan` fin dalla prima epoca.
#
# E la validazione? Quando il training scende e la validazione no, la storia è un'altra: l'**overfitting**. Per vederlo basta dare alla rete poche ore (480, cioè 20 giorni) e molte epoche.

# %%
P_sovra, ct, cv = addestra(adam(3e-3), STATO_ADAM, epoche=300, X_=Xt[:480], Y_=yt[:480])
risultati["480 ore, Adam 0,003, 300 epoche"] = (ct, cv)
migliore = int(np.argmin(cv))
print(f"training finale {ct[-1]:.3f}; validazione: minimo {cv[migliore]:.2f} all'epoca {migliore + 1}, alla fine {cv[-1]:.2f} (la media dà {_BASELINE:.2f})")
plt.plot(range(1, 301), ct, "--", label="training")
plt.plot(range(1, 301), cv, "-", label="validazione")
plt.axhline(_BASELINE, color="gray", linewidth=0.8, linestyle=":")
plt.xlabel("epoca")
plt.ylabel("costo (MSE)")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 2: adattarsi a un solo mini-batch
#
# Il controllo più economico: si prendono 32 ore e si ripete il passo sempre sugli stessi esempi. La rete ha 705 parametri, più di 20 per ogni ora:
# se funziona, deve poterle memorizzare e portare il costo quasi a zero. Se non ci riesce, il guaio è nel codice, nei dati o nel learning rate.
#
# Scrivi la funzione `sovradatta(eta, passi)`: parte dai pesi `crea_rete(np.random.default_rng(0))` e dallo stato di Adam `STATO_ADAM` per ognuno dei sei array,
# fa `passi` passi di Adam con learning rate `eta` **sulle prime 32 ore del training** (`Xt[:32]`, `yt[:32]`, sempre le stesse, senza mescolare)
# e restituisce il costo su quelle 32 ore alla fine. Per un passo: `costo_e_gradienti` dà i gradienti, `adam(eta)` il passo.

# %% esercizio-2
# Tocca a te: la funzione
sovradatta = None

# %%
def _sovradatta_riferimento(eta, passi):
    P = crea_rete(np.random.default_rng(0))
    stati = [STATO_ADAM for _ in P]
    passo = adam(eta)
    for _ in range(passi):
        _, G = costo_e_gradienti(P, Xt[:32], yt[:32])
        for k in range(len(P)):
            P[k], stati[k] = passo(P[k], G[k], stati[k])
    return costo(P, Xt[:32], yt[:32])


controlla("la prova su un mini-batch",
          lambda: np.isclose(sovradatta(0.01, 40), _sovradatta_riferimento(0.01, 40))
          and np.isclose(sovradatta(1e-5, 40), _sovradatta_riferimento(1e-5, 40)),
          "P = crea_rete(...); stati = [STATO_ADAM for _ in P]; per ogni passo: _, G = costo_e_gradienti(P, Xt[:32], yt[:32]) e P[k], stati[k] = adam(eta)(P[k], G[k], stati[k])")
controlla("il costo va quasi a zero con il learning rate giusto",
          lambda: sovradatta(0.01, 300) < 0.01 < 0.1 < sovradatta(1e-5, 300),
          "con eta = 0.01 e 300 passi il costo su 32 ore deve scendere sotto 0.01; con eta = 1e-5 resta sopra 0.1")

# %%
if sovradatta is not None:
    print(f"costo su 32 ore all'inizio: {costo(crea_rete(np.random.default_rng(0)), Xt[:32], yt[:32]):.3f}")
    for eta in [1e-5, 1e-3, 1e-2, 1.0]:
        print(f"η = {eta:<7} dopo 300 passi: {sovradatta(eta, 300):.4f}")

# %% [markdown]
# Con η = 1 la rete si ferma a un costo che non è zero: è la varianza delle 32 ore. Ha imparato a dire **la media di quelle ore** a tutte, esattamente come
# nel sesto addestramento, e un costo fermo l'avrebbe fatto credere finita. Con 0,00001, dopo gli stessi 300 passi, ha fatto solo un quarto del cammino.
#
# ## Tocca a te 3: la ricerca del learning rate
#
# Il learning rate conta per il suo **ordine di grandezza**, quindi lo si prova su una scala logaritmica, a distanza costante. La funzione
# `corsa(eta, passi=300, seme=0)` fa quello che fa la ricerca: parte dagli stessi pesi, fa 300 passi di Adam su mini-batch da 32 ore pescate a caso dal training
# e restituisce il costo di **validazione**. Dopo 300 passi (meno di due epoche) si sa già molto.

# %%
def corsa(eta, passi=300, seme=0):
    """Il costo di validazione dopo `passi` passi di Adam da 32 ore pescate a caso, con learning rate eta."""
    rng = np.random.default_rng(seme)
    P = crea_rete(np.random.default_rng(seme))
    stati = [STATO_ADAM for _ in P]
    passo = adam(eta)
    with np.errstate(all="ignore"):
        for _ in range(passi):
            j = rng.integers(0, len(yt), 32)
            _, G = costo_e_gradienti(P, Xt[j], yt[j])
            for k in range(len(P)):
                P[k], stati[k] = passo(P[k], G[k], stati[k])
    return costo(P, Xv, yv)


# %% [markdown]
# Scrivi tre cose:
#
# - `valori_eta`: un array di **11** valori da $10^{-5}$ a $1$, due per ordine di grandezza (`np.linspace` sugli **esponenti**, poi `10.0 **`);
# - `costi_lr`: una lista con `corsa(eta)` per ognuno;
# - `eta_scelto`: un valore di `valori_eta`. Non il migliore: uno **più prudente**, da una a due posizioni sotto il migliore.

# %% esercizio-3
# Tocca a te: la griglia, la lista e la scelta
valori_eta = None
costi_lr = None
eta_scelto = None

# %%
def _riferimento_lr():
    griglia = 10.0 ** np.linspace(-5, 0, 11)
    costi = [corsa(e) for e in griglia]
    return griglia, costi, griglia[int(np.argmin(costi))]


_griglia, _costi, _migliore = _riferimento_lr()

controlla("la griglia e i costi della ricerca",
          lambda: np.allclose(valori_eta, _griglia) and np.allclose(costi_lr, _costi),
          "valori_eta = 10.0 ** np.linspace(-5, 0, 11); costi_lr = [corsa(eta) for eta in valori_eta]")
controlla("un valore prudente",
          lambda: np.any(np.isclose(valori_eta, eta_scelto)) and _migliore / 10 <= eta_scelto < _migliore - 1e-12
          and _costi[int(np.argmin(np.abs(_griglia - eta_scelto)))] < _BASELINE,
          "prendi il valore di valori_eta che sta una o due posizioni prima del migliore (np.argmin(costi_lr)): costi_lr deve restare sotto la baseline")

# %%
if costi_lr is not None:
    plt.semilogx(valori_eta, costi_lr, "o-")
    plt.axhline(_BASELINE, color="gray", linewidth=0.8, linestyle=":")
    plt.axvline(eta_scelto, color="C1", linestyle="--")
    plt.xlabel("learning rate di Adam")
    plt.ylabel("costo di validazione dopo 300 passi")
    plt.ylim(0, 1.3)
    plt.show()
    migliore = int(np.argmin(costi_lr))
    print(f"il migliore è η = {valori_eta[migliore]:.4f} (costo {costi_lr[migliore]:.2f}); a destra il costo risale; scelto η = {eta_scelto:.4f}")

# %% [markdown]
# La curva è una U storta: scende piano, cade e risale di colpo. Il migliore sta a un passo dal precipizio, ed è per questo che si sceglie un valore
# più prudente. Con un seme solo non si sa quanto sia affidabile: ripetiamo la ricerca con altri due semi (cambiano sia i pesi iniziali sia i mini-batch).

# %%
if costi_lr is not None:
    for seme in [1, 2]:
        costi_seme = [corsa(e, seme=seme) for e in valori_eta]
        print(f"seme {seme}: il migliore è η = {valori_eta[int(np.argmin(costi_seme))]:.4f} (costo {min(costi_seme):.2f})")

# %% [markdown]
# ## Tocca a te 4: una funzione che legge le curve
#
# Le curve di un addestramento sono due liste di costi, una per epoca. Scrivi `diagnosi(train, val, baseline)` che le legge e restituisce
# una frase. Controlla **in quest'ordine** e restituisci la prima che si applica (`train` e `val` si trasformano in array con `np.array`):
#
# 1. se un valore di `train` non è finito (`np.isfinite`): una frase che comincia con `nan`;
# 2. se `train[-1]` è sopra `0.9 * baseline`: `non impara`;
# 3. se `val[-1]` è sopra `1.2 * val.min()` **e** `train[-1]` è sotto `0.5 * val[-1]`: `overfitting`, e l'epoca del minimo di validazione (da 1);
# 4. se in qualche epoca `train` è salito di oltre il 20% rispetto all'epoca prima (`train[1:] > 1.2 * train[:-1]`): `il costo di training risale`;
# 5. altrimenti: `le curve sono sane`.
#
# È un promemoria con soglie scelte a occhio, non un giudice: serve a non dimenticare i controlli.

# %% esercizio-4
# Tocca a te: la funzione
diagnosi = None

# %%
def _prova_diagnosi():
    sane = diagnosi([0.6, 0.4, 0.3, 0.25, 0.2], [0.6, 0.45, 0.35, 0.3, 0.28], 0.958)
    oscilla = diagnosi([0.5, 0.3, 0.5, 0.2, 0.6, 0.3], [0.5, 0.3, 0.5, 0.2, 0.6, 0.25], 0.958)
    sovra = diagnosi([0.5, 0.3, 0.1, 0.05, 0.02], [0.7, 0.6, 0.8, 1.0, 1.3], 0.958)
    ferma = diagnosi([1.0] * 10, [0.96] * 10, 0.958)
    esplosa = diagnosi([0.6, float("nan")], [0.6, float("nan")], 0.958)
    return (sane.startswith("le curve sono sane") and oscilla.startswith("il costo di training risale")
            and sovra.startswith("overfitting") and "2" in sovra and ferma.startswith("non impara") and esplosa.startswith("nan"))


def _prova_diagnosi_vere():
    attese = {
        "Adam, η = 0,00001": "non impara",
        "Adam, η = 0,001": "le curve sono sane",
        "Adam, η = 0,01": "le curve sono sane",
        "Adam, η = 0,1": "il costo di training risale",
        "Adam, η = 1": "non impara",
        "SGD, η = 0,5": "nan",
        "480 ore, Adam 0,003, 300 epoche": "overfitting",
    }
    return all(diagnosi(*risultati[nome], _BASELINE).startswith(atteso) for nome, atteso in attese.items())


controlla("la diagnosi su curve inventate", _prova_diagnosi,
          "controlla nell'ordine: np.isfinite, poi train[-1] > 0.9 * baseline, poi l'overfitting, poi np.any(train[1:] > 1.2 * train[:-1]); ogni return comincia con la frase richiesta")
controlla("la diagnosi sugli addestramenti veri", _prova_diagnosi_vere,
          "stesse regole, con questi numeri: la validazione si confronta con il suo minimo, il training con la baseline")

# %%
if diagnosi is not None:
    for nome, (ct, cv) in risultati.items():
        print(f"{nome:<32} {diagnosi(ct, cv, _BASELINE)}")

# %% [markdown]
# ## Il gradiente: quando la rete impara, ma male
#
# L'ultimo guasto è il più subdolo: una backpropagation sbagliata **non si ferma**, la rete impara lo stesso, solo peggio. L'unico modo per accorgersene è il controllo del modulo 5:
# il gradiente numerico a differenze centrate, $\frac{L(\theta + h) - L(\theta - h)}{2h}$ per ogni parametro, confrontato con quello della backpropagation attraverso
# l'**errore relativo** $\frac{\lVert a - b \rVert}{\lVert a \rVert + \lVert b \rVert}$. Si fa una volta, su pochi esempi (qui 8 ore).
#
# Qui sotto c'è `costo_e_gradienti_bug`: la stessa funzione di prima, con **un errore nascosto**. Tu non lo cerchi a occhio: lo scopri con il controllo.

# %%
def costo_e_gradienti_bug(P, X_, Y_):
    """Come costo_e_gradienti, con un errore: con quale controllo si scopre?"""
    W1, b1, W2, b2, W3, b3 = P
    H1 = np.maximum(0, X_ @ W1.T + b1)
    H2 = np.maximum(0, H1 @ W2.T + b2)
    E = (H2 @ W3.T + b3)[:, 0] - Y_
    dY = (2 * E / len(Y_))[:, None]
    dZ2 = (dY @ W3) * (H2 > 0)
    dZ1 = dZ2 @ W2
    return np.mean(E ** 2), [dZ1.T @ X_, dZ1.sum(axis=0), dZ2.T @ H1, dZ2.sum(axis=0), dY.T @ H2, dY.sum(axis=0)]


def gradiente_numerico(P, X_, Y_, h=1e-5):
    """Le differenze centrate per ognuno dei 705 parametri: lista di sei array, come i gradienti."""
    G = []
    for k in range(len(P)):
        g = np.zeros_like(P[k])
        for i in np.ndindex(P[k].shape):
            piu = [p.copy() for p in P]
            meno = [p.copy() for p in P]
            piu[k][i] += h
            meno[k][i] -= h
            g[i] = (costo(piu, X_, Y_) - costo(meno, X_, Y_)) / (2 * h)
        G.append(g)
    return G


P_c = crea_rete(np.random.default_rng(1))
Xc, yc = Xt[:8], yt[:8]
G_num = gradiente_numerico(P_c, Xc, yc)
print(f"gradienti numerici calcolati su {len(yc)} ore, per {sum(g.size for g in G_num)} parametri")

# %% [markdown]
# ## Tocca a te 5: l'errore relativo
#
# Scrivi `errore_relativo(a, b)`: `a` e `b` sono **liste di array** (i gradienti dei sei array di parametri). Mettili in fila in un vettore solo
# (`np.concatenate([g.ravel() for g in a])`) e calcola $\lVert a - b \rVert / (\lVert a \rVert + \lVert b \rVert)$ con `np.linalg.norm`.
# Poi calcola `err_giusta` (tra i gradienti di `costo_e_gradienti` su `P_c, Xc, yc` e `G_num`) e `err_bug` (lo stesso con `costo_e_gradienti_bug`).
# Sotto $10^{-7}$ il gradiente è giusto, sopra $10^{-3}$ c'è un errore.

# %% esercizio-5
# Tocca a te: la funzione e i due errori
errore_relativo = None
err_giusta = None
err_bug = None

# %%
def _errore_relativo(a, b):
    va, vb = np.concatenate([g.ravel() for g in a]), np.concatenate([g.ravel() for g in b])
    return np.linalg.norm(va - vb) / (np.linalg.norm(va) + np.linalg.norm(vb))


_giusta = _errore_relativo(costo_e_gradienti(P_c, Xc, yc)[1], G_num)
_bug = _errore_relativo(costo_e_gradienti_bug(P_c, Xc, yc)[1], G_num)

controlla("l'errore relativo",
          lambda: np.isclose(errore_relativo([np.array([3.0, 4.0])], [np.array([3.0, 5.0])]), 1 / (5 + np.sqrt(34)))
          and np.isclose(errore_relativo([np.ones((2, 2)), np.zeros(2)], [np.ones((2, 2)), np.zeros(2)]), 0.0),
          "concatena i gradienti in un vettore con np.concatenate([g.ravel() for g in a]) e fai norm(va - vb) / (norm(va) + norm(vb))")
controlla("il controllo scopre l'errore",
          lambda: np.isclose(err_giusta, _giusta) and np.isclose(err_bug, _bug) and err_giusta < 1e-6 and err_bug > 1e-3,
          "err_giusta = errore_relativo(costo_e_gradienti(P_c, Xc, yc)[1], G_num) e lo stesso con costo_e_gradienti_bug: il primo deve essere piccolissimo, il secondo no")

# %%
if err_giusta is not None and err_bug is not None:
    print(f"errore relativo della versione giusta: {err_giusta:.1e}")
    print(f"errore relativo della versione con l'errore: {err_bug:.1e}")
    print("Con la versione sbagliata la rete impara lo stesso? Prova a sostituirla in `addestra` e confronta le curve.")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/11-diagnosticare.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai i sei addestramenti **senza standardizzare gli ingressi** (usa `X[training]` e `y[training]` grezzi, con gli stessi learning rate): che cosa cambia, e quali curve diventano `nan`?
# - Cambia a una cosa per volta: metti tre learning rate, poi tre dimensioni dei lotti, poi tre semi diversi. Quale delle tre cose sposta di più il costo di validazione?
# - Nel modulo 12 PyTorch calcola i gradienti da solo con `backward()`: come lo controlleresti, con quello che hai scritto qui?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# baseline_validazione = np.mean((yv - yt.mean()) ** 2)
# costo_iniziale = costo(crea_rete(np.random.default_rng(0)), Xt, yt)
# costo_atteso_10 = np.log(10)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def sovradatta(eta, passi):
#     P = crea_rete(np.random.default_rng(0))
#     stati = [STATO_ADAM for _ in P]
#     passo = adam(eta)
#     for _ in range(passi):
#         _, G = costo_e_gradienti(P, Xt[:32], yt[:32])
#         for k in range(len(P)):
#             P[k], stati[k] = passo(P[k], G[k], stati[k])
#     return costo(P, Xt[:32], yt[:32])
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# valori_eta = 10.0 ** np.linspace(-5, 0, 11)
# costi_lr = [corsa(eta) for eta in valori_eta]
# eta_scelto = valori_eta[int(np.argmin(costi_lr)) - 1]
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def diagnosi(train, val, baseline):
#     train, val = np.array(train), np.array(val)
#     if not np.all(np.isfinite(train)):
#         return "nan: abbassa il learning rate, poi controlla log e divisioni"
#     if train[-1] > 0.9 * baseline:
#         return "non impara: learning rate, dati, neuroni morti"
#     if val[-1] > 1.2 * val.min() and train[-1] < 0.5 * val[-1]:
#         return f"overfitting: il minimo di validazione è all'epoca {val.argmin() + 1}"
#     if np.any(train[1:] > 1.2 * train[:-1]):
#         return "il costo di training risale: learning rate troppo alto"
#     return "le curve sono sane: continua, una cosa per volta"
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def errore_relativo(a, b):
#     va = np.concatenate([g.ravel() for g in a])
#     vb = np.concatenate([g.ravel() for g in b])
#     return np.linalg.norm(va - vb) / (np.linalg.norm(va) + np.linalg.norm(vb))
#
# err_giusta = errore_relativo(costo_e_gradienti(P_c, Xc, yc)[1], G_num)
# err_bug = errore_relativo(costo_e_gradienti_bug(P_c, Xc, yc)[1], G_num)
# ```
#
# Nella versione con l'errore manca la derivata della ReLU nel primo strato: `dZ1 = dZ2 @ W2` invece di `(dZ2 @ W2) * (H1 > 0)`.

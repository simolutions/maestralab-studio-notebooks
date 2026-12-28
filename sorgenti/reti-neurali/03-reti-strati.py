# %% [markdown]
# # 3 · Reti a più strati e attivazioni
#
# Notebook del modulo 3 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/reti-strati).
#
# La domanda è: **che cosa deve avere una rete in più di una retta per seguire i noleggi di *Borgofranco in bici* ora per ora?**
# Scrivi in NumPy una ReLU, uno strato e il passaggio in avanti di una rete di qualsiasi forma, conti i parametri,
# vedi con i numeri che due strati senza attivazione sono uno solo e cerchi le pieghe che seguono il profilo dei noleggi.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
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


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## La ReLU
#
# Una rete è fatta di strati, e tra uno strato e l'altro c'è una **funzione di attivazione**. Le tre classiche sono la sigmoide,
# la tangente iperbolica (`np.tanh`) e la **ReLU**, $\max(0, z)$: azzera i valori negativi e lascia passare i positivi.
# Quella di oggi nelle reti è la ReLU, ed è la più semplice da scrivere.
#
# ## Tocca a te 1: la ReLU e la sua derivata
#
# Scrivi due funzioni che lavorano su un numero o su un array intero, senza cicli:
#
# - `relu(z)`: $z$ dove $z > 0$, altrimenti $0$ (`np.maximum` fa il confronto elemento per elemento);
# - `derivata_relu(z)`: $1$ dove $z > 0$, altrimenti $0$. In $z = 0$ la ReLU non ha derivata: PyTorch usa $0$, e anche tu.

# %% esercizio-1
# Tocca a te: due funzioni
relu = None
derivata_relu = None

# %%
def _prova_relu():
    z = np.array([-2.0, -0.5, 0.0, 0.5, 3.0])
    copia = z.copy()
    giusto = np.allclose(relu(z), [0, 0, 0, 0.5, 3.0]) and np.array_equal(z, copia)
    giusto = giusto and relu(-1.0) == 0 and relu(2.0) == 2
    return giusto and relu(np.array([[1.0, -1.0], [-2.0, 2.0]])).shape == (2, 2)


controlla("la ReLU", _prova_relu,
          "def relu(z): return np.maximum(0, z)")
controlla("la derivata della ReLU",
          lambda: np.allclose(derivata_relu(np.array([-2.0, 0.0, 0.5, 3.0])), [0, 0, 1, 1]),
          "def derivata_relu(z): return (z > 0).astype(float)")

# %% [markdown]
# Il grafico delle tre attivazioni e delle loro derivate: la sigmoide ha pendenza al massimo $0{,}25$, la tanh al massimo $1$,
# la ReLU $0$ o $1$.

# %%
if relu is not None and derivata_relu is not None:
    z = np.linspace(-3, 3, 301)
    fig, assi = plt.subplots(1, 2, figsize=(10, 3.5))
    assi[0].plot(z, sigmoide(z), label="sigmoide")
    assi[0].plot(z, np.tanh(z), label="tanh")
    assi[0].plot(z, relu(z), label="ReLU", linestyle="--")
    assi[0].set_title("Le attivazioni g(z)")
    assi[1].plot(z, sigmoide(z) * (1 - sigmoide(z)), label="sigmoide")
    assi[1].plot(z, 1 - np.tanh(z) ** 2, label="tanh")
    assi[1].plot(z, derivata_relu(z), label="ReLU", linestyle="--")
    assi[1].set_title("Le derivate g'(z)")
    for asse in assi:
        asse.set_xlabel("z (somma pesata)")
        asse.axhline(0, color="gray", linewidth=0.5)
        asse.legend()
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## La rete 2-3-1 del modulo
#
# Due ingressi, tre neuroni nascosti con la ReLU, un'uscita lineare. La riga $k$ di `W1` contiene i pesi del neurone nascosto $k$.
# Una rete si descrive con la lista dei suoi strati: per ognuno la matrice `W` (uscite × ingressi), il vettore `b` e l'attivazione `g`.

# %%
def _relu(z):
    return np.maximum(0, z)


def _identita(z):
    return z


x = np.array([1.0, 0.5])
W1 = np.array([[1.0, -1.0], [0.5, 1.0], [-1.0, 0.5]])
b1 = np.array([0.0, -0.5, 0.5])
W2 = np.array([[2.0, 1.0, 1.5]])
b2 = np.array([0.1])
rete_modulo = [(W1, b1, _relu), (W2, b2, _identita)]

# %% [markdown]
# ## Tocca a te 2: uno strato
#
# Scrivi la funzione `strato(a, W, b, g)`: prende le attivazioni `a` dello strato prima, i pesi `W`, i bias `b` e l'attivazione `g`
# (una funzione), e restituisce le attivazioni del nuovo strato, $g(Wa + b)$. Con `W @ a` hai tutte le somme pesate insieme.

# %% esercizio-2
# Tocca a te: la funzione
strato = None

# %%
def _strato_lento(a, W, b, g):
    """Lo stesso conto neurone per neurone, con due cicli: serve solo ai controlli."""
    z = []
    for k in range(len(W)):
        somma = b[k]
        for j in range(len(a)):
            somma += W[k][j] * a[j]
        z.append(somma)
    return g(np.array(z))


def _prova_strato():
    rng = np.random.default_rng(1)
    for ingressi, uscite in [(2, 3), (4, 5), (3, 1)]:
        W_, b_, a_ = rng.normal(size=(uscite, ingressi)), rng.normal(size=uscite), rng.normal(size=ingressi)
        for g in (_relu, np.tanh, _identita):
            if not np.allclose(strato(a_, W_, b_, g), _strato_lento(a_, W_, b_, g)):
                return False
    return True


controlla("uno strato di qualsiasi misura", _prova_strato,
          "def strato(a, W, b, g): return g(W @ a + b)")

# %% [markdown]
# ## Tocca a te 3: il passaggio in avanti
#
# Metti gli strati uno dopo l'altro. Scrivi `passaggio_in_avanti(x, strati)`: parte da `x`, applica con `strato` ogni terna
# `(W, b, g)` della lista e restituisce l'uscita finale. Deve funzionare con **qualunque** numero di strati e di neuroni.
# Sulla rete del modulo, con $x = (1;\ 0{,}5)$, viene $1{,}6$.

# %% esercizio-3
# Tocca a te: la funzione
passaggio_in_avanti = None

# %%
def _prova_forme():
    rng = np.random.default_rng(2)
    for dimensioni in [[2, 3, 1], [4, 6, 5, 2], [3, 1], [3, 4, 4, 4, 2]]:
        rete = []
        for ingressi, uscite in zip(dimensioni[:-1], dimensioni[1:]):
            g = _relu if len(rete) < len(dimensioni) - 2 else _identita
            rete.append((rng.normal(size=(uscite, ingressi)), rng.normal(size=uscite), g))
        x_ = rng.normal(size=dimensioni[0])
        atteso = x_
        for W_, b_, g in rete:
            atteso = _strato_lento(atteso, W_, b_, g)
        if not np.allclose(passaggio_in_avanti(x_, rete), atteso):
            return False
    return True


controlla("la rete 2-3-1 del modulo", lambda: np.allclose(passaggio_in_avanti(x, rete_modulo), [1.6]),
          "a = x; per ogni (W, b, g) in strati: a = strato(a, W, b, g); alla fine return a")
controlla("reti di ogni forma", _prova_forme,
          "non scrivere numeri fissi: un ciclo for W, b, g in strati: che aggiorna a e restituisce a")

# %% [markdown]
# Ora puoi guardare dentro la rete: i valori $z$ del primo strato, le attivazioni e l'uscita (confrontali con il conto a mano del modulo).

# %%
if strato is not None and passaggio_in_avanti is not None:
    z1 = W1 @ x + b1
    print("z del primo strato:", z1, " dopo la ReLU:", _relu(z1))
    print("uscita:", passaggio_in_avanti(x, rete_modulo))

# %% [markdown]
# ## Tocca a te 4: contare i parametri
#
# Una rete si descrive con le sue dimensioni: `[4, 32, 16, 1]` vuol dire 4 ingressi, due strati nascosti da 32 e 16 neuroni, un'uscita.
# Scrivi `conta_parametri(dimensioni)`: per ogni strato $n_{\text{uscite}} \cdot n_{\text{ingressi}}$ pesi **più** $n_{\text{uscite}}$ bias.
# La rete 2-3-1 ne ha 13.

# %% esercizio-4
# Tocca a te: la funzione
conta_parametri = None

# %%
def _parametri_veri(dimensioni):
    """Costruisce davvero gli array di pesi e di bias e li conta: serve solo ai controlli."""
    return sum(np.zeros((uscite, ingressi)).size + np.zeros(uscite).size
               for ingressi, uscite in zip(dimensioni[:-1], dimensioni[1:]))


controlla("la 2-3-1 ha 13 parametri", lambda: conta_parametri([2, 3, 1]) == 13,
          "per ogni coppia (ingressi, uscite): uscite * ingressi + uscite")
controlla("il conto per reti di ogni forma",
          lambda: all(conta_parametri(d) == _parametri_veri(d) for d in [[4, 32, 16, 1], [64, 32, 10], [5, 5], [7, 3, 3, 3, 2]]),
          "ricordati i bias: uno per neurone, in ogni strato")

# %% [markdown]
# ## Una rete vera sui noleggi
#
# Le ore di Borgofranco: 4 ingressi (ora, feriale, temperatura, pioggia, **standardizzati** con media e deviazione del training),
# i noleggi dell'ora da prevedere. Si divide per **giorno**, così le 24 ore di un giorno stanno dalla stessa parte:
# il resto del giorno diviso per 5 dà training (0-2), validazione (3) e test (4, che qui non si tocca).
# Confrontiamo una retta con la stessa rete 4-32-16-1 prima **senza** attivazione (`activation="identity"`) e poi con la ReLU,
# con `MLPRegressor` di scikit-learn: per ora una scatola nera, che i moduli dopo ti insegnano ad aprire.

# %%
import warnings

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor

giorno = np.arange(len(dati)) // 24
posto = giorno % 5
colonne = ["ora", "feriale", "temperatura", "pioggia"]
X_tutti = dati[colonne].to_numpy(dtype=float)
y_tutti = dati["noleggi"].to_numpy(dtype=float)
media, dev = X_tutti[posto <= 2].mean(axis=0), X_tutti[posto <= 2].std(axis=0)
X_tr, y_tr = (X_tutti[posto <= 2] - media) / dev, y_tutti[posto <= 2]
X_va, y_va = (X_tutti[posto == 3] - media) / dev, y_tutti[posto == 3]
print(f"training {len(y_tr)} ore, validazione {len(y_va)} ore")

retta = LinearRegression().fit(X_tr, y_tr)
print(f"retta                       R² validazione: {r2_score(y_va, retta.predict(X_va)):.2f}")
for attivazione in ["identity", "relu"]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rete = MLPRegressor((32, 16), activation=attivazione, max_iter=300, random_state=0).fit(X_tr, y_tr)
    n = sum(c.size for c in rete.coefs_) + sum(c.size for c in rete.intercepts_)
    print(f"rete 4-32-16-1, {attivazione:8s}   R² validazione: {r2_score(y_va, rete.predict(X_va)):.2f}   ({n} parametri)")

# %% [markdown]
# Stessi 705 parametri, stessi strati: senza attivazione la rete vale una retta, con la ReLU no. È il punto del modulo, e ora lo dimostri anche tu con le matrici.
#
# ## Tocca a te 5: due strati lineari sono uno
#
# Qui sotto c'è una rete a due strati **senza attivazione**: $W_2(W_1 x + b_1) + b_2$. Trova la matrice `W_unica` e il bias `b_unico`
# di un solo strato che calcola la stessa cosa: $(W_2 W_1)\,x + (W_2 b_1 + b_2)$.

# %%
rng_c = np.random.default_rng(3)
A1, c1 = rng_c.normal(size=(3, 4)), rng_c.normal(size=3)
A2, c2 = rng_c.normal(size=(2, 3)), rng_c.normal(size=2)


def due_strati(x):
    return A2 @ (A1 @ x + c1) + c2


# %% esercizio-5
# Tocca a te: due righe
W_unica = None
b_unico = None

# %%
controlla("la matrice unica",
          lambda: W_unica.shape == (2, 4) and all(np.allclose(W_unica @ v, due_strati(v) - due_strati(np.zeros(4)))
                                                  for v in np.random.default_rng(4).normal(size=(20, 4))),
          "è il prodotto delle due matrici, nell'ordine giusto: W_unica = A2 @ A1")
controlla("il bias unico",
          lambda: b_unico.shape == (2,) and np.allclose(b_unico, due_strati(np.zeros(4))),
          "il bias del primo strato passa dal secondo: b_unico = A2 @ c1 + c2")

# %%
if W_unica is not None and b_unico is not None:
    v = np.array([1.0, -2.0, 0.5, 3.0])
    print("due strati:", due_strati(v), " uno strato:", W_unica @ v + b_unico)

# %% [markdown]
# ## Ogni neurone ReLU aggiunge una piega
#
# Il profilo dei noleggi dei giorni feriali ha due picchi, alle 8 e alle 18. Una rete 1-K-1 con la ReLU, con ingresso l'ora,
# calcola $c + \sum_k v_k \max(0, \text{ora} - q_k)$: un neurone con peso $1$ e bias $-q_k$ è una **piega** in $q_k$,
# e il suo peso d'uscita $v_k$ dice di quanto cambia la pendenza. Qui sotto lo verifichiamo, e poi i pesi d'uscita si trovano
# con i minimi quadrati (il modulo e il suo strumento fanno lo stesso).

# %%
ora = np.arange(24.0)
profilo = dati[dati["feriale"] == 1].groupby("ora")["noleggi"].mean().to_numpy()


def matrice_pieghe(pieghe):
    """Le colonne: 1, l'ora (una piega in 0) e una ReLU per ogni piega."""
    return np.column_stack([np.ones(24), ora] + [np.maximum(0, ora - q) for q in pieghe])


def errore_pieghe(pieghe):
    """Il RMSE sul profilo, con i pesi d'uscita dei minimi quadrati."""
    B = matrice_pieghe(pieghe)
    coef = np.linalg.lstsq(B, profilo, rcond=None)[0]
    return float(np.sqrt(np.mean((B @ coef - profilo) ** 2)))


# un neurone con peso 1 e bias -q è proprio una piega in q
q = np.array([6.0, 8.0, 10.0, 16.0, 18.0, 20.0])
W1_p, b1_p = np.ones((6, 1)), -q
neuroni = np.maximum(0, ora[:, None] @ W1_p.T + b1_p)
print("i neuroni ReLU sono le pieghe:", np.allclose(neuroni, matrice_pieghe(q)[:, 2:]))
print(f"RMSE con nessuna piega (una retta): {errore_pieghe([]):.2f} noleggi")
print(f"RMSE con 6 pieghe equidistanti:     {errore_pieghe([3.5, 6.5, 10, 13, 16.5, 19.5]):.2f} noleggi")

# %% [markdown]
# ## Tocca a te 6: dove mettere le pieghe
#
# Sei pieghe, ma **dove**? Scrivi `pieghe`: una lista di sei ore (numeri tra 0 e 23) per cui `errore_pieghe(pieghe)` scende sotto **3 noleggi**.
# Guarda il grafico sopra e il profilo: servono una salita e una discesa per ogni picco.

# %% esercizio-6
# Tocca a te: una lista di sei numeri
pieghe = None

# %%
controlla("sei pieghe ben messe",
          lambda: len(pieghe) == 6 and all(0 <= p <= 23 for p in pieghe) and errore_pieghe(pieghe) < 3,
          "ci vogliono pieghe attorno ai due picchi: prima e dopo le 8, prima e dopo le 18")

# %%
if pieghe is not None:
    B = matrice_pieghe(pieghe)
    coef = np.linalg.lstsq(B, profilo, rcond=None)[0]
    fitta = np.linspace(0, 23, 231)
    curva = np.column_stack([np.ones_like(fitta), fitta] + [np.maximum(0, fitta - p) for p in pieghe]) @ coef
    plt.figure(figsize=(7, 3.5))
    plt.plot(ora, profilo, "o", label="noleggi medi (feriali)")
    plt.plot(fitta, curva, label=f"rete con {len(pieghe)} pieghe")
    plt.xlabel("ora del giorno")
    plt.ylabel("noleggi per ora")
    plt.legend()
    plt.show()
    print(f"RMSE: {errore_pieghe(pieghe):.2f} noleggi")

# %% [markdown]
# Il numero di neuroni conta meno di **dove** stanno le pieghe: nei moduli dopo non le sceglierai tu, le troverà l'addestramento.
#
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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/03-reti-strati.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai il confronto con `MLPRegressor` usando `activation="tanh"` e `activation="logistic"`: come vanno, a parità di epoche? Che cosa cambia se allunghi l'addestramento (`max_iter`)?
# - Quante pieghe servono per portare l'RMSE sotto 1,5? Prova a spostarle di una sola ora: quanto peggiora?
# - La rete dell'esempio calcola solo l'uscita: per sapere **come cambiare** i pesi servono le derivate all'indietro. È il modulo 5, la backpropagation.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def relu(z):
#     return np.maximum(0, z)
#
#
# def derivata_relu(z):
#     return (z > 0).astype(float)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def strato(a, W, b, g):
#     return g(W @ a + b)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def passaggio_in_avanti(x, strati):
#     a = x
#     for W, b, g in strati:
#         a = strato(a, W, b, g)
#     return a
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def conta_parametri(dimensioni):
#     totale = 0
#     for ingressi, uscite in zip(dimensioni[:-1], dimensioni[1:]):
#         totale += uscite * ingressi + uscite
#     return totale
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# W_unica = A2 @ A1
# b_unico = A2 @ c1 + c2
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# pieghe = [6, 8, 10, 16, 18, 20]
# ```

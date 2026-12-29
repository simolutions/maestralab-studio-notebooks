# %% [markdown]
# # 12 · Tensori e autograd in PyTorch
#
# Notebook del modulo 12 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/tensori-autograd).
#
# La domanda è: **come si fa a non scrivere più a mano la backpropagation?** Con PyTorch i gradienti li calcola `backward()`. Qui lo usi sui dati di
# *Borgofranco in bici*: crei i tensori delle ore e li standardizzi con il broadcasting, cadi (e ne esci) nella trappola delle forme, controlli i gradienti
# di PyTorch con quelli che avresti trovato a mano, e scrivi a mano il ciclo di addestramento di una rete 4-8-1.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli sono tutti giusti, compare il codice da scrivere
# nel modulo. Durata: circa 40 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

torch.manual_seed(0)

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


# Si divide per giorno, come in tutto il corso: resto 0-2 training, 3 validazione, 4 test (che qui non serve).
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
tr, va = torch.tensor(posto <= 2), torch.tensor(posto == 3)
colonne = ["ora", "feriale", "temperatura", "pioggia"]

print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I tensori
#
# Un **tensore** è l'array di PyTorch: una tabella di numeri con una forma (`.shape`) e un tipo di numeri (`dtype`). Si crea come un array di NumPy,
# ma i numeri con la virgola diventano `float32` (4 byte) e non `float64`, e gli interi diventano `int64`.

# %%
a = torch.tensor([1.0, 2.0, 3.0])
b_interi = torch.tensor([1, 2, 3])
c_numpy = torch.tensor(np.array([1.0, 2.0, 3.0]))
print("dtype:", a.dtype, b_interi.dtype, c_numpy.dtype)
print("forma, dimensioni, elementi:", a.shape, a.ndim, a.numel())
print("float32 → float64:", a.to(torch.float64).dtype)

# Un tensore di interi non può avere il gradiente: una derivata ha senso solo sui numeri con la virgola.
try:
    torch.tensor([1, 2, 3], requires_grad=True)
except RuntimeError as errore:
    print("Errore:", errore)

# %% [markdown]
# ## Tocca a te 1: le ore come tensori
#
# Costruisci due tensori `float32` a partire dalla tabella `dati`:
#
# - `X`: gli ingressi, una riga per ora e le quattro colonne di `colonne` (`ora`, `feriale`, `temperatura`, `pioggia`). Deve avere forma $(8760, 4)$;
# - `y`: i noleggi di ogni ora, un vettore di forma $(8760,)$.
#
# Ti serve `torch.tensor(...)` con un array di NumPy (`dati[colonne].to_numpy()`) e l'argomento `dtype=torch.float32`.

# %% esercizio-1
# Tocca a te: due righe
X = None
y = None

# %%
_Xn = dati[colonne].to_numpy(dtype=float)
_yn = dati["noleggi"].to_numpy(dtype=float)

controlla("il tensore X",
          lambda: tuple(X.shape) == (8760, 4) and X.dtype == torch.float32 and np.allclose(X.numpy(), _Xn),
          "X = torch.tensor(dati[colonne].to_numpy(), dtype=torch.float32)")
controlla("il tensore y",
          lambda: tuple(y.shape) == (8760,) and y.dtype == torch.float32 and np.allclose(y.numpy(), _yn),
          "y = torch.tensor(dati[\"noleggi\"].to_numpy(), dtype=torch.float32)")

# %% [markdown]
# ## Forme e broadcasting
#
# Le operazioni tra tensori sono elemento per elemento. Se le forme sono diverse, il **broadcasting** (le stesse regole di NumPy) le allinea **da destra**:
# in ogni posizione le due misure devono essere uguali, o una delle due deve valere 1 (o mancare), e il tensore più piccolo si ripete.
# È quello che succede nel passaggio in avanti di uno strato, $Z = X W^\top + b$: $XW^\top$ è $(m, n)$ e il bias $b$ è $(n,)$, ripetuto su ogni riga.

# %%
Z = torch.zeros(3, 4)          # tre ore, quattro neuroni
bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
print((Z + bias).shape)        # (3, 4): il bias si ripete su ogni riga
print(Z + bias)

# %% [markdown]
# ## Tocca a te 2: standardizzare con il broadcasting
#
# Gli ingressi hanno scale molto diverse (l'ora va da 0 a 23, la pioggia di solito è quasi zero). Standardizzali come nel corso 1 e nel modulo 10,
# con media e deviazione standard **del solo training** (la maschera `tr`):
#
# - `media` e `dev`: media e deviazione di ogni colonna di `X[tr]`, due tensori di forma $(4,)$ (usa `dim=0`);
# - `Xs`: `X` standardizzata, una sola riga: `(X - media) / dev`. La sottrazione tra $(8760, 4)$ e $(4,)$ è il broadcasting che hai appena visto.

# %% esercizio-2
# Tocca a te: tre righe
media = None
dev = None
Xs = None

# %%
_tr = posto <= 2
_media_np, _dev_np = _Xn[_tr].mean(axis=0), _Xn[_tr].std(axis=0, ddof=1)
controlla("media e deviazione del training",
          lambda: tuple(media.shape) == (4,) and tuple(dev.shape) == (4,)
          and np.allclose(media.numpy(), _media_np, rtol=1e-4) and np.allclose(dev.numpy(), _dev_np, rtol=1e-3),
          "media = X[tr].mean(dim=0); dev = X[tr].std(dim=0)")
controlla("la standardizzazione",
          lambda: tuple(Xs.shape) == (8760, 4)
          and np.allclose(Xs.numpy(), (_Xn - _media_np) / _dev_np, atol=1e-3)
          and np.allclose(Xs[tr].mean(dim=0).numpy(), 0, atol=1e-3),
          "Xs = (X - media) / dev")

# %%
if Xs is not None:
    print("medie delle colonne, sul training:", np.round(Xs[tr].mean(dim=0).numpy(), 3) + 0.0)
    print("deviazioni, sul training:         ", np.round(Xs[tr].std(dim=0).numpy(), 3))

# %% [markdown]
# ## La forma che inganna
#
# Il broadcasting è comodo ma allarga **in silenzio**. Una rete con un neurone di uscita dà le previsioni in una colonna, forma $(n, 1)$,
# mentre i noleggi veri letti da una colonna dei dati hanno forma $(n,)$. Per fare in fretta usiamo 2000 ore.
# Come previsione mettiamo i noleggi della stessa ora del giorno prima (la previsione più ingenua): una colonna di 2000 righe.

# %%
n = 2000
previsti = torch.tensor(_yn[:n], dtype=torch.float32).reshape(n, 1)    # i noleggi di ieri alla stessa ora
veri = torch.tensor(_yn[24:n + 24], dtype=torch.float32)                # i noleggi di oggi
print("previsti:", tuple(previsti.shape), " veri:", tuple(veri.shape))

# %% [markdown]
# ## Tocca a te 3: la differenza che non dà errore
#
# - `forma_differenza`: la forma di `previsti - veri` (calcolala, non indovinarla: `.shape`);
# - `mse_giusto`: l'errore quadratico medio **giusto**, una differenza per ora, con una sola riga. Prima porta `previsti` alla forma di `veri`
#   (`previsti.squeeze(1)` toglie la colonna), poi `((... - veri) ** 2).mean()`.

# %% esercizio-3
# Tocca a te: due righe
forma_differenza = None
mse_giusto = None

# %%
controlla("la forma della differenza",
          lambda: tuple(forma_differenza) == (2000, 2000),
          "forma_differenza = (previsti - veri).shape")
controlla("il costo giusto",
          lambda: np.isclose(float(mse_giusto), np.mean((_yn[:n] - _yn[24:n + 24]) ** 2), rtol=1e-4),
          "mse_giusto = ((previsti.squeeze(1) - veri) ** 2).mean()")

# %%
if forma_differenza is not None:
    sbagliato = ((previsti - veri) ** 2).mean().item()
    print(f"costo con le forme sbagliate: {sbagliato:.1f}  (quattro milioni di differenze invece di {n})")
    print(f"costo giusto:                 {float(mse_giusto):.1f}")

# %% [markdown]
# ## Il gradiente con `requires_grad`
#
# Un tensore creato con `requires_grad=True` viene **seguito** da PyTorch: ogni operazione che lo usa è registrata, e `backward()` calcola all'indietro
# il gradiente del costo rispetto a lui e lo scrive in `.grad`. È il neurone del modulo: con $w = 2$ e $L = (3w - 1)^2$ a mano viene $2 \cdot 5 \cdot 3 = 30$.

# %%
w = torch.tensor(2.0, requires_grad=True)
L_w = (3 * w - 1) ** 2
print("L =", L_w.item(), " nodo finale del grafo:", L_w.grad_fn)
L_w.backward()
print("w.grad =", w.grad.item())

# %% [markdown]
# ## Tocca a te 4: la rete 2-2-1 con l'autograd
#
# La rete del modulo 5, con gli stessi pesi e lo stesso esempio. I parametri `W`, `b`, `v`, `c` sono tensori che richiedono il gradiente.
# Scrivi il passaggio in avanti con le operazioni di PyTorch, **senza nessuna formula all'indietro**:
#
# - `h`: le sigmoidi dei due neuroni nascosti (`torch.sigmoid(W @ x + b)`);
# - `y_hat`: l'uscita lineare, $v \cdot h + c$;
# - `L`: il costo $(\hat{y} - y)^2$.
#
# Poi aggiungi tu **sotto** `L = ...` la riga `L.backward()`: i nove gradienti compaiono in `W.grad`, `b.grad`, `v.grad` e `c.grad`.

# %%
x = torch.tensor([1.0, 0.5])
y_es = torch.tensor(1.0)
W = torch.tensor([[0.5, -1.0], [1.0, 0.4]], requires_grad=True)
b = torch.tensor([0.0, -0.2], requires_grad=True)
v = torch.tensor([1.0, -0.5], requires_grad=True)
c = torch.tensor(0.2, requires_grad=True)

# %% esercizio-4
for p in (W, b, v, c):
    p.grad = None          # azzera i gradienti: così puoi rieseguire la cella senza che si sommino

# Tocca a te: tre righe, poi la riga L.backward()
h = None
y_hat = None
L = None

# %%
def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def _costo(W_, b_, v_, c_):
    """Il costo della rete 2-2-1 in NumPy (float64): serve solo ai controlli."""
    return float((v_ @ sigmoide(W_ @ x.numpy() + b_) + c_ - 1.0) ** 2)


def _numerico(f, valore, passo=1e-6):
    """Derivate a differenze centrate di f rispetto a ogni elemento di valore (un array)."""
    valore = np.array(valore, dtype=float)
    g = np.zeros_like(valore)
    for i in np.ndindex(valore.shape):
        piu, meno = valore.copy(), valore.copy()
        piu[i] += passo
        meno[i] -= passo
        g[i] = (f(piu) - f(meno)) / (2 * passo)
    return g


_W0, _b0, _v0, _c0 = (t.detach().numpy().astype(float) for t in (W, b, v, c))
controlla("i gradienti della rete 2-2-1",
          lambda: np.isclose(L.item(), _costo(_W0, _b0, _v0, _c0), rtol=1e-5)
          and np.allclose(W.grad.numpy(), _numerico(lambda t: _costo(t, _b0, _v0, _c0), _W0), atol=1e-5)
          and np.allclose(b.grad.numpy(), _numerico(lambda t: _costo(_W0, t, _v0, _c0), _b0), atol=1e-5)
          and np.allclose(v.grad.numpy(), _numerico(lambda t: _costo(_W0, _b0, t, _c0), _v0), atol=1e-5)
          and np.isclose(c.grad.item(), _numerico(lambda t: _costo(_W0, _b0, _v0, t[0]), [_c0])[0], atol=1e-5),
          "h = torch.sigmoid(W @ x + b); y_hat = v @ h + c; L = (y_hat - y_es) ** 2; e sotto, la riga L.backward()")

# %%
if W.grad is not None:
    arrotonda = lambda t_: np.round(t_.numpy().astype(float), 3).tolist()
    print("W.grad =", arrotonda(W.grad), " b.grad =", arrotonda(b.grad))
    print("v.grad =", arrotonda(v.grad), " c.grad =", round(c.grad.item(), 3))

# %% [markdown]
# Sono i nove gradienti del modulo 5 (là arrotondati a tre decimali), e questa volta non hai scritto una sola formula all'indietro.
#
# ## Tre gesti da non sbagliare
#
# **1. I gradienti si sommano.** `backward()` non sostituisce il contenuto di `.grad`: ci aggiunge il nuovo gradiente.

# %%
w = torch.tensor(1.0, requires_grad=True)
for giro in range(2):
    L_w = (w * 2.0 - 1.0) ** 2        # il passaggio in avanti si rifà a ogni giro
    L_w.backward()
    print(f"giro {giro + 1}: w.grad = {w.grad.item():.1f}")   # 2·(2−1)·2 = 4 la prima volta, poi 4 + 4
w.grad = None                         # così si azzera: lo fai a ogni giro, prima di backward()

# %% [markdown]
# **2. Un grafo si percorre una volta.** Dopo `backward()` PyTorch libera i valori conservati in avanti. Un secondo `backward()` sullo stesso `L` dà un errore:
# si rifà il passaggio in avanti, e il grafo è nuovo.
#
# **3. Quando i gradienti non servono, si spengono** con `torch.no_grad()`: per valutare la rete e per aggiornare i parametri.

# %%
L_w = (w * 2.0 - 1.0) ** 2
L_w.backward()
try:
    L_w.backward()
except RuntimeError as errore:
    print("Errore:", str(errore)[:62], "...")

with torch.no_grad():
    z_senza = w * 2.0
z_con = w * 2.0
print("dentro no_grad requires_grad =", z_senza.requires_grad, "; fuori =", z_con.requires_grad)

# %% [markdown]
# ## Una rete 4-8-1 sulle ore vere
#
# Ora la rete dei noleggi, in piccolo: 4 ingressi, 8 neuroni nascosti con la ReLU, un'uscita, cioè $4 \cdot 8 + 8 + 8 + 1 = 49$ parametri.
# I noleggi sono standardizzati (media e deviazione del training), gli ingressi anche. Da qui in poi usiamo una copia di riferimento della
# standardizzazione fatta con NumPy, così un errore negli esercizi sopra non blocca il resto. `Xt`, `yt` sono il training, `Xv`, `yv` la validazione.

# %%
_mediaY, _devY = _yn[_tr].mean(), _yn[_tr].std(ddof=1)
_Xs = torch.tensor((_Xn - _media_np) / _dev_np, dtype=torch.float32)
_ys = torch.tensor((_yn - _mediaY) / _devY, dtype=torch.float32)
Xt, yt, Xv, yv = _Xs[tr], _ys[tr], _Xs[va], _ys[va]

# il costo di chi prevede sempre la media del training: il riferimento da battere
baseline = ((yt.mean() - yv) ** 2).mean().item()
print(f"training {tuple(Xt.shape)}, validazione {tuple(Xv.shape)}; costo di validazione della media: {baseline:.3f}")


def nuova_rete(seme):
    """I quattro parametri W1, b1, W2, b2 (W: uscite × ingressi), con i pesi iniziali He del modulo 8."""
    g = torch.Generator().manual_seed(seme)
    W1 = (torch.randn(8, 4, generator=g) * (2 / 4) ** 0.5).requires_grad_()
    W2 = (torch.randn(1, 8, generator=g) * (2 / 8) ** 0.5).requires_grad_()
    return [W1, torch.zeros(8, requires_grad=True), W2, torch.zeros(1, requires_grad=True)]


print("parametri:", sum(p.numel() for p in nuova_rete(0)))

# %% [markdown]
# ## Tocca a te 5: il costo di un lotto
#
# Scrivi la funzione `costo_lotto(P, X_, y_)`, con `P = [W1, b1, W2, b2]`: il passaggio in avanti di un lotto, come nel modulo 6 ($Z = XW^\top + b$,
# ReLU, poi lo strato di uscita), e il **costo medio** (MSE) con i noleggi veri `y_`. Deve restituire **un numero solo** (un tensore a zero dimensioni),
# e `backward()` deve poterci arrivare.
#
# Attenzione alla forma: lo strato di uscita dà $(n, 1)$ e `y_` è $(n,)$.

# %% esercizio-5
costo_lotto = None

# %%
def _costo_numpy(P, X_, y_):
    """Costo e gradienti con la backpropagation a matrici del modulo 6, in NumPy: serve solo ai controlli."""
    W1, b1, W2, b2 = (p.detach().numpy().astype(float) for p in P)
    X_, y_ = X_.numpy().astype(float), y_.numpy().astype(float)
    Z1 = X_ @ W1.T + b1
    A1 = np.maximum(0, Z1)
    errore = (A1 @ W2.T + b2)[:, 0] - y_
    dY = (2 * errore / len(y_))[:, None]
    dZ1 = (dY @ W2) * (Z1 > 0)
    return np.mean(errore ** 2), [dZ1.T @ X_, dZ1.sum(axis=0), dY.T @ A1, dY.sum(axis=0)]


def _prova_costo_lotto():
    P = nuova_rete(3)
    X_, y_ = Xt[:32], yt[:32]
    L_ = costo_lotto(P, X_, y_)
    L_.backward()
    L_rif, G_rif = _costo_numpy(P, X_, y_)
    return L_.ndim == 0 and np.isclose(L_.item(), L_rif, rtol=1e-4) \
        and all(np.allclose(p.grad.numpy(), g, atol=1e-5, rtol=1e-4) for p, g in zip(P, G_rif))


controlla("il costo di un lotto e i suoi gradienti", _prova_costo_lotto,
          "Z1 = X_ @ W1.T + b1; A1 = torch.relu(Z1); y_hat = (A1 @ W2.T + b2).squeeze(1); return ((y_hat - y_) ** 2).mean()")

# %% [markdown]
# I gradienti di `backward()` coincidono con quelli del modulo 6, scritti a mano con le matrici: è quello che il controllo ha appena verificato.
# Ora la funzione per **valutare** (previsioni senza grafo, dentro `no_grad`), che useremo per la validazione e per i grafici.

# %%
def uscite(P, X_):
    """Le previsioni della rete (noleggi standardizzati), una per ora, senza costruire il grafo."""
    W1, b1, W2, b2 = P
    with torch.no_grad():
        return (torch.relu(X_ @ W1.T + b1) @ W2.T + b2).squeeze(1)


def costo_validazione(P):
    return ((uscite(P, Xv) - yv) ** 2).mean().item()


print(f"costo di validazione di una rete appena creata: {costo_validazione(nuova_rete(0)):.3f}")

# %% [markdown]
# ## Tocca a te 6: il ciclo di addestramento
#
# Completa `addestra(P, ...)`. A ogni passo estrae un mini-batch (già scritto) e tu scrivi i **cinque gesti** del ciclo, nell'ordine:
#
# 1. azzera i gradienti dei parametri (`p.grad = None`, per ogni `p` di `P`);
# 2. il costo del mini-batch, con la tua `costo_lotto(P, Xt[idx], yt[idx])`;
# 3. `L.backward()`;
# 4. l'aggiornamento di ogni parametro, $p \leftarrow p - \eta \cdot \text{grad}$, **dentro** `with torch.no_grad():` e cambiando `p` sul posto (`p -= ...`);
# 5. `costi.append(L.item())`, per tenere il costo di ogni passo.

# %% esercizio-6
def addestra(P, passi=3000, eta=0.05, lotto=64, seme=0):
    """Discesa del gradiente a mano su mini-batch casuali del training. Restituisce i costi di training, uno per passo."""
    g = torch.Generator().manual_seed(seme)
    costi = []
    for _ in range(passi):
        idx = torch.randint(0, len(yt), (lotto,), generator=g)
        # Tocca a te: i cinque gesti, in quest'ordine
    return costi

# %%
def _prova_ciclo():
    P = nuova_rete(0)
    prima = [p.detach().clone() for p in P]
    costi_ = addestra(P)
    return len(costi_) == 3000 and all(p.requires_grad for p in P) \
        and not any(torch.equal(p, q) for p, q in zip(P, prima)) \
        and np.mean(costi_[-100:]) < 0.6 * np.mean(costi_[:100]) \
        and costo_validazione(P) < 0.6 * baseline


controlla("il ciclo di addestramento", _prova_ciclo,
          "ogni passo: p.grad = None per ogni p; L = costo_lotto(P, Xt[idx], yt[idx]); L.backward(); poi, dentro torch.no_grad(), p -= eta * p.grad; costi.append(L.item())")

# %% [markdown]
# ## La rete addestrata
#
# Addestriamo la rete con il tuo ciclo e guardiamo due cose: il costo di training lungo i passi e, sulla validazione, le previsioni di una settimana
# contro i noleggi veri. La rete è piccola e senza `nn.Module`: il confronto con la media dice quanto ha imparato.

# %%
P_finale = nuova_rete(0)
try:
    costi_training = addestra(P_finale)
except Exception as errore:
    costi_training = []
    print("La funzione addestra dà un errore:", errore)

if len(costi_training) > 0:
    medio = np.convolve(costi_training, np.ones(50) / 50, mode="valid")
    plt.figure(figsize=(7, 3.5))
    plt.plot(medio, color="#1f6feb")
    plt.axhline(baseline, color="#6e7781", linestyle="--", label="chi prevede sempre la media (validazione)")
    plt.xlabel("passo (mini-batch da 64 ore)")
    plt.ylabel("costo (MSE, noleggi standardizzati)")
    plt.title("Costo di training, media mobile su 50 passi")
    plt.legend()
    plt.show()
    r2 = 1 - costo_validazione(P_finale) / float(yv.var(unbiased=False))
    print(f"costo di validazione {costo_validazione(P_finale):.3f} contro {baseline:.3f} della media; R² sulla validazione: {r2:.2f}")

# %%
if len(costi_training) > 0:
    settimana = slice(0, 7 * 24)
    veri_noleggi = yv[settimana] * _devY + _mediaY
    previsti_noleggi = uscite(P_finale, Xv)[settimana] * _devY + _mediaY
    plt.figure(figsize=(8, 3.5))
    plt.plot(veri_noleggi.numpy(), color="#6e7781", label="noleggi veri")
    plt.plot(previsti_noleggi.numpy(), color="#d1242f", label="previsti dalla rete 4-8-1")
    plt.xlabel("ora (7 giorni di validazione)")
    plt.ylabel("noleggi all'ora")
    plt.legend()
    plt.show()

# %% [markdown]
# La rete segue i picchi dei giorni lavorativi più o meno bene: ha solo 8 neuroni e vede l'ora come un numero, non come una categoria.
# Con più neuroni, gli ottimizzatori del modulo 7 e il modulo 13, va molto meglio.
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


ATTESI = 9
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/12-tensori-autograd.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Cambia la ReLU con la `tanh` (`torch.tanh`) in `costo_lotto`, senza toccare nient'altro: i gradienti sono ancora giusti? Che cosa avresti dovuto riscrivere a mano?
# - Controlla i gradienti con `torch.autograd.gradcheck`, che li confronta con le differenze finite: serve `torch.float64` e `requires_grad=True` sugli ingressi.
# - Nel modulo 13 i quattro tensori di `nuova_rete` diventeranno un `nn.Module`, e il ciclo che hai scritto sarà `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`: riconosci i cinque gesti?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# X = torch.tensor(dati[colonne].to_numpy(), dtype=torch.float32)
# y = torch.tensor(dati["noleggi"].to_numpy(), dtype=torch.float32)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# media = X[tr].mean(dim=0)
# dev = X[tr].std(dim=0)
# Xs = (X - media) / dev
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# forma_differenza = (previsti - veri).shape
# mse_giusto = ((previsti.squeeze(1) - veri) ** 2).mean()
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# h = torch.sigmoid(W @ x + b)
# y_hat = v @ h + c
# L = (y_hat - y_es) ** 2
# L.backward()
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def costo_lotto(P, X_, y_):
#     W1, b1, W2, b2 = P
#     A1 = torch.relu(X_ @ W1.T + b1)
#     y_hat = (A1 @ W2.T + b2).squeeze(1)
#     return ((y_hat - y_) ** 2).mean()
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# def addestra(P, passi=3000, eta=0.05, lotto=64, seme=0):
#     g = torch.Generator().manual_seed(seme)
#     costi = []
#     for _ in range(passi):
#         idx = torch.randint(0, len(yt), (lotto,), generator=g)
#         for p in P:
#             p.grad = None
#         L = costo_lotto(P, Xt[idx], yt[idx])
#         L.backward()
#         with torch.no_grad():
#             for p in P:
#                 p -= eta * p.grad
#         costi.append(L.item())
#     return costi
# ```

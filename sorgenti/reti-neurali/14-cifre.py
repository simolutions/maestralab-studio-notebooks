# %% [markdown]
# # 14 · Le prime immagini: le cifre
#
# Notebook del modulo 14 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/cifre).
#
# La domanda è: **una rete fatta di strati densi sa leggere le cifre di un'immagine, e che cosa le manca per leggerle come fa una persona?**
# Usi le 1797 immagini 8×8 di cifre scritte a mano di `load_digits` (*Optical Recognition of Handwritten Digits*, E. Alpaydin e C. Kaynak, UCI, licenza CC BY 4.0),
# che per *Borgofranco in bici* sono i numeri di telaio letti dalle foto. Scrivi in NumPy la softmax, la matrice di confusione e lo spostamento di un'immagine;
# la rete 64-32-10 la addestra PyTorch (ciclo di addestramento già scritto: lo trovi spiegato nel modulo 13).
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix

torch.set_default_dtype(torch.float64)

cifre = load_digits()

_esiti = {}


def controlla(nome, prova, suggerimento):
    """Scrive ✓ o ✗ con un suggerimento. Non si ferma mai con un errore."""
    try:
        giusto = bool(prova())
    except Exception:
        giusto = False
    _esiti[nome] = giusto
    print(f"✓ {nome}" if giusto else f"✗ {nome}: {suggerimento}")


print(f"{cifre.images.shape[0]} immagini di {cifre.images.shape[1]}×{cifre.images.shape[2]} pixel, {len(set(cifre.target))} cifre diverse")

# %% [markdown]
# ## Le cifre
#
# Ogni immagine è una griglia 8×8 di numeri da 0 (bianco) a 16 (nero). Qui ne vedi dieci, una per cifra.

# %%
fig, assi = plt.subplots(1, 10, figsize=(10, 1.4))
for cifra, asse in enumerate(assi):
    primo = int(np.flatnonzero(cifre.target == cifra)[0])
    asse.imshow(cifre.images[primo], cmap="Greys")
    asse.set_title(f"cifra {cifra}", fontsize=8)
    asse.axis("off")
plt.show()

immagine = cifre.images[7]
print("l'immagine numero 7 è un", cifre.target[7], "e questi sono i suoi pixel:")
print(immagine.astype(int))

# %% [markdown]
# ## Tocca a te 1: un'immagine è un vettore
#
# Una rete densa non vede una griglia: vede una fila di numeri. Prima di darla alla rete, ogni immagine si **appiattisce** in un vettore di 64 numeri,
# riga dopo riga, e si divide per 16 perché i pixel stiano tra 0 e 1.
#
# Scrivi `vettore`, l'appiattimento di `immagine` (64 numeri tra 0 e 1), e `X_tutte`, lo stesso per tutte le immagini insieme: una matrice con una
# riga per immagine (`cifre.images` ha forma 1797 × 8 × 8). Ti serve `reshape`.

# %% esercizio-1
# Tocca a te: due righe
vettore = None
X_tutte = None

# %%
controlla("il vettore di un'immagine",
          lambda: vettore.shape == (64,) and np.allclose(vettore, cifre.data[7] / 16),
          "vettore = immagine.reshape(64) / 16")
controlla("tutte le immagini",
          lambda: X_tutte.shape == (1797, 64) and np.allclose(X_tutte, cifre.data / 16),
          "X_tutte = cifre.images.reshape(len(cifre.images), 64) / 16")

# %% [markdown]
# `cifre.data` contiene le stesse immagini già appiattite, quindi da qui in poi uso quelle. Divido le immagini **per posizione**:
# nella lista, resto 0, 1 o 2 diviso per 5 vanno nel training, 3 nella validazione, 4 nel test. Il test si usa una volta sola, alla fine.

# %%
X = cifre.data / 16
etichette = cifre.target
immagini = cifre.images / 16

posto = np.arange(len(etichette)) % 5
indici_tr = np.flatnonzero(posto <= 2)
indici_va = np.flatnonzero(posto == 3)
indici_te = np.flatnonzero(posto == 4)
print(f"training {len(indici_tr)}, validazione {len(indici_va)}, test {len(indici_te)}")

X_t = torch.tensor(X)
y_t = torch.tensor(etichette)

# %% [markdown]
# ## Tocca a te 2: dieci punteggi, una softmax, un costo
#
# L'ultimo strato della rete ha dieci neuroni lineari: dieci punteggi (logit) per ogni immagine, uno per cifra. Scrivi in NumPy due funzioni, come nel modulo 4:
#
# - `softmax(Z)`: `Z` ha una riga per immagine e dieci colonne; restituisce le probabilità, riga per riga. Falla **stabile**: sottrai a ogni riga il suo massimo prima dell'esponenziale;
# - `entropia(Z, classi)`: il costo medio, cioè la media di $-\ln p_c$, con $p_c$ la probabilità che la riga dà alla classe vera (`classi` è un vettore di cifre, una per riga).

# %% esercizio-2
# Tocca a te: due funzioni
softmax = None
entropia = None

# %%
_Z = np.random.default_rng(1).normal(size=(6, 10)) * 3
_classi = np.random.default_rng(2).integers(0, 10, size=6)

controlla("la softmax",
          lambda: np.allclose(softmax(_Z), torch.softmax(torch.tensor(_Z), dim=1).numpy())
          and np.allclose(softmax(_Z).sum(axis=1), 1) and np.allclose(softmax(_Z + 1000), softmax(_Z)),
          "e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)")
controlla("l'entropia incrociata",
          lambda: np.isclose(entropia(_Z, _classi), F.cross_entropy(torch.tensor(_Z), torch.tensor(_classi)).item())
          and np.isclose(entropia(np.zeros((3, 10)), [0, 1, 2]), np.log(10)),
          "P = softmax(Z); return -np.mean(np.log(P[np.arange(len(classi)), classi]))")

# %% [markdown]
# ## La rete 64-32-10
#
# Una rete appena creata non sa nulla: le dieci probabilità sono quasi uguali, intorno a $1/10$, e il costo è vicino a $\ln 10$.
# Poi si addestra con Adam, mini-batch da 32 immagini, 100 epoche, come nei moduli prima. Il seme è fisso, quindi i numeri sono sempre gli stessi.

# %%
torch.manual_seed(0)
rete = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
ottimizzatore = torch.optim.Adam(rete.parameters(), lr=1e-3)
costo = nn.CrossEntropyLoss()
generatore = torch.Generator().manual_seed(0)

n_parametri = sum(p.numel() for p in rete.parameters())
with torch.no_grad():
    costo_iniziale = costo(rete(X_t[indici_tr]), y_t[indici_tr]).item()
print(f"parametri: {n_parametri}")
print(f"costo iniziale sul training: {costo_iniziale:.3f}  (ln 10 = {np.log(10):.3f})")

# %%
def accuratezza(indici):
    rete.eval()
    with torch.no_grad():
        return (rete(X_t[indici]).argmax(dim=1) == y_t[indici]).double().mean().item()


for epoca in range(100):
    rete.train()
    ordine = torch.tensor(indici_tr)[torch.randperm(len(indici_tr), generator=generatore)]
    for i in range(0, len(ordine), 32):
        lotto = ordine[i:i + 32]
        ottimizzatore.zero_grad()
        costo(rete(X_t[lotto]), y_t[lotto]).backward()
        ottimizzatore.step()
    if epoca in (0, 9, 49, 99):
        rete.eval()
        with torch.no_grad():
            c_tr = costo(rete(X_t[indici_tr]), y_t[indici_tr]).item()
            c_va = costo(rete(X_t[indici_va]), y_t[indici_va]).item()
        print(f"epoca {epoca + 1:3d}: costo training {c_tr:.3f}, costo validazione {c_va:.3f}")

print(f"accuratezza: training {accuratezza(indici_tr):.3f}, validazione {accuratezza(indici_va):.3f}")

# %% [markdown]
# Il training è quasi perfetto, la validazione un po' meno: normale. Il numero che conta, quello del **test**, lo guardiamo una volta sola, con la matrice di confusione.
#
# Per fare previsioni serve la modalità di valutazione e niente gradienti: lo mettiamo in una funzione, `previsioni`, che dato un blocco di immagini appiattite
# (una per riga) restituisce le cifre previste.

# %%
def previsioni(appiattite):
    """Le cifre previste per un blocco di immagini appiattite (una per riga, pixel già divisi per 16)."""
    rete.eval()
    with torch.no_grad():
        return rete(torch.tensor(appiattite)).argmax(dim=1).numpy()


vero_te = etichette[indici_te]
previsto_te = previsioni(X[indici_te])
print(f"accuratezza sul test: {np.mean(previsto_te == vero_te):.3f}")

# %% [markdown]
# ## Tocca a te 3: la matrice di confusione
#
# L'accuratezza è un numero solo. La **matrice di confusione** dice di più: la riga $i$, colonna $j$ conta quante volte una cifra vera $i$ è stata letta $j$.
# Scrivi la funzione `matrice_confusione(vero, previsto)` che restituisce una matrice 10×10 di interi: righe le cifre vere, colonne quelle previste.

# %% esercizio-3
# Tocca a te: la funzione
matrice_confusione = None

# %%
def _prova_confusione():
    rng = np.random.default_rng(3)
    for n, k in [(50, 10), (200, 10), (30, 4)]:
        vero_, previsto_ = rng.integers(0, k, size=n), rng.integers(0, k, size=n)
        M_ = np.asarray(matrice_confusione(vero_, previsto_))
        if M_.shape != (10, 10) or not np.array_equal(M_, confusion_matrix(vero_, previsto_, labels=range(10))):
            return False
    return True


controlla("la matrice di confusione", _prova_confusione,
          "M = np.zeros((10, 10), dtype=int); poi per ogni coppia (v, p) fai M[v, p] += 1 (o np.add.at(M, (vero, previsto), 1)); return M")

# %% [markdown]
# Da qui uso la matrice di scikit-learn, che è uguale alla tua. Sulle righe ci sono le cifre vere: la diagonale sono quelle lette giuste.

# %%
M_test = confusion_matrix(vero_te, previsto_te, labels=range(10))

plt.figure(figsize=(5, 4.5))
plt.imshow(M_test, cmap="Blues")
for i in range(10):
    for j in range(10):
        if M_test[i, j]:
            plt.text(j, i, M_test[i, j], ha="center", va="center", fontsize=8,
                     color="white" if M_test[i, j] > M_test.max() / 2 else "black")
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel("cifra prevista")
plt.ylabel("cifra vera")
plt.title("Matrice di confusione sul test")
plt.show()

errori = int(M_test.sum() - np.trace(M_test))
print(f"{errori} errori su {M_test.sum()} cifre")

# %% [markdown]
# ## Tocca a te 4: leggere la matrice per riga e per colonna
#
# Dalla matrice `M_test` ricava due vettori di dieci numeri:
#
# - `recall`: per ogni cifra vera, la frazione letta giusta, cioè il numero sulla diagonale diviso per il totale della **riga**;
# - `precisione`: per ogni cifra prevista, la frazione che lo è davvero, cioè il numero sulla diagonale diviso per il totale della **colonna**.
#
# Poi `cifra_peggiore`: la cifra con la recall più bassa (un numero intero da 0 a 9).

# %% esercizio-4
# Tocca a te: tre righe
recall = None
precisione = None
cifra_peggiore = None

# %%
controlla("recall e precisione",
          lambda: np.allclose(recall, np.diag(M_test) / M_test.sum(axis=1))
          and np.allclose(precisione, np.diag(M_test) / M_test.sum(axis=0)),
          "recall = np.diag(M_test) / M_test.sum(axis=1); precisione = np.diag(M_test) / M_test.sum(axis=0)")
controlla("la cifra peggiore",
          lambda: int(cifra_peggiore) == int(np.argmin(np.diag(M_test) / M_test.sum(axis=1))),
          "cifra_peggiore = int(np.argmin(recall))")

# %%
if recall is not None:
    print("recall per cifra:", np.round(recall, 3).tolist())
    print(f"la cifra più difficile è l'{cifra_peggiore}: letta giusta {recall[cifra_peggiore]:.3f}, contro un'accuratezza di {np.trace(M_test) / M_test.sum():.3f}")

# %% [markdown]
# ## Che cosa vede la rete
#
# La rete ha imparato a leggere le cifre... o a riconoscere pixel accesi in posizioni precise? Il primo strato ha 32 neuroni, ognuno con 64 pesi, uno per pixel.
# Rimessi in una griglia 8×8, i pesi di un neurone si possono guardare come un'immagine: in rosso i pixel che lo accendono, in blu quelli che lo spengono.

# %%
pesi = rete[0].weight.detach().numpy()
fig, assi = plt.subplots(1, 8, figsize=(10, 1.5))
for k, asse in enumerate(assi):
    limite = np.abs(pesi[k]).max()
    asse.imshow(pesi[k].reshape(8, 8), cmap="RdBu_r", vmin=-limite, vmax=limite)
    asse.set_title(f"neurone {k}", fontsize=8)
    asse.axis("off")
plt.show()

# %% [markdown]
# Ogni neurone guarda **posizioni**: il peso del pixel in alto a sinistra è un numero, quello del pixel accanto è un altro, e nessuno dei due sa che sono vicini.
# Che cosa succede se una cifra si sposta di un pixel? Per scoprirlo serve una funzione che sposti le immagini.
#
# ## Tocca a te 5: spostare un'immagine
#
# Scrivi `sposta(immagini, dx, dy)`: `immagini` è un array di forma (n, 8, 8); restituisce un array uguale in cui ogni immagine è spostata di `dx` colonne
# **a destra** e di `dy` righe **in basso** (se negativi, a sinistra e in alto). I pixel che escono dall'immagine si perdono, quelli che entrano sono 0 (bianco).
# La funzione deve andare bene per spostamenti di meno di 8 pixel e non deve modificare l'array che riceve.

# %% esercizio-5
# Tocca a te: la funzione
sposta = None

# %%
def _sposta(immagini_, dx=0, dy=0):
    """Il riferimento, pixel per pixel: serve solo ai controlli."""
    fuori = np.zeros_like(immagini_)
    for r in range(8):
        for c in range(8):
            if 0 <= r + dy < 8 and 0 <= c + dx < 8:
                fuori[:, r + dy, c + dx] = immagini_[:, r, c]
    return fuori


def _prova_sposta():
    campione = np.random.default_rng(4).random((5, 8, 8))
    copia = campione.copy()
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -2), (2, 0), (1, 1), (-3, 2), (0, 0)]:
        risultato = np.asarray(sposta(campione, dx, dy))
        if risultato.shape != campione.shape or not np.allclose(risultato, _sposta(campione, dx, dy)):
            return False
    return np.array_equal(campione, copia)


controlla("lo spostamento", _prova_sposta,
          "out = np.zeros_like(immagini) e copia nel posto spostato solo il pezzo che resta dentro: per dx > 0, out[:, :, dx:] = immagini[:, :, :8 - dx]; per dx < 0 le colonne vanno dall'altra parte; lo stesso per dy sulle righe")

# %% [markdown]
# ## Tocca a te 6: la rete davanti a una cifra spostata
#
# Sposta di **un pixel a destra** le 359 immagini del test (`immagini[indici_te]`, forma 359 × 8 × 8) e fai leggere alla rete le immagini spostate:
# `acc_spostata` è la frazione di cifre ancora lette giuste. Ti servono la tua `sposta`, un `reshape` a 64 colonne e la funzione `previsioni`.

# %% esercizio-6
# Tocca a te: tre righe
acc_spostata = None

# %%
controlla("l'accuratezza con la cifra spostata",
          lambda: np.isclose(acc_spostata,
                             np.mean(previsioni(_sposta(immagini[indici_te], 1, 0).reshape(-1, 64)) == vero_te)),
          "test_spostato = sposta(immagini[indici_te], 1, 0).reshape(-1, 64); acc_spostata = np.mean(previsioni(test_spostato) == vero_te)")

# %%
if sposta is not None:
    print("accuratezza sul test, con tutte le cifre spostate:")
    for nome, (dx, dy) in [("ferme", (0, 0)), ("1 pixel a destra", (1, 0)), ("1 pixel a sinistra", (-1, 0)),
                           ("1 pixel in alto", (0, -1)), ("1 pixel in basso", (0, 1)), ("2 pixel a destra", (2, 0))]:
        spostate = sposta(immagini[indici_te], dx, dy).reshape(-1, 64)
        print(f"  {nome:20s} {np.mean(previsioni(spostate) == vero_te):.3f}")

    fig, assi = plt.subplots(1, 3, figsize=(5, 2))
    for asse, (titolo, img) in zip(assi, [("ferma", immagini[indici_te[:1]]), ("a destra", sposta(immagini[indici_te[:1]], 1, 0)),
                                         ("in basso", sposta(immagini[indici_te[:1]], 0, 1))]):
        asse.imshow(img[0], cmap="Greys", vmin=0, vmax=1)
        asse.set_title(f"{titolo}: letta {previsioni(img.reshape(-1, 64))[0]}", fontsize=8)
        asse.axis("off")
    plt.show()

# %% [markdown]
# Per un occhio umano è sempre la stessa cifra. Per la rete, che vede 64 pesi legati a 64 posizioni, è un'immagine nuova: le due prove danno numeri molto diversi.
# Il rimedio non è una rete più grande, ma una rete che **riusi gli stessi pesi in ogni posizione**: sono le reti convoluzionali, il corso 3.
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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/14-cifre.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Addestra una rete nuova con le immagini del training **più** una copia spostata a caso di un pixel (data augmentation, modulo 9): quanto recupera sulle cifre spostate? E sulle cifre ferme?
# - Guarda le dieci uscite di una cifra sbagliata (`torch.softmax` sui punteggi): la rete era incerta o sicura e sbagliata? Che cosa ti dice del costo?
# - Aggiungi un dropout nello strato nascosto (modulo 9): cambiano la matrice di confusione e l'accuratezza sulle cifre spostate? Poi, nel modulo 15, rete e modello classico si confrontano su un progetto intero.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# vettore = immagine.reshape(64) / 16
# X_tutte = cifre.images.reshape(len(cifre.images), 64) / 16
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def softmax(Z):
#     e = np.exp(Z - Z.max(axis=1, keepdims=True))
#     return e / e.sum(axis=1, keepdims=True)
#
#
# def entropia(Z, classi):
#     classi = np.asarray(classi)
#     P = softmax(np.asarray(Z))
#     return -np.mean(np.log(P[np.arange(len(classi)), classi]))
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def matrice_confusione(vero, previsto):
#     M = np.zeros((10, 10), dtype=int)
#     for v, p in zip(vero, previsto):
#         M[v, p] += 1
#     return M
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# recall = np.diag(M_test) / M_test.sum(axis=1)
# precisione = np.diag(M_test) / M_test.sum(axis=0)
# cifra_peggiore = int(np.argmin(recall))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# def sposta(immagini, dx=0, dy=0):
#     fuori = np.zeros_like(immagini)
#     da_y, a_y = max(0, -dy), min(8, 8 - dy)
#     da_x, a_x = max(0, -dx), min(8, 8 - dx)
#     fuori[:, da_y + dy:a_y + dy, da_x + dx:a_x + dx] = immagini[:, da_y:a_y, da_x:a_x]
#     return fuori
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# test_spostato = sposta(immagini[indici_te], 1, 0).reshape(-1, 64)
# acc_spostata = np.mean(previsioni(test_spostato) == vero_te)
# ```

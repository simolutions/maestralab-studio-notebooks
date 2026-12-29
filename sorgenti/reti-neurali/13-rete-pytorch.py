# %% [markdown]
# # 13 · Una rete in PyTorch
#
# Notebook del modulo 13 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/rete-pytorch).
#
# La domanda è: **come si scrive in PyTorch la rete che prevede i noleggi di ogni ora, e come si controlla che sia meglio di una retta?**
# Usi le 8760 ore di *Borgofranco in bici*: scrivi la rete 4-32-16-1 del modulo 5 (705 parametri) come `nn.Module`, prepari i lotti con
# `DataLoader`, scrivi tu il ciclo di addestramento e quello di valutazione, la confronti con la regressione lineare sulle ore di validazione,
# salvi i pesi e li ricarichi. Il test si apre una volta sola, alla fine. Servono i tensori e `backward()`: il modulo 12 li presenta.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 35 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
import copy
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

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
# ## I dati: ore, giorni, tensori
#
# Gli ingressi sono quattro: `ora`, `feriale`, `temperatura`, `pioggia`. Il valore da prevedere sono i noleggi dell'ora, che dividiamo per 100
# (*noleggi in centinaia*) per tenerli vicini a 1, come gli ingressi.
#
# Le ore si dividono **per giorno**, così le 24 ore di uno stesso giorno stanno tutte dalla stessa parte: il resto del giorno diviso per 5
# vale 0, 1 o 2 per il training (219 giorni), 3 per la validazione (73), 4 per il test (73). Gli ingressi si standardizzano con la media e la
# deviazione **del solo training**. PyTorch lavora con tensori `float32`, e il bersaglio ha forma `(n, 1)` come l'uscita della rete.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
ingressi = dati[["ora", "feriale", "temperatura", "pioggia"]].to_numpy(float)
media, dev = ingressi[posto <= 2].mean(axis=0), ingressi[posto <= 2].std(axis=0)
X = torch.tensor((ingressi - media) / dev, dtype=torch.float32)
y = torch.tensor(dati["noleggi"].to_numpy() / 100, dtype=torch.float32).unsqueeze(1)

X_tr, y_tr = X[posto <= 2], y[posto <= 2]
X_va, y_va = X[posto == 3], y[posto == 3]
X_te, y_te = X[posto == 4], y[posto == 4]
print(f"training {tuple(X_tr.shape)}, validazione {tuple(X_va.shape)}, test {tuple(X_te.shape)}; bersaglio {tuple(y_tr.shape)}")

# %% [markdown]
# ## La rete come classe
#
# Una rete in PyTorch è un oggetto che eredita da `nn.Module`. Il costruttore (`__init__`) crea gli **strati**, ognuno con i suoi pesi e bias;
# il metodo `forward` dice come si passa dagli ingressi all'uscita. `nn.Linear(4, 32)` ha una matrice `weight` di forma `(32, 4)` (uscite × ingressi,
# come $W^{[1]}$) e un `bias` di 32 numeri. Il passaggio all'indietro non si scrive: lo costruisce l'autograd.

# %%
class ReteOre(nn.Module):
    def __init__(self):
        super().__init__()
        self.strato1 = nn.Linear(4, 32)
        self.strato2 = nn.Linear(32, 16)
        self.uscita = nn.Linear(16, 1)

    def forward(self, x):
        x = torch.relu(self.strato1(x))     # 4 ingressi -> 32 neuroni
        x = torch.relu(self.strato2(x))     # 32 -> 16
        return self.uscita(x)               # 16 -> 1: l'uscita è lineare, come nella regressione


for nome, p in ReteOre().named_parameters():
    print(f"{nome:16} forma {tuple(p.shape)}")
print("parametri in tutto:", sum(p.numel() for p in ReteOre().parameters()))

# %% [markdown]
# ## Tocca a te 1: la stessa rete con `nn.Sequential`
#
# Quando gli strati si applicano uno dopo l'altro, la classe non serve: `nn.Sequential(strato, strato, ...)` fa lo stesso lavoro.
# Scrivi in `modello` la **stessa rete** di `ReteOre`: `Linear(4, 32)`, `ReLU`, `Linear(32, 16)`, `ReLU`, `Linear(16, 1)`.
# La riga con il seme c'è già: tiene uguali i pesi iniziali a ogni esecuzione.

# %% esercizio-1
torch.manual_seed(0)

# Tocca a te: una riga (o poche) con nn.Sequential
modello = None

# %%
def _stessa_funzione(a, b):
    """True se i due moduli, con gli stessi pesi, danno le stesse uscite."""
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    with torch.no_grad():
        for pa, pb in zip(a.parameters(), b.parameters()):
            pa.copy_(pb)
        prova = torch.randn(7, 4)
        return torch.allclose(a(prova), b(prova), atol=1e-6)


controlla("la rete con nn.Sequential",
          lambda: isinstance(modello, nn.Sequential)
          and sum(p.numel() for p in modello.parameters()) == 705
          and _stessa_funzione(modello, ReteOre()),
          "nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))")

# %% [markdown]
# ## Tocca a te 2: i lotti con `DataLoader`
#
# Il training si fa a **mini-batch**: si prendono 64 ore alla volta, e ogni lotto dà un passo. `TensorDataset(X, y)` accoppia ogni riga di `X` con la sua
# riga di `y`, e `DataLoader(insieme, batch_size=..., shuffle=...)` li consegna a lotti.
#
# Scrivi due caricatori:
#
# - `caricatore_tr` sul training, lotti da **64**, con le ore **mescolate** a ogni epoca (con `generator=torch.Generator().manual_seed(0)`, per ripetere lo stesso ordine);
# - `caricatore_va` sulla validazione, lotti da **256**, **senza mescolare**: le ore devono restare nel loro ordine, per confrontarle una per una con i valori veri.

# %% esercizio-2
# Tocca a te: due DataLoader
caricatore_tr = None
caricatore_va = None

# %%
def _prova_caricatori():
    primo = next(iter(caricatore_va))
    somma = sum(float(yb.sum()) for _, yb in caricatore_tr)
    return (caricatore_tr.batch_size == 64 and len(caricatore_tr) == 83 and isinstance(caricatore_tr.sampler, RandomSampler)
            and np.isclose(somma, float(y_tr.sum()), rtol=1e-4)
            and caricatore_va.batch_size == 256 and len(caricatore_va) == 7 and isinstance(caricatore_va.sampler, SequentialSampler)
            and torch.equal(primo[0], X_va[:256]) and torch.equal(primo[1], y_va[:256]))


controlla("i due caricatori", _prova_caricatori,
          "DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True, generator=...) e DataLoader(TensorDataset(X_va, y_va), batch_size=256) con shuffle=False")

# %% [markdown]
# Le 5256 ore di training diventano 83 lotti: 82 da 64 ore e l'ultimo da 8 (`5256 = 82 · 64 + 8`). Ogni epoca fa 83 passi.

# %%
if caricatore_tr is not None:
    dimensioni = [len(xb) for xb, _ in caricatore_tr]
    print(f"{len(caricatore_tr)} lotti; i primi {dimensioni[:3]}, l'ultimo {dimensioni[-1]}")

# %% [markdown]
# ## Tocca a te 3: un'epoca di addestramento
#
# Scrivi la funzione `epoca(modello, caricatore, funzione_costo, ottimizzatore)`: **una passata su tutti i lotti**, che restituisce il costo medio
# dell'epoca come numero Python. Per ogni lotto `(xb, yb)`, i cinque passi del ciclo, **in quest'ordine**:
#
# 1. `ottimizzatore.zero_grad()`: azzera i gradienti del lotto prima;
# 2. `previsione = modello(xb)`: il passaggio in avanti;
# 3. `costo = funzione_costo(previsione, yb)`: il costo medio del lotto;
# 4. `costo.backward()`: i gradienti, all'indietro;
# 5. `ottimizzatore.step()`: il passo.
#
# Prima del ciclo metti `modello.train()`. Per la media dell'epoca somma `costo.item() * len(xb)` e dividi per il numero di ore:
# l'ultimo lotto è più piccolo degli altri, e una media di medie lo conterebbe troppo.

# %% esercizio-3
# Tocca a te: la funzione
epoca = None

# %%
def _prova_epoca():
    g = torch.Generator().manual_seed(3)
    Xp, yp = torch.randn(10, 4, generator=g), torch.randn(10, 1, generator=g)
    lotti = DataLoader(TensorDataset(Xp, yp), batch_size=4, shuffle=False)       # lotti da 4, 4 e 2
    torch.manual_seed(1)
    a = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 1))
    b = copy.deepcopy(a)
    ott_a, ott_b = torch.optim.SGD(a.parameters(), lr=0.1), torch.optim.SGD(b.parameters(), lr=0.1)
    totale = 0.0
    for xb, yb in lotti:                                  # il ciclo giusto, scritto per intero
        ott_b.zero_grad()
        costo = nn.functional.mse_loss(b(xb), yb)
        costo.backward()
        ott_b.step()
        totale += costo.item() * len(xb)
    ottenuto = epoca(a, lotti, nn.MSELoss(), ott_a)
    return (all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a.parameters(), b.parameters()))
            and isinstance(ottenuto, float) and np.isclose(ottenuto, totale / 10))


controlla("un'epoca di addestramento", _prova_epoca,
          "per ogni lotto: zero_grad, previsione, costo, backward, step; poi somma costo.item() * len(xb) e dividi per len(caricatore.dataset)")

# %% [markdown]
# ## Tocca a te 4: valutare senza imparare
#
# Valutare vuol dire guardare il costo su ore **mai usate per l'addestramento**, senza toccare niente. Scrivi `valuta(modello, caricatore, funzione_costo)`
# che restituisce due cose: il costo medio (un numero Python, pesato come prima) e le previsioni di tutte le ore, incollate nell'ordine del caricatore
# in un tensore di forma `(n, 1)`. Servono due righe in più rispetto al ciclo di training, e nessun `backward()`:
#
# - `modello.eval()`: spegne gli strati che in valutazione si comportano in un altro modo (dropout, batch normalization: in questa rete non ce ne sono, ma il codice si scrive giusto una volta);
# - `with torch.no_grad():` attorno ai passaggi in avanti: niente grafo dei gradienti, meno memoria.
#
# Per incollare i lotti c'è `torch.cat(lista)`.

# %% esercizio-4
# Tocca a te: la funzione
valuta = None

# %%
def _prova_valuta():
    g = torch.Generator().manual_seed(4)
    Xp, yp = torch.randn(10, 4, generator=g), torch.randn(10, 1, generator=g)
    lotti = DataLoader(TensorDataset(Xp, yp), batch_size=4, shuffle=False)
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 1))
    m.train()                                             # il dropout è acceso: valuta deve spegnerlo
    costo1, prev1 = valuta(m, lotti, nn.MSELoss())
    costo2, prev2 = valuta(m, lotti, nn.MSELoss())
    m.eval()
    with torch.no_grad():
        attese = m(Xp)
        atteso = nn.functional.mse_loss(attese, yp).item()
    return (tuple(prev1.shape) == (10, 1) and not prev1.requires_grad and torch.allclose(prev1, attese, atol=1e-6)
            and torch.equal(prev1, prev2) and isinstance(costo1, float) and np.isclose(costo1, atteso) and np.isclose(costo2, atteso))


controlla("la valutazione", _prova_valuta,
          "modello.eval(); with torch.no_grad(): per ogni lotto previsione = modello(xb), somma funzione_costo(...).item() * len(xb) e metti la previsione in una lista; poi torch.cat")

# %% [markdown]
# ## Addestriamo
#
# Con le tue funzioni il ciclo vero è corto: 60 epoche, Adam con learning rate 0,01 (modulo 7), il costo quadratico medio (`nn.MSELoss`).
# A ogni epoca si addestra una volta e si valuta una volta. I costi sono in *centinaia di noleggi al quadrato*, quindi piccoli.

# %%
if all(v is not None for v in (modello, caricatore_tr, caricatore_va, epoca, valuta)):
    funzione_costo = nn.MSELoss()
    ottimizzatore = torch.optim.Adam(modello.parameters(), lr=0.01)
    storia_tr, storia_va = [], []
    for e in range(1, 61):
        storia_tr.append(epoca(modello, caricatore_tr, funzione_costo, ottimizzatore))
        storia_va.append(valuta(modello, caricatore_va, funzione_costo)[0])
        if e in (1, 5, 10, 30, 60):
            print(f"epoca {e:2}: costo training {storia_tr[-1]:.4f}, costo validazione {storia_va[-1]:.4f}")

    plt.plot(range(1, 61), storia_tr, label="training")
    plt.plot(range(1, 61), storia_va, label="validazione")
    plt.yscale("log")
    plt.xlabel("Epoca")
    plt.ylabel("Costo (centinaia di noleggi al quadrato)")
    plt.legend()
    plt.show()
    costo_va, previsioni_va = valuta(modello, caricatore_va, funzione_costo)

# %% [markdown]
# ## La retta come riferimento
#
# Una rete va sempre confrontata con un modello più semplice, sulle stesse ore di validazione. Qui la regressione lineare del corso di Machine Learning
# sugli stessi quattro ingressi standardizzati (per l'R² la standardizzazione non conta: la retta è la stessa).

# %%
retta = LinearRegression().fit(X_tr.numpy(), y_tr.numpy())
previsioni_retta = retta.predict(X_va.numpy())
r2_retta = r2_score(y_va.numpy(), previsioni_retta)
rmse_retta = float(np.sqrt(np.mean((100 * (y_va.numpy() - previsioni_retta)) ** 2)))
print(f"regressione lineare: R² in validazione {r2_retta:.2f}, errore tipico {rmse_retta:.1f} noleggi")

# %% [markdown]
# ## Tocca a te 5: l'R² e l'errore tipico della rete
#
# Dalle `previsioni_va` della rete (in centinaia, forma `(n, 1)`) e da `y_va` calcola due numeri Python:
#
# - `r2_va`: $R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$, con le somme sui tensori;
# - `rmse_va`: la radice dello scarto quadratico medio **in noleggi** (moltiplica per 100 prima di elevare al quadrato), l'errore tipico per ora.

# %% esercizio-5
# Tocca a te: due righe
r2_va = None
rmse_va = None

# %%
def _riferimento_rete():
    modello.eval()
    with torch.no_grad():
        p = modello(X_va).numpy()
    return r2_score(y_va.numpy(), p), float(np.sqrt(np.mean((100 * (y_va.numpy() - p)) ** 2)))


controlla("l'R² della rete", lambda: np.isclose(float(r2_va), _riferimento_rete()[0], atol=1e-5) and r2_va > r2_retta,
          "r2_va = 1 - ((y_va - previsioni_va) ** 2).sum() / ((y_va - y_va.mean()) ** 2).sum(), poi .item()")
controlla("l'errore tipico", lambda: np.isclose(float(rmse_va), _riferimento_rete()[1], atol=1e-3),
          "rmse_va = (((y_va - previsioni_va) * 100) ** 2).mean().sqrt().item()")

# %%
if r2_va is not None:
    print(f"rete: R² in validazione {r2_va:.2f}, errore tipico {rmse_va:.1f} noleggi")
    print(f"retta: R² {r2_retta:.2f}, errore tipico {rmse_retta:.1f} noleggi")

# %% [markdown]
# ## Ora per ora
#
# Il caricatore di validazione non mescola, quindi `previsioni_va[i]` è la previsione dell'ora `i` di validazione, e si può mettere accanto al valore vero:
# ecco i primi tre giorni di validazione, 72 ore. Con `shuffle=True` le previsioni arriverebbero in un altro ordine e questo grafico sarebbe senza senso,
# mentre l'R² e il costo, che sono medie, non cambierebbero.

# %%
if all(v is not None for v in (modello, caricatore_tr, caricatore_va, epoca, valuta)):
    n = 72
    plt.plot(100 * y_va[:n, 0], label="noleggi veri")
    plt.plot(100 * previsioni_va[:n, 0], label="rete")
    plt.plot(100 * previsioni_retta[:n, 0], label="retta")
    plt.xlabel("Ore di validazione (72 ore, 3 giorni)")
    plt.ylabel("Noleggi nell'ora")
    plt.legend()
    plt.show()

# %% [markdown]
# ## Tocca a te 6: salvare e ricaricare
#
# Per riusare la rete senza riaddestrarla si salvano i **pesi**, non l'oggetto intero: `modello.state_dict()` è un dizionario che a ogni parametro
# associa il suo tensore, e `torch.save(dizionario, percorso)` lo scrive su file. Per ricaricarlo serve un modello **nuovo con la stessa architettura**:
# `nuovo.load_state_dict(torch.load(percorso, weights_only=True))`.
#
# Salva i pesi di `modello` in `percorso`, crea `nuovo` (un `nn.Sequential` uguale al primo, con pesi a caso), caricaci i pesi e mettilo in modalità valutazione.

# %% esercizio-6
percorso = Path(tempfile.gettempdir()) / "modello_noleggi.pt"

# Tocca a te: salva, crea nuovo, carica, eval
nuovo = None

# %%
def _prova_ricarica():
    salvato = torch.load(percorso, weights_only=True)
    with torch.no_grad():
        return (nuovo is not modello and not nuovo.training and isinstance(salvato, dict) and len(salvato) == 6
                and torch.allclose(nuovo(X_va), modello.eval()(X_va), atol=1e-6))


controlla("il modello ricaricato", _prova_ricarica,
          "torch.save(modello.state_dict(), percorso); nuovo = nn.Sequential(...); nuovo.load_state_dict(torch.load(percorso, weights_only=True)); nuovo.eval()")

# %% [markdown]
# ## Il test, una volta sola
#
# Il lavoro è finito e le scelte (architettura, learning rate, epoche) sono fatte con la validazione. Ora, **una volta sola**, si guarda il test con il modello
# ricaricato. Se lo guardassi per cambiare qualcosa, non sarebbe più un test.

# %%
if nuovo is not None:
    with torch.no_grad():
        p_te = nuovo(X_te)
    r2_te = r2_score(y_te.numpy(), p_te.numpy())
    r2_te_retta = r2_score(y_te.numpy(), retta.predict(X_te.numpy()))
    print(f"test: rete R² {r2_te:.2f}, retta R² {r2_te_retta:.2f}")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/13-rete-pytorch.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Rifai l'addestramento con `shuffle=False` sul training e con lotti da 8, da 64 e da 1752: come cambiano la curva di validazione e il tempo?
# - Aggiungi `nn.Dropout(0.2)` tra i due strati nascosti. Che cosa cambia nel costo di training e in quello di validazione, e perché `valuta` deve chiamare `eval()`?
# - Le cifre scritte a mano non sono numeri qualsiasi: nel modulo 14 la stessa struttura (caricatori, ciclo, valutazione) si usa per riconoscerle, con 10 uscite e un altro costo.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# torch.manual_seed(0)
#
# modello = nn.Sequential(
#     nn.Linear(4, 32), nn.ReLU(),
#     nn.Linear(32, 16), nn.ReLU(),
#     nn.Linear(16, 1),
# )
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# caricatore_tr = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True,
#                            generator=torch.Generator().manual_seed(0))
# caricatore_va = DataLoader(TensorDataset(X_va, y_va), batch_size=256, shuffle=False)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def epoca(modello, caricatore, funzione_costo, ottimizzatore):
#     modello.train()
#     totale = 0.0
#     for xb, yb in caricatore:
#         ottimizzatore.zero_grad()
#         previsione = modello(xb)
#         costo = funzione_costo(previsione, yb)
#         costo.backward()
#         ottimizzatore.step()
#         totale += costo.item() * len(xb)
#     return totale / len(caricatore.dataset)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def valuta(modello, caricatore, funzione_costo):
#     modello.eval()
#     totale, previsioni = 0.0, []
#     with torch.no_grad():
#         for xb, yb in caricatore:
#             previsione = modello(xb)
#             totale += funzione_costo(previsione, yb).item() * len(xb)
#             previsioni.append(previsione)
#     return totale / len(caricatore.dataset), torch.cat(previsioni)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# r2_va = (1 - ((y_va - previsioni_va) ** 2).sum() / ((y_va - y_va.mean()) ** 2).sum()).item()
# rmse_va = (((y_va - previsioni_va) * 100) ** 2).mean().sqrt().item()
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# percorso = Path(tempfile.gettempdir()) / "modello_noleggi.pt"
#
# torch.save(modello.state_dict(), percorso)
# nuovo = nn.Sequential(
#     nn.Linear(4, 32), nn.ReLU(),
#     nn.Linear(32, 16), nn.ReLU(),
#     nn.Linear(16, 1),
# )
# nuovo.load_state_dict(torch.load(percorso, weights_only=True))
# nuovo.eval()
# ```

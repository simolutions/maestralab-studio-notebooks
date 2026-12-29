# %% [markdown]
# # 9 · Regolarizzare una rete
#
# Notebook del modulo 9 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/regolarizzare).
#
# La domanda è: **se i dati sono pochi, come si impedisce a una rete grande di impararli a memoria?**
# Usi i noleggi all'ora di *Borgofranco in bici*, ma di una stazione immaginaria con soli 15 giorni di storia, e una rete 4-64-64-1
# in NumPy che deve dire se un'ora sarà **piena** (almeno 25 noleggi). Provi il weight decay, il dropout e l'early stopping, ognuno
# scritto da te nel pezzo essenziale, e confronti tutto sulla validazione. Il test si apre una volta sola, alla fine.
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
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## Quindici giorni di dati
#
# Le ore si dividono **per giorno**, come negli altri notebook: resto 0, 1, 2 (dopo la divisione per 5) training, resto 3 validazione,
# resto 4 test. Del training teniamo però **solo 15 giorni** scelti a caso (360 ore): è la storia di una stazione appena aperta.
# Validazione e test restano interi, 73 giorni ciascuno. I quattro ingressi (ora, feriale, temperatura, pioggia) sono standardizzati
# con la media e la deviazione **dei 15 giorni**, e il bersaglio è 1 se l'ora è piena, 0 altrimenti.

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione, test = posto <= 2, posto == 3, posto == 4
piena = (dati["noleggi"] >= 25).to_numpy(float)
ingressi = dati[["ora", "feriale", "temperatura", "pioggia"]].to_numpy(float)


def campione(seme, n_giorni=15):
    """15 giorni di training scelti a caso; validazione e test interi. Restituisce X e y di training, validazione, test."""
    scelti = np.random.default_rng(seme).choice(np.unique(giorno[training]), n_giorni, replace=False)
    piccolo = np.isin(giorno, scelti)
    media, dev = ingressi[piccolo].mean(axis=0), ingressi[piccolo].std(axis=0)
    dev = np.where(dev == 0, 1, dev)          # se in 15 giorni non piove mai, la pioggia ha deviazione 0
    X = (ingressi - media) / dev
    return X[piccolo], piena[piccolo], X[validazione], piena[validazione], X[test], piena[test]


X_tr, y_tr, X_va, y_va, X_te, y_te = campione(0)
print(f"training: {len(y_tr)} ore ({int(y_tr.sum())} piene), validazione: {len(y_va)} ore, test: {len(y_te)} ore")
print(f"prevedere sempre 'non piena' in validazione dà accuratezza {1 - y_va.mean():.3f}")

# %% [markdown]
# ## La rete e il suo ciclo di addestramento
#
# La rete ha due strati nascosti da 64 neuroni con la ReLU e un'uscita lineare (il **logit** $z$): sono $4 \cdot 64 + 64 + 64 \cdot 64 + 64 + 64 + 1 = 4545$
# parametri, contro 360 ore. Il costo è l'entropia incrociata binaria, i pesi partono con la scala di He (modulo 8), il passo è di Adam (modulo 7)
# sull'intero training, 300 epoche. Il codice qui sotto è già scritto: leggilo, ma non serve modificarlo.
# Tre cose da notare: `p` è la probabilità del dropout (0 = spento), `lam` è il weight decay $\lambda$, e i costi di training e di
# validazione sono misurati **a fine epoca con il dropout spento**, cioè in modalità valutazione.

# %%
def bce(z, y):
    """Entropia incrociata binaria media, calcolata sui logit z (stabile anche con logit grandi)."""
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))


def crea_pesi(dimensioni, rng):
    """Lista di coppie (W, b), W di forma uscite × ingressi, pesi normali con deviazione sqrt(2 / ingressi), bias zero."""
    return [(rng.normal(0, np.sqrt(2 / i), size=(o, i)), np.zeros(o)) for i, o in zip(dimensioni[:-1], dimensioni[1:])]


def passaggio(pesi, X, p=0.0, rng=None):
    """Passaggio in avanti. Con p > 0 (solo in training) ogni neurone nascosto si spegne con probabilità p."""
    Z, A, maschere = [], [X], []
    for l, (W, b) in enumerate(pesi):
        Z.append(A[-1] @ W.T + b)
        if l == len(pesi) - 1:                       # l'uscita non ha né ReLU né dropout
            A.append(Z[-1])
            maschere.append(None)
        else:
            a = np.maximum(0, Z[-1])
            if p > 0:
                maschera = (rng.random(a.shape) >= p) / (1 - p)
                a = a * maschera
                maschere.append(maschera)
            else:
                maschere.append(None)
            A.append(a)
    return Z, A, maschere


def costo_su(pesi, X, y, p=0.0, rng=None):
    return bce(passaggio(pesi, X, p, rng)[0][-1][:, 0], y)


def accuratezza(pesi, X, y):
    return np.mean((passaggio(pesi, X)[0][-1][:, 0] > 0) == y)


def addestra(pesi, p=0.0, lam=0.0, adamw=False, epoche=300, eta=0.01, seme=1):
    """Adam a lotto intero sul training. Restituisce la storia (costi e accuratezze a ogni epoca) e i pesi di ogni epoca."""
    pesi = [(W.copy(), b.copy()) for W, b in pesi]
    rng = np.random.default_rng(seme)
    par = [q for W, b in pesi for q in (W, b)]          # W0, b0, W1, b1, ... (riferimenti: si aggiornano sul posto)
    m = [np.zeros_like(q) for q in par]
    v = [np.zeros_like(q) for q in par]
    costo_tr, costo_va, acc_tr, acc_va, per_epoca = [], [], [], [], []
    for t in range(1, epoche + 1):
        Z, A, maschere = passaggio(pesi, X_tr, p, rng)
        dZ = ((sigmoide(Z[-1][:, 0]) - y_tr) / len(y_tr))[:, None]
        g = []
        for l in reversed(range(len(pesi))):
            g = [dZ.T @ A[l], dZ.sum(axis=0)] + g
            if l > 0:
                dA = dZ @ pesi[l][0]
                if maschere[l - 1] is not None:
                    dA = dA * maschere[l - 1]           # i neuroni spenti non ricevono gradiente
                dZ = dA * (Z[l - 1] > 0)
        for k, q in enumerate(par):
            gk = g[k]
            if lam and k % 2 == 0:                      # il weight decay riguarda i pesi W, non i bias
                if adamw:
                    q *= 1 - eta * lam                  # AdamW: il restringimento è fuori da Adam
                else:
                    gk = gk + lam * q                   # L2: il termine si somma al gradiente
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * gk ** 2
            q -= eta * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        costo_tr.append(costo_su(pesi, X_tr, y_tr))     # modalità valutazione: dropout spento
        costo_va.append(costo_su(pesi, X_va, y_va))
        acc_tr.append(accuratezza(pesi, X_tr, y_tr))
        acc_va.append(accuratezza(pesi, X_va, y_va))
        per_epoca.append([(W.copy(), b.copy()) for W, b in pesi])
    storia = {"costo_tr": np.array(costo_tr), "costo_va": np.array(costo_va), "acc_tr": np.array(acc_tr), "acc_va": np.array(acc_va)}
    return storia, per_epoca


pesi_iniziali = crea_pesi([4, 64, 64, 1], np.random.default_rng(0))
print("parametri:", sum(W.size + b.size for W, b in pesi_iniziali))

# %% [markdown]
# ## Senza regolarizzare
#
# Prima la rete così com'è. Guarda i due costi: quello di training scende quasi a zero, quello di validazione scende, poi risale.

# %%
risultati = {}


def prova(nome, **opzioni):
    """Addestra con le opzioni date e tiene la storia e i pesi finali."""
    storia, per_epoca = addestra(pesi_iniziali, **opzioni)
    risultati[nome] = {**storia, "pesi": per_epoca[-1], "per_epoca": per_epoca}
    print(f"{nome:<18} costo training {storia['costo_tr'][-1]:.3f}  validazione {storia['costo_va'][-1]:.3f}  "
          f"accuratezza training {storia['acc_tr'][-1]:.3f}  validazione {storia['acc_va'][-1]:.3f}")


prova("nessuna")
base = risultati["nessuna"]
migliore = int(np.argmin(base["costo_va"]))
print(f"il costo di validazione più basso è {base['costo_va'][migliore]:.3f}, all'epoca {migliore + 1} "
      f"(accuratezza {base['acc_va'][migliore]:.3f}); a fine addestramento vale {base['costo_va'][-1]:.3f}")

for t in sorted({10, 25, 50, migliore + 1, 100, 200, 300}):
    print(f"epoca {t:>3}: costo training {base['costo_tr'][t - 1]:.3f}  validazione {base['costo_va'][t - 1]:.3f}")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(range(1, 301), base["costo_tr"], "--", color="tab:orange", label="training")
ax.plot(range(1, 301), base["costo_va"], color="tab:blue", label="validazione")
ax.set_xlabel("Epoca")
ax.set_ylabel("Costo (entropia incrociata)")
ax.set_ylim(0, 1)
ax.legend()
plt.show()

# %% [markdown]
# Il training arriva a un'accuratezza quasi perfetta, e proprio per questo non dice niente: la rete ha 4545 parametri e 360 ore, ne
# ha abbastanza per ricordarle una per una. La validazione dice la verità. Nota anche una cosa: **il costo di validazione risale, ma
# l'accuratezza no**. Il costo punisce le previsioni sbagliate e *sicure di sé*; l'accuratezza guarda solo da che parte della soglia cadono.
#
# ## Tocca a te 1: il dropout
#
# Il **dropout** spegne a caso, in training, una parte dei neuroni di uno strato: ognuno resta acceso con probabilità $1 - p$. Per tenere
# la stessa somma attesa, i neuroni accesi si moltiplicano per $\frac{1}{1 - p}$.
#
# Scrivi la funzione `dropout(a, p, rng)`: riceve un array di attivazioni `a` e restituisce un array della stessa forma, con ogni
# elemento azzerato con probabilità `p` e gli altri moltiplicati per $\frac{1}{1-p}$. Per i numeri a caso usa `rng.random(a.shape)`.
# È quello che fa, in due righe, la funzione `passaggio` qui sopra.

# %% esercizio-1
# Tocca a te: la funzione
dropout = None

# %%
def _prova_dropout():
    a = np.arange(1.0, 7.0).reshape(2, 3)
    if not np.array_equal(dropout(a, 0.0, np.random.default_rng(0)), a):         # p = 0: non cambia niente
        return False
    uni = np.ones((400, 50))
    for p in (0.2, 0.5):
        u = dropout(uni, p, np.random.default_rng(1))
        if u.shape != uni.shape or not np.isclose((u == 0).mean(), p, atol=0.02):  # quanti spenti
            return False
        if not np.allclose(u[u != 0], 1 / (1 - p)) or not np.isclose(u.mean(), 1, atol=0.03):  # scala e media
            return False
        b = np.random.default_rng(2).normal(size=(30, 30))
        ub = dropout(b, p, np.random.default_rng(3))
        if not np.allclose(ub[ub != 0], (b / (1 - p))[ub != 0]):                   # gli accesi sono a / (1 - p)
            return False
    return True


controlla("il dropout in training", _prova_dropout,
          "maschera = rng.random(a.shape) >= p  (vero per i neuroni accesi); poi return a * maschera / (1 - p)")

# %% [markdown]
# ## Tocca a te 2: il weight decay
#
# Il **weight decay** punisce i pesi grandi: al costo si somma la penalità $\frac{\lambda}{2} \lVert W \rVert^2$, la somma dei quadrati di tutti i pesi $W$
# (i bias di solito no). Il gradiente della penalità è $\lambda W$, quindi il passo di discesa diventa $W \leftarrow W - \eta\,(g + \lambda W)$:
# a ogni passo i pesi si **restringono** di un fattore $1 - \eta\lambda$ prima di seguire il gradiente.
#
# Qui sotto c'è un mini-problema: una matrice di pesi `W`, i dati `Xm`, `ym`, il costo dei dati `costo_dati(W)` e il suo gradiente
# `g_dati`. Calcola, con $\lambda$ = `lam`: `penalita` (un numero), `d_W_totale` (il gradiente del costo **più** la penalità, della
# forma di `W`) e `W_dopo` (i pesi dopo un passo con `eta`).

# %%
Xm = np.array([[1.0, 0.5, -1.0], [0.0, 2.0, 1.0], [1.5, -0.5, 0.5]])
ym = np.array([[1.0, 0.0], [0.5, 1.0], [-1.0, 0.5]])
Wm = np.array([[0.5, -1.0, 2.0], [0.0, 1.5, -0.5]])
lam, eta = 0.1, 0.5


def costo_dati(W):
    """Errore quadratico medio sui tre esempi (somma sulle due uscite, media sugli esempi)."""
    return np.mean(np.sum((Xm @ W.T - ym) ** 2, axis=1))


g_dati = 2 / len(Xm) * (Xm @ Wm.T - ym).T @ Xm
print("costo dei dati:", round(costo_dati(Wm), 3))

# %% esercizio-2
# Tocca a te: tre righe
penalita = None
d_W_totale = None
W_dopo = None

# %%
def _numerico(f, valore, h=1e-6):
    """Derivate a differenze centrate di f rispetto a ogni elemento di valore (un array)."""
    valore = np.array(valore, dtype=float)
    g = np.zeros_like(valore)
    for i in np.ndindex(valore.shape):
        piu, meno = valore.copy(), valore.copy()
        piu[i] += h
        meno[i] -= h
        g[i] = (f(piu) - f(meno)) / (2 * h)
    return g


controlla("la penalità L2", lambda: np.isclose(penalita, lam / 2 * np.linalg.norm(Wm) ** 2),
          "penalita = lam / 2 * np.sum(Wm ** 2)")
controlla("il gradiente con il weight decay",
          lambda: np.allclose(d_W_totale, _numerico(lambda t: costo_dati(t) + lam / 2 * np.sum(t ** 2), Wm), atol=1e-6),
          "d_W_totale = g_dati + lam * Wm")
controlla("un passo con il weight decay",
          lambda: np.allclose(W_dopo, (1 - eta * lam) * Wm - eta * g_dati),
          "W_dopo = Wm - eta * d_W_totale")

# %% [markdown]
# Il controllo è il gradiente numerico del modulo 5, applicato al costo **con** la penalità: se il tuo `d_W_totale` è giusto, coincide.
# Nell'ultima riga vedi la forma "a restringimento": i pesi si moltiplicano per $1 - \eta\lambda$ e poi si sposta di $-\eta g$.
#
# Con Adam, però, c'è una differenza: se $\lambda W$ si somma al gradiente (**L2**, come fa `addestra` con `lam`), Adam lo divide per
# la radice di $v$ insieme al resto; in **AdamW** il restringimento $1 - \eta\lambda$ è fuori da Adam. La funzione `addestra` ha tutte
# e due le strade (`adamw=True`): ne riparli in *Per andare oltre*.
#
# ## Le altre regolarizzazioni
#
# Ora addestriamo la stessa rete, dalla stessa partenza, con il dropout (`p` = 0,2 e 0,5) e con il weight decay ($\lambda$ = 0,001 e 0,003). Più
# una variante senza costi in più: l'**early stopping**, cioè fermarsi all'epoca in cui il costo di validazione è minimo e tenere i pesi di
# quell'epoca (qui scelta con `np.argmin`; nel prossimo *Tocca a te* la scrivi tu).

# %%
prova("dropout 0,2", p=0.2)
prova("dropout 0,5", p=0.5)
prova("weight decay 0,001", lam=0.001)
prova("weight decay 0,003", lam=0.003)

k = int(np.argmin(base["costo_va"]))
risultati["early stopping"] = {
    "costo_tr": base["costo_tr"][:k + 1], "costo_va": base["costo_va"][:k + 1],
    "acc_tr": base["acc_tr"][:k + 1], "acc_va": base["acc_va"][:k + 1], "pesi": base["per_epoca"][k],
}
e = risultati["early stopping"]
print(f"{'early stopping':<18} costo training {e['costo_tr'][-1]:.3f}  validazione {e['costo_va'][-1]:.3f}  "
      f"accuratezza training {e['acc_tr'][-1]:.3f}  validazione {e['acc_va'][-1]:.3f}  (epoca {k + 1})")

fig, ax = plt.subplots(figsize=(7, 3.5))
for nome, stile in [("nessuna", "-"), ("dropout 0,2", "--"), ("weight decay 0,001", ":")]:
    ax.plot(range(1, 301), risultati[nome]["costo_va"], stile, label=nome)
ax.set_xlabel("Epoca")
ax.set_ylabel("Costo di validazione")
ax.set_ylim(0, 1)
ax.legend()
plt.show()

# %% [markdown]
# Guarda la tabella e il grafico. Il costo di validazione a fine addestramento è il numero da confrontare: l'accuratezza cambia poco.
# Ma è un solo campione di 15 giorni e un solo seme. Quanto è un caso? Ripetiamo con sei campioni diversi.

# %%
confronto = {"nessuna": {}, "dropout 0,2": {"p": 0.2}, "weight decay 0,001": {"lam": 0.001}}
finale = {nome: [] for nome in confronto}
for seme in range(6):
    X_tr, y_tr, X_va, y_va, _, _ = campione(seme)              # il test (le due variabili con _) non si guarda
    for nome, opzioni in confronto.items():
        storia, _ = addestra(pesi_iniziali, **opzioni)
        finale[nome].append(storia["costo_va"][-1])
X_tr, y_tr, X_va, y_va, X_te, y_te = campione(0)               # si torna al campione del notebook

for nome, costi in finale.items():
    meglio = "" if nome == "nessuna" else f"  (meglio di 'nessuna' in {sum(c < s for c, s in zip(costi, finale['nessuna']))} su 6)"
    print(f"{nome:<18} costo di validazione finale nei 6 campioni: {np.round(costi, 2).tolist()}{meglio}")

# %% [markdown]
# ## Tocca a te 3: l'early stopping
#
# L'early stopping si decide guardando **solo** il costo di validazione. Scrivi due funzioni, entrambe su una lista di costi di validazione (uno per epoca):
#
# - `epoca_migliore(costi)`: l'epoca con il costo più basso, **contando da 1** (la prima epoca è la 1);
# - `ferma_a(costi, pazienza)`: l'epoca in cui l'addestramento si ferma. Ci si ferma appena sono passate `pazienza` epoche senza battere il
#   miglior costo visto fino a lì. Se non succede mai, si arriva all'ultima epoca.
#
# Poi calcola `epoca_stop`, la migliore sulla curva di validazione di `base`, e `epoca_fermata`, dove ci si ferma con pazienza 20.

# %% esercizio-3
# Tocca a te: due funzioni e due numeri
epoca_migliore = None
ferma_a = None
epoca_stop = None
epoca_fermata = None

# %%
def _riferimento_ferma(costi, pazienza):
    migliore, quando = np.inf, 0
    for t, c in enumerate(costi, 1):
        if c < migliore:
            migliore, quando = c, t
        elif t - quando >= pazienza:
            return t
    return len(costi)


def _prova_funzioni_stop():
    rng = np.random.default_rng(4)
    curve = [[5, 4, 3, 3.5, 3.2, 3.1, 3.6, 4, 5], [3, 2, 1, 1, 0.5, 2], list(rng.random(40)), list(np.linspace(2, 1, 12))]
    return all(epoca_migliore(c) == int(np.argmin(c)) + 1 and ferma_a(c, 3) == _riferimento_ferma(c, 3) for c in curve)


controlla("le funzioni dell'early stopping", _prova_funzioni_stop,
          "epoca_migliore: return int(np.argmin(costi)) + 1; ferma_a: scorri le epoche tenendo il costo migliore e l'epoca in cui è comparso, e fermati quando t - quella epoca >= pazienza")
controlla("l'epoca dell'early stopping",
          lambda: epoca_stop == int(np.argmin(base["costo_va"])) + 1
          and epoca_fermata == _riferimento_ferma(base["costo_va"], 20),
          "epoca_stop = epoca_migliore(base['costo_va']); epoca_fermata = ferma_a(base['costo_va'], 20)")

# %%
if epoca_stop is not None and epoca_fermata is not None:
    print(f"migliore: epoca {epoca_stop}, ci si ferma all'epoca {epoca_fermata}: si sono risparmiate {300 - epoca_fermata} epoche su 300")

# %% [markdown]
# ## Tocca a te 4: scegliere sulla validazione
#
# Il **divario** di una configurazione è il costo di validazione meno il costo di training, a fine addestramento (per l'early stopping, all'epoca scelta):
# più è grande, più la rete ha imparato a memoria. Calcola il dizionario `divario`, con una voce per ogni nome di `risultati`, e poi
# `nome_migliore`: la configurazione con il **costo di validazione** più basso. Non il divario più piccolo, né l'accuratezza: il costo di validazione.
# Il test non serve ancora.

# %% esercizio-4
# Tocca a te: un dizionario e un nome
divario = None
nome_migliore = None

# %%
def _divario_riferimento():
    return {n: r["costo_va"][-1] - r["costo_tr"][-1] for n, r in risultati.items()}


controlla("il divario di ogni configurazione",
          lambda: set(divario) == set(risultati) and all(np.isclose(divario[n], d) for n, d in _divario_riferimento().items())
          and divario["nessuna"] > divario["weight decay 0,001"],
          "divario = {nome: r['costo_va'][-1] - r['costo_tr'][-1] for nome, r in risultati.items()}")
controlla("la configurazione migliore sulla validazione",
          lambda: nome_migliore == min(risultati, key=lambda n: risultati[n]["costo_va"][-1]),
          "nome_migliore = min(risultati, key=lambda nome: risultati[nome]['costo_va'][-1])")

# %%
if divario is not None and nome_migliore is not None:
    for nome, d in divario.items():
        print(f"{nome:<18} divario {d:.3f}")
    print("migliore sulla validazione:", nome_migliore)

# %% [markdown]
# ## Tocca a te 5: il dropout dimenticato acceso
#
# L'errore più comune: lasciare il dropout acceso quando si **valuta**. In PyTorch è il `model.eval()` dimenticato. Con la rete addestrata con `p = 0,5`
# (`risultati["dropout 0,5"]["pesi"]`) calcola il costo sulla validazione in due modi:
#
# - `costo_spento`: dropout spento (`p=0`), come si deve fare in valutazione;
# - `costi_accesi`: una lista di 20 costi, con il dropout **acceso** (`p=0.5`), ognuno con un generatore diverso, `np.random.default_rng(k)` per `k` da 0 a 19.
#
# Usa `costo_su(pesi, X_va, y_va, p, rng)`: con `p > 0` serve il generatore.

# %% esercizio-5
# Tocca a te: un numero e una lista di venti numeri
costo_spento = None
costi_accesi = None

# %%
_pesi_d = risultati["dropout 0,5"]["pesi"]
controlla("il costo con il dropout spento",
          lambda: np.isclose(costo_spento, bce(passaggio(_pesi_d, X_va)[0][-1][:, 0], y_va)),
          "costo_spento = costo_su(pesi, X_va, y_va)  (p vale 0 di default)")
controlla("il costo con il dropout acceso",
          lambda: len(costi_accesi) == 20 and len(set(np.round(costi_accesi, 6))) == 20
          and np.allclose(costi_accesi, [costo_su(_pesi_d, X_va, y_va, 0.5, np.random.default_rng(k)) for k in range(20)])
          and np.mean(costi_accesi) > costo_spento,
          "costi_accesi = [costo_su(pesi, X_va, y_va, 0.5, np.random.default_rng(k)) for k in range(20)]")

# %%
if costi_accesi is not None and costo_spento is not None:
    print(f"dropout spento: {costo_spento:.3f}; acceso, in 20 prove: da {min(costi_accesi):.3f} a {max(costi_accesi):.3f}, media {np.mean(costi_accesi):.3f}")

# %% [markdown]
# Con il dropout acceso il costo è più alto **e cambia a ogni prova**: la previsione non è più una funzione dell'ora. In valutazione si usa sempre la rete intera.
#
# ## Tocca a te 6: il test, una volta sola
#
# Hai scelto la configurazione sulla validazione: `nome_migliore`. Solo ora si apre il **test**. Calcola, per quella configurazione e con il dropout spento,
# `costo_test` e `acc_test` (l'accuratezza: la quota di ore con la classe giusta, soglia 0 sul logit). I pesi sono in `risultati[nome_migliore]["pesi"]`.
# Dopo questo numero non si torna indietro: se lo usassi per scegliere di nuovo, non sarebbe più un test.

# %% esercizio-6
# Tocca a te: due numeri
costo_test = None
acc_test = None

# %%
def _pesi_scelti():
    return risultati[min(risultati, key=lambda n: risultati[n]["costo_va"][-1])]["pesi"]


controlla("il costo e l'accuratezza sul test",
          lambda: np.isclose(costo_test, costo_su(_pesi_scelti(), X_te, y_te))
          and np.isclose(acc_test, np.mean((passaggio(_pesi_scelti(), X_te)[0][-1][:, 0] > 0) == y_te)),
          "costo_test = costo_su(pesi, X_te, y_te); acc_test = accuratezza(pesi, X_te, y_te), con pesi = risultati[nome_migliore]['pesi']")

# %%
if costo_test is not None:
    print(f"{nome_migliore}: costo sul test {costo_test:.3f}, accuratezza {acc_test:.3f} (in validazione: costo "
          f"{risultati[nome_migliore]['costo_va'][-1]:.3f}, accuratezza {risultati[nome_migliore]['acc_va'][-1]:.3f})")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/09-regolarizzare.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Addestra con `adamw=True` e `lam=0.003`, poi con `lam=0.3`: perché il primo quasi non cambia niente rispetto a `nessuna`? Guarda il fattore $1 - \eta\lambda$.
# - Combina dropout e weight decay (`p=0.2, lam=0.001`): il costo di validazione scende ancora, o basta uno dei due?
# - Con 60 giorni di training invece di 15 (`campione(0, 60)`), il divario tra training e validazione si riduce? Più dati sono la regolarizzazione più forte.
# - Il dropout ha una modalità di training e una di valutazione. Nel modulo 10 la batch normalization ne ha due, con una differenza ancora più sottile: quale?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def dropout(a, p, rng):
#     maschera = rng.random(a.shape) >= p      # vero per i neuroni che restano accesi
#     return a * maschera / (1 - p)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# penalita = lam / 2 * np.sum(Wm ** 2)
# d_W_totale = g_dati + lam * Wm
# W_dopo = Wm - eta * d_W_totale
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def epoca_migliore(costi):
#     return int(np.argmin(costi)) + 1
#
#
# def ferma_a(costi, pazienza):
#     migliore, quando = np.inf, 0
#     for t, c in enumerate(costi, 1):
#         if c < migliore:
#             migliore, quando = c, t
#         elif t - quando >= pazienza:
#             return t
#     return len(costi)
#
#
# epoca_stop = epoca_migliore(base["costo_va"])
# epoca_fermata = ferma_a(base["costo_va"], 20)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# divario = {nome: r["costo_va"][-1] - r["costo_tr"][-1] for nome, r in risultati.items()}
# nome_migliore = min(risultati, key=lambda nome: risultati[nome]["costo_va"][-1])
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# pesi = risultati["dropout 0,5"]["pesi"]
# costo_spento = costo_su(pesi, X_va, y_va)
# costi_accesi = [costo_su(pesi, X_va, y_va, 0.5, np.random.default_rng(k)) for k in range(20)]
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# pesi = risultati[nome_migliore]["pesi"]
# costo_test = costo_su(pesi, X_te, y_te)
# acc_test = accuratezza(pesi, X_te, y_te)
# ```

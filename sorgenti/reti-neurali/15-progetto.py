# %% [markdown]
# # 15 · Progetto end-to-end
#
# Notebook del modulo 15 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/progetto).
#
# La domanda è: **quanti noleggi ci saranno in ogni ora, per decidere dove portare le bici?** Prendi i noleggi all'ora di *Borgofranco in bici* e fai un progetto
# intero, dalla domanda alla relazione: la metrica, due baseline, la divisione per giorni, una rete in PyTorch, la scelta dell'architettura e del learning rate
# con la validazione, **un solo uso del test**. Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli sono
# tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 45 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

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
# ## La domanda e la metrica
#
# Chi gestisce il servizio vuole prevedere i **noleggi di ogni ora**, conoscendo l'ora, se il giorno è feriale, la temperatura e la pioggia. Serve una sola
# metrica, scelta *prima* di guardare i modelli: la **radice dell'errore quadratico medio** (RMSE), in **noleggi all'ora**. Si legge come "di quanti noleggi
# sbaglio, in un'ora tipica", e si confronta con l'ordine di grandezza dei noleggi.
#
# Si divide per **giorno**, non per ora: così le 24 ore di un giorno (che hanno lo stesso meteo) stanno tutte dalla stessa parte. I giorni con resto 0, 1 o 2
# (dividendo per 5) sono il training, quelli con resto 3 la validazione, quelli con resto 4 il **test**, che non si tocca fino al *Tocca a te 6*.
# Gli ingressi e i noleggi si standardizzano con media e deviazione **del solo training** (modulo 10).

# %%
giorno = np.arange(len(dati)) // 24
posto = giorno % 5
training, validazione, test = posto <= 2, posto == 3, posto == 4

colonne = ["ora", "feriale", "temperatura", "pioggia"]
X = dati[colonne].to_numpy(dtype=float)
y = dati["noleggi"].to_numpy(dtype=float)
media_X, dev_X = X[training].mean(axis=0), X[training].std(axis=0)
media_y, dev_y = y[training].mean(), y[training].std()

# gli stessi dati, standardizzati con le statistiche del training e in float32 (come vuole PyTorch)
Xs = ((X - media_X) / dev_X).astype(np.float32)
ys = ((y - media_y) / dev_y).astype(np.float32)

print(f"ore di training {training.sum()}, di validazione {validazione.sum()}, di test {test.sum()}")
print(f"noleggi per ora: media {y.mean():.1f}, massimo {y.max():.0f}")

# %% [markdown]
# ## Tocca a te 1: la media e il profilo per ora
#
# Prima baseline: chi prevede **sempre la media** dei noleggi del training. Calcola `rmse_media`, il suo RMSE sulle ore di validazione (in noleggi).
#
# Seconda baseline, quasi altrettanto semplice: il **profilo**, cioè la media dei noleggi del training per ogni coppia (`feriale`, `ora`). Calcola `profilo`,
# una serie di pandas con indice (`feriale`, `ora`): `dati[training].groupby(["feriale", "ora"])["noleggi"].mean()`.

# %% esercizio-1
# Tocca a te: la media del training e il profilo per ora
rmse_media = None
profilo = None

# %%
def _profilo_giusto(f, o):
    return y[training & (dati["feriale"].to_numpy() == f) & (dati["ora"].to_numpy() == o)].mean()


controlla("rmse_media",
          lambda: np.isclose(rmse_media, np.sqrt(np.sum((y[validazione] - y[training].mean()) ** 2) / validazione.sum())),
          "np.sqrt(np.mean((y[validazione] - y[training].mean()) ** 2)): la media è quella del training, non della validazione")
controlla("il profilo per ora",
          lambda: all(np.isclose(profilo.loc[(f, o)], _profilo_giusto(f, o)) for f in (0, 1) for o in range(24)),
          'profilo = dati[training].groupby(["feriale", "ora"])["noleggi"].mean(), con la maschera training')

# %%
def prevedi_profilo(maschera):
    """Le previsioni del profilo per le ore selezionate: la media del training della loro (feriale, ora)."""
    chiavi = list(zip(dati["feriale"][maschera], dati["ora"][maschera]))
    return profilo.loc[chiavi].to_numpy()


def rmse(previsti, veri):
    return float(np.sqrt(np.mean((previsti - veri) ** 2)))


if profilo is not None:
    rmse_profilo = rmse(prevedi_profilo(validazione), y[validazione])
    print(f"RMSE in validazione: media {rmse_media:.1f}, profilo per ora {rmse_profilo:.1f} noleggi all'ora")

# %% [markdown]
# ## Tocca a te 2: la regressione lineare
#
# La baseline "da libro" è la regressione lineare sulle quattro colonne grezze: `LinearRegression().fit(X[training], y[training])`. Calcola `rmse_lineare`,
# l'RMSE sulle ore di validazione. Sa fare meglio della media? E del profilo?

# %% esercizio-2
# Tocca a te: la regressione lineare sulle quattro colonne
rmse_lineare = None

# %%
def _lineare_giusta():
    A = np.column_stack([X[training], np.ones(training.sum())])
    coef = np.linalg.lstsq(A, y[training], rcond=None)[0]
    previsti = np.column_stack([X[validazione], np.ones(validazione.sum())]) @ coef
    return np.sqrt(np.mean((previsti - y[validazione]) ** 2))


controlla("rmse_lineare",
          lambda: np.isclose(rmse_lineare, _lineare_giusta()),
          "modello = LinearRegression().fit(X[training], y[training]); poi l'RMSE di modello.predict(X[validazione]) contro y[validazione]")

# %%
if rmse_lineare is not None:
    print(f"RMSE in validazione: media {rmse_media:.1f}, lineare sulle 4 colonne {rmse_lineare:.1f}, profilo per ora {rmse_profilo:.1f}")

# %% [markdown]
# Una retta non vede che i noleggi hanno **due picchi** (le 8 e le 18 dei giorni feriali): sulle quattro colonne grezze ci guadagna poco. Il corso di
# Machine Learning aggiustava il modello a mano, con l'ora come categoria e le interazioni con `feriale`. Si può fare anche qui, come **terza baseline**:
# la più forte tra quelle classiche. La rete dovrà batterla per meritarsi di esistere.

# %%
ore_one_hot = np.eye(24)[dati["ora"].to_numpy()]
feriale = dati["feriale"].to_numpy()[:, None]
X_mano = np.column_stack([ore_one_hot, ore_one_hot * feriale, feriale, dati[["temperatura", "pioggia"]].to_numpy()])
lineare_mano = LinearRegression().fit(X_mano[training], y[training])
rmse_lineare_mano = rmse(lineare_mano.predict(X_mano[validazione]), y[validazione])
print(f"RMSE in validazione, lineare con le feature fatte a mano: {rmse_lineare_mano:.1f} noleggi all'ora")

# %% [markdown]
# ## La rete
#
# La rete è una MLP: quattro ingressi, uno o due strati nascosti con la ReLU, un neurone di uscita **lineare** (è una regressione, modulo 4), costo MSE,
# ottimizzatore Adam. La funzione `crea_rete(struttura, seme)` costruisce la `nn.Sequential`: `struttura` è la tupla dei neuroni nascosti, per esempio `(32, 16)`.
# Il seme fissa i pesi iniziali (modulo 8: li sceglie `nn.Linear`). Per fare in fretta, l'addestramento sul training intero dura qualche secondo.

# %%
Xt, yt = torch.from_numpy(Xs[training]), torch.from_numpy(ys[training])[:, None]


def crea_rete(struttura, seme=0):
    """Una MLP 4 -> struttura -> 1 con la ReLU negli strati nascosti e l'uscita lineare."""
    torch.manual_seed(seme)
    dimensioni = [4, *struttura]
    strati = []
    for ingressi, uscite in zip(dimensioni[:-1], dimensioni[1:]):
        strati += [torch.nn.Linear(ingressi, uscite), torch.nn.ReLU()]
    return torch.nn.Sequential(*strati, torch.nn.Linear(dimensioni[-1], 1))


def caricatore(lotto, seme):
    """Il DataLoader del training: lotti mescolati a ogni epoca, con un generatore dal seme fisso."""
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=lotto, shuffle=True,
                                       generator=torch.Generator().manual_seed(seme))


print(crea_rete((32, 16)))
print("parametri:", sum(p.numel() for p in crea_rete((32, 16)).parameters()))

# %% [markdown]
# ## Tocca a te 3: misurare in noleggi, in valutazione
#
# Il costo con cui si addestra è un MSE sui noleggi **standardizzati**: un numero difficile da raccontare. Per la relazione serve l'RMSE in **noleggi**.
# Scrivi la funzione `rmse_noleggi(modello, maschera)`: per le ore selezionate da `maschera` (una delle tre maschere `training`, `validazione`, `test`),
#
# 1. mette il modello in **modalità valutazione** (`modello.eval()`): niente dropout acceso, niente statistiche del lotto (moduli 9 e 10);
# 2. calcola le previsioni **senza gradiente** (`with torch.no_grad():`) sugli ingressi `torch.from_numpy(Xs[maschera])`;
# 3. le riporta in noleggi (`* dev_y + media_y`) e restituisce l'RMSE contro `y[maschera]`, come **numero** di Python (`.item()` o `float(...)`).

# %% esercizio-3
# Tocca a te: la funzione
rmse_noleggi = None

# %%
def _rmse_giusto(modello, maschera):
    """Il conto fatto a mano in NumPy dai pesi del modello: gli strati lineari e la ReLU, il dropout è l'identità."""
    h = Xs[maschera].astype(float)
    strati = [s for s in modello if isinstance(s, torch.nn.Linear)]
    for k, s in enumerate(strati):
        h = h @ s.weight.detach().numpy().astype(float).T + s.bias.detach().numpy().astype(float)
        if k < len(strati) - 1:
            h = np.maximum(0, h)
    return float(np.sqrt(np.mean((h[:, 0] * dev_y + media_y - y[maschera]) ** 2)))


def _prova_rmse_noleggi():
    torch.manual_seed(7)
    m = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(6, 1))
    m.train()  # con il dropout acceso le previsioni cambierebbero a ogni chiamata
    a = rmse_noleggi(m, validazione)
    b = rmse_noleggi(m, validazione)
    return isinstance(a, float) and a == b and np.isclose(a, _rmse_giusto(m, validazione), rtol=1e-4) and torch.is_grad_enabled()


def _prova_rmse_altre_ore():
    m = crea_rete((5, 3), seme=2)
    return all(np.isclose(rmse_noleggi(m, mask), _rmse_giusto(m, mask), rtol=1e-4) for mask in (training, test))


controlla("rmse_noleggi in valutazione, con dropout nel modello", _prova_rmse_noleggi,
          "modello.eval(); with torch.no_grad(): previsti = modello(torch.from_numpy(Xs[maschera]))[:, 0]; poi float(...) di un RMSE in noleggi")
controlla("rmse_noleggi su altre ore", _prova_rmse_altre_ore,
          "le previsioni sono standardizzate: previsti * dev_y + media_y, e il confronto è con y[maschera], non con ys")

# %% [markdown]
# ## Tocca a te 4: il ciclo di addestramento
#
# Il ciclo del modulo 13, in una funzione: `addestra(struttura, eta, epoche=60, lotto=64, seme=0)` restituisce una terna
# `(modello, costi_training, costi_validazione)`. Dentro:
#
# - il modello è `crea_rete(struttura, seme)` e l'ottimizzatore è `torch.optim.Adam(modello.parameters(), lr=eta)`;
# - il `caricatore(lotto, seme)` si crea **una volta**, prima delle epoche: così a ogni epoca i lotti sono mescolati in un ordine nuovo;
# - a ogni epoca `modello.train()`, poi un passo per ogni lotto: `zero_grad`, previsione, `F.mse_loss`, `backward`, `step`;
# - alla fine di ogni epoca aggiungi alle due liste l'RMSE in noleggi, con la funzione appena scritta: `rmse_noleggi(modello, training)` e `rmse_noleggi(modello, validazione)`.
#
# Il test non c'entra: **solo training e validazione**.

# %% esercizio-4
# Tocca a te: la funzione
addestra = None

# %%
def _prova_addestra():
    modello, ct, cv = addestra((8,), 0.01, epoche=4, seme=3)
    if len(ct) != 4 or len(cv) != 4 or not ct[-1] < ct[0]:
        return False
    if not (np.isclose(ct[-1], _rmse_giusto(modello, training), rtol=1e-4) and np.isclose(cv[-1], _rmse_giusto(modello, validazione), rtol=1e-4)):
        return False
    iniziale = crea_rete((8,), 3)
    if all(torch.equal(a, b) for a, b in zip(modello.parameters(), iniziale.parameters())):
        return False
    return addestra((8,), 0.01, epoche=4, seme=3)[1] == ct


def _prova_addestra_impara():
    _, ct, cv = addestra((16, 8), 0.01, epoche=15, seme=0)
    return len(cv) == 15 and cv[-1] < 0.6 * rmse(y[training].mean(), y[validazione]) and cv[-1] < cv[0]


controlla("addestra: curve, pesi e ripetibilità", _prova_addestra,
          "ogni epoca: modello.train(), il ciclo sui lotti (zero_grad, mse_loss, backward, step), poi le due liste con rmse_noleggi; return modello, costi_training, costi_validazione")
controlla("addestra: la rete impara", _prova_addestra_impara,
          "dopo 15 epoche la validazione deve stare molto sotto la media: controlla di aver chiamato optimizer.step() e di non aver dimenticato zero_grad()")

# %%
if addestra is not None:
    modello_prova, ct, cv = addestra((32, 16), 0.01, epoche=30)
    plt.plot(range(1, 31), ct, label="training")
    plt.plot(range(1, 31), cv, label="validazione")
    plt.axhline(rmse_media, color="gray", linestyle=":", label="sempre la media")
    plt.xlabel("epoca")
    plt.ylabel("RMSE (noleggi all'ora)")
    plt.legend()
    plt.show()
    print(f"dopo 30 epoche, rete 4-32-16-1: training {ct[-1]:.1f}, validazione {cv[-1]:.1f} noleggi all'ora")

# %% [markdown]
# ## La scelta con la validazione
#
# Tre architetture (`(16,)`, `(32, 16)`, `(64, 32)`) per tre learning rate (0,001, 0,01, 0,03): **nove addestramenti**, 60 epoche ciascuno. Ogni configurazione si
# giudica sull'RMSE di **validazione** all'ultima epoca. Cambiano due cose, ma una alla volta si legge sulla tabella: righe per architettura, colonne per learning rate.
# Pesi iniziali e ordine dei lotti sono lo stesso (seme 0) in tutte.

# %%
STRUTTURE = [(16,), (32, 16), (64, 32)]
LEARNING_RATE = [0.001, 0.01, 0.03]

risultati, modelli, curve = {}, {}, {}
if addestra is not None:
    for struttura in STRUTTURE:
        for eta in LEARNING_RATE:
            modelli[(struttura, eta)], ct, cv = addestra(struttura, eta)
            risultati[(struttura, eta)] = cv[-1]
            curve[(struttura, eta)] = (ct, cv)
    tabella = pd.DataFrame([[risultati[(s, e)] for e in LEARNING_RATE] for s in STRUTTURE],
                           index=[str(s) for s in STRUTTURE], columns=[f"lr {e}" for e in LEARNING_RATE])
    print("RMSE di validazione (noleggi all'ora):")
    print(tabella.round(2))

# %% [markdown]
# ## Tocca a te 5: scegliere sulla validazione
#
# `risultati` è un dizionario: la chiave è la coppia (`struttura`, `eta`), il valore l'RMSE di validazione. Metti in `migliore` la **chiave** con il valore più basso
# e in `modello_migliore` il modello di quella configurazione (sta nel dizionario `modelli`, con la stessa chiave). Il test non si guarda: **si sceglie sulla validazione**.

# %% esercizio-5
# Tocca a te: la configurazione migliore e il suo modello
migliore = None
modello_migliore = None

# %%
controlla("la configurazione migliore",
          lambda: migliore == min(risultati, key=lambda k: risultati[k]) and len(risultati) == 9,
          "migliore = min(risultati, key=risultati.get): la chiave con il valore più basso")
controlla("il suo modello",
          lambda: modello_migliore is modelli[migliore],
          "modello_migliore = modelli[migliore]")

# %%
if migliore is not None:
    struttura_migliore, eta_migliore = migliore
    print(f"scelta: strati nascosti {struttura_migliore}, learning rate {eta_migliore}, RMSE di validazione {risultati[migliore]:.2f}")
    ct, cv = curve[migliore]
    plt.plot(range(1, len(ct) + 1), ct, label="training")
    plt.plot(range(1, len(cv) + 1), cv, label="validazione")
    plt.xlabel("epoca")
    plt.ylabel("RMSE (noleggi all'ora)")
    plt.legend()
    plt.show()

# %% [markdown]
# Quanto vale la differenza tra due configurazioni vicine? Prima di crederci, **cambia il seme**: stessa architettura e stesso learning rate, tre pesi iniziali diversi.
# Se la differenza tra due configurazioni sta dentro quella tra due semi, la scelta tra loro è una moneta.

# %%
if migliore is not None:
    per_seme = [addestra(struttura_migliore, eta_migliore, seme=s)[2][-1] for s in (0, 1, 2)]
    print("RMSE di validazione della configurazione scelta con tre semi:", [round(v, 2) for v in per_seme])
    print(f"media {np.mean(per_seme):.2f}, differenza tra il migliore e il peggiore {max(per_seme) - min(per_seme):.2f}")

# %% [markdown]
# ## Tocca a te 6: il test, una volta sola
#
# Ora, e solo ora, si apre il test. Calcola `rmse_test`, l'RMSE di `modello_migliore` sulle ore di test, e `rmse_profilo_test`, quello della baseline del profilo sulle
# stesse ore (usa `prevedi_profilo(test)`). Il numero non si usa per cambiare niente: se non ti piace, **non** si torna indietro a scegliere un'altra configurazione.

# %% esercizio-6
# Tocca a te: il test, una volta sola
rmse_test = None
rmse_profilo_test = None

# %%
def _profilo_test_giusto():
    previsti = np.array([_profilo_giusto(f, o) for f, o in zip(dati["feriale"][test], dati["ora"][test])])
    return np.sqrt(np.mean((previsti - y[test]) ** 2))


controlla("rmse_test",
          lambda: np.isclose(rmse_test, _rmse_giusto(modello_migliore, test), rtol=1e-4),
          "rmse_noleggi(modello_migliore, test)")
controlla("rmse_profilo_test",
          lambda: np.isclose(rmse_profilo_test, _profilo_test_giusto()),
          "rmse(prevedi_profilo(test), y[test])")
controlla("la rete batte il profilo sul test",
          lambda: rmse_test < rmse_profilo_test,
          "se la rete non batte il profilo, riguarda i controlli del modulo 11: le curve, il learning rate")

# %% [markdown]
# ## Gli errori da raccontare
#
# Una relazione onesta non dice solo il numero: dice **dove** il modello sbaglia. Qui sotto, l'RMSE di validazione del modello scelto per fasce di ore, accanto
# ai noleggi medi della fascia (il test non serve: la diagnosi si fa sulla validazione).

# %%
if migliore is not None:
    modello_migliore.eval()
    with torch.no_grad():
        previsti = modello_migliore(torch.from_numpy(Xs[validazione]))[:, 0].numpy() * dev_y + media_y
    ora_v, veri = dati["ora"].to_numpy()[validazione], y[validazione]
    fasce = {"notte (0-5)": (0, 5), "picco del mattino (7-9)": (7, 9), "giorno (10-16)": (10, 16), "picco della sera (17-19)": (17, 19), "sera (20-23)": (20, 23)}
    righe = []
    for nome, (da, a) in fasce.items():
        dentro = (ora_v >= da) & (ora_v <= a)
        righe.append([nome, veri[dentro].mean(), rmse(previsti[dentro], veri[dentro])])
    print(pd.DataFrame(righe, columns=["fascia", "noleggi medi", "RMSE"]).round(1).to_string(index=False))

# %%
if migliore is not None:
    for k, nome in enumerate(["una domenica", "un venerdì", "un mercoledì"]):
        ore_giorno = np.flatnonzero(validazione)[24 * k:24 * (k + 1)]
        plt.plot(range(24), y[ore_giorno], "o", color=f"C{k}", label=f"{nome}: veri")
        plt.plot(range(24), previsti[24 * k:24 * (k + 1)], "-", color=f"C{k}", label=f"{nome}: previsti")
    plt.xlabel("ora del giorno")
    plt.ylabel("noleggi all'ora")
    plt.legend(fontsize=7)
    plt.show()

# %% [markdown]
# ## La tabella per la relazione
#
# Tutti i modelli, confrontati con **lo stesso numero** (RMSE in noleggi all'ora) sulle **stesse ore** di validazione; il test solo per il modello scelto e per
# la baseline da battere. Questa è la tabella che va nella relazione d'esame.

# %%
if rmse_test is not None:
    print(f"{'modello':45s} {'validazione':>12s} {'test':>8s}")
    print(f"{'sempre la media':45s} {rmse_media:12.1f} {'':>8s}")
    print(f"{'regressione lineare, 4 colonne':45s} {rmse_lineare:12.1f} {'':>8s}")
    print(f"{'profilo per ora e feriale':45s} {rmse_profilo:12.1f} {rmse_profilo_test:8.1f}")
    print(f"{'lineare con feature fatte a mano':45s} {rmse_lineare_mano:12.1f} {'':>8s}")
    print(f"{'rete ' + str(migliore[0]) + ', lr ' + str(migliore[1]):45s} {risultati[migliore]:12.1f} {rmse_test:8.1f}")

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


ATTESI = 12
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/15-progetto.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Aggiungi un `torch.nn.Dropout(0.2)` dopo ogni ReLU (modulo 9) e rifai la griglia: il costo di validazione migliora? Attenzione alla modalità: `rmse_noleggi` mette `eval()`, il ciclo mette `train()`.
# - Cambia la divisione: scegli le ore **a caso** invece che per giorno e confronta l'RMSE di validazione. Che cosa ti aspetti, e che cosa vedi? Poi: la regola "per giorno" è giusta anche se qui la differenza è piccola?
# - Le 24 ore di un giorno sono una **sequenza**: la rete non sa che le 8 vengono dopo le 7. Quali modelli sfruttano l'ordine? È il tema del corso 3, *Architetture*: convoluzioni, reti ricorrenti, attention.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# rmse_media = np.sqrt(np.mean((y[validazione] - y[training].mean()) ** 2))
# profilo = dati[training].groupby(["feriale", "ora"])["noleggi"].mean()
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# modello_lineare = LinearRegression().fit(X[training], y[training])
# rmse_lineare = np.sqrt(np.mean((modello_lineare.predict(X[validazione]) - y[validazione]) ** 2))
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# def rmse_noleggi(modello, maschera):
#     modello.eval()
#     with torch.no_grad():
#         previsti = modello(torch.from_numpy(Xs[maschera]))[:, 0].numpy() * dev_y + media_y
#     return float(np.sqrt(np.mean((previsti - y[maschera]) ** 2)))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def addestra(struttura, eta, epoche=60, lotto=64, seme=0):
#     modello = crea_rete(struttura, seme)
#     ottimizzatore = torch.optim.Adam(modello.parameters(), lr=eta)
#     lotti = caricatore(lotto, seme)
#     costi_training, costi_validazione = [], []
#     for _ in range(epoche):
#         modello.train()
#         for xb, yb in lotti:
#             ottimizzatore.zero_grad()
#             costo = torch.nn.functional.mse_loss(modello(xb), yb)
#             costo.backward()
#             ottimizzatore.step()
#         costi_training.append(rmse_noleggi(modello, training))
#         costi_validazione.append(rmse_noleggi(modello, validazione))
#     return modello, costi_training, costi_validazione
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# migliore = min(risultati, key=risultati.get)
# modello_migliore = modelli[migliore]
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# rmse_test = rmse_noleggi(modello_migliore, test)
# rmse_profilo_test = rmse(prevedi_profilo(test), y[test])
# ```

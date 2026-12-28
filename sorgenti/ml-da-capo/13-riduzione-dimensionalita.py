# %% [markdown]
# # 13 · Riduzione della dimensionalità
#
# Notebook del modulo 13 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/riduzione-dimensionalita).
#
# Usa i dati di *Borgofranco in bici*: le 400 bici della flotta, con quattro colonne dei sensori (km del mese, vibrazione,
# frenate brusche, età in mesi). La domanda è se si possono riassumere quattro colonne con unità diverse in due o tre,
# senza perdere quello che conta: è il lavoro della **PCA**.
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOCALE = Path("dati/bici.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/bici.csv"
bici = pd.read_csv(LOCALE if LOCALE.exists() else URL)

_esiti = {}


def controlla(nome, prova, suggerimento):
    """Scrive ✓ o ✗ con un suggerimento. Non si ferma mai con un errore."""
    try:
        giusto = bool(prova())
    except Exception:
        giusto = False
    _esiti[nome] = giusto
    print(f"✓ {nome}" if giusto else f"✗ {nome}: {suggerimento}")


print(f"{len(bici)} bici, colonne: {', '.join(bici.columns)}")

# %% [markdown]
# ## Quattro colonne, quattro unità
#
# La PCA lavora su numeri, non su unità di misura. Guarda quanto sono diverse le varianze delle quattro colonne dei sensori:
# i km si contano in centinaia, la vibrazione in unità. La colonna `tipo` (elettrica o muscolare) e la colonna `guasta`
# **non** entrano nella PCA: ci serviranno alla fine, solo per controllare.

# %%
FEATURE = ["km_mese", "vibrazione", "frenate_brusche", "eta_mesi"]
X = bici[FEATURE]

print("varianza di ogni colonna:")
print(X.var().round(2))

plt.scatter(X["km_mese"], X["vibrazione"], s=12, alpha=0.6)
plt.xlabel("km percorsi nel mese")
plt.ylabel("vibrazione del telaio (mm/s)")
plt.show()

# %% [markdown]
# ## Tocca a te 1: standardizzare
#
# Porta le quattro colonne di `X` a media 0 e deviazione standard 1 (con il divisore $m$, come fa `StandardScaler`).
# Scrivi il risultato nella variabile `Z`: una matrice con 400 righe e 4 colonne.

# %% esercizio-1
# Tocca a te: StandardScaler().fit_transform(...)
Z = None

# %%
# Le colonne standardizzate "vere", calcolate a mano: servono ai controlli, che non dipendono dalle tue variabili.
_Z_vera = ((X - X.mean()) / X.std(ddof=0)).to_numpy()

controlla("le colonne sono standardizzate", lambda: np.allclose(np.asarray(Z), _Z_vera),
          "Z = StandardScaler().fit_transform(X)")

# %% [markdown]
# ## La matrice di covarianza
#
# Con le colonne standardizzate la covarianza di due colonne è la loro correlazione (a meno di $m/(m-1)$). I numeri fuori
# dalla diagonale dicono quali colonne si muovono insieme.

# %%
Zs = StandardScaler().fit_transform(X)  # le stesse colonne standardizzate, per le celle guidate
print(pd.DataFrame(np.cov(Zs, rowvar=False), index=FEATURE, columns=FEATURE).round(2))

# %% [markdown]
# Km, vibrazione e frenate salgono insieme; l'età non è legata a nessuna delle altre.
#
# ## Tocca a te 2: autovalori e autovettori
#
# Scrivi in `covarianza` la matrice di covarianza di `Z` (`np.cov`, con le colonne come variabili: `rowvar=False`).
# Poi trovane gli autovalori con `np.linalg.eigh` e scrivili in `autovalori`, **dal più grande al più piccolo**
# (`eigh` li dà in ordine crescente).

# %% esercizio-2
# Tocca a te
covarianza = None
autovalori = None

# %%
controlla("la matrice di covarianza", lambda: np.allclose(covarianza, _Z_vera.T @ _Z_vera / (len(_Z_vera) - 1)),
          "covarianza = np.cov(Z, rowvar=False)")
controlla("gli autovalori in ordine decrescente",
          lambda: np.allclose(autovalori, PCA().fit(_Z_vera).explained_variance_),
          "autovalori = np.linalg.eigh(covarianza)[0][::-1]")
if autovalori is not None:
    print("autovalori:", np.round(autovalori, 3))

# %% [markdown]
# ## La PCA di scikit-learn
#
# `PCA` fa lo stesso conto: gli autovalori sono la `explained_variance_`, la loro quota sul totale è la varianza spiegata.
# Le righe di `components_` sono le componenti, con un peso per ogni colonna.

# %%
pca = PCA().fit(Zs)
coordinate = pca.transform(Zs)  # le coordinate di ogni bici sulle componenti

quote = pca.explained_variance_ratio_
print("quota di varianza:", np.round(quote, 3))
print("quota cumulata:   ", np.round(np.cumsum(quote), 3))

plt.bar(range(1, 5), quote * 100)
plt.xticks(range(1, 5), [f"componente {k}" for k in range(1, 5)])
plt.ylabel("varianza spiegata (%)")
plt.show()

print(pd.DataFrame(pca.components_, columns=FEATURE, index=[f"componente {k}" for k in range(1, 5)]).round(3))

# %% [markdown]
# Leggi i pesi per righe. La prima componente mescola km, vibrazione e frenate con pesi simili (un indice di quanto la bici
# è usata e sollecitata), la seconda è quasi solo età. Non è una colonna del file: è una combinazione.
#
# ## Tocca a te 3: quante componenti
#
# Quante componenti servono per tenere almeno il **90%** della varianza? Scrivi il numero in `n_componenti`.
# Guarda la quota cumulata qui sopra.

# %% esercizio-3
# Tocca a te
n_componenti = None

# %%
def _autovalori_veri():
    return np.sort(np.linalg.eigvalsh(np.cov(_Z_vera, rowvar=False)))[::-1]


controlla("componenti per il 90% della varianza",
          lambda: n_componenti == int(np.argmax(np.cumsum(_autovalori_veri()) / _autovalori_veri().sum() >= 0.90)) + 1,
          "guarda np.cumsum(quote): il primo posto in cui il valore arriva a 0.90, contato da 1")

# %% [markdown]
# Con la quota fissata, `PCA(n_components=0.90)` sceglie il numero da sola: provaci.

# %%
print("PCA(n_components=0.90) tiene", PCA(n_components=0.90).fit(Zs).n_components_, "componenti")

# %% [markdown]
# ## Le bici sul piano delle prime due componenti
#
# Coloriamo le bici per `tipo`: la PCA non l'ha mai visto, eppure la prima componente separa le elettriche dalle muscolari.
# Così si controlla un'interpretazione con qualcosa che la PCA non ha usato.

# %%
elettrica = (bici["tipo"] == "elettrica").to_numpy()
plt.scatter(coordinate[~elettrica, 0], coordinate[~elettrica, 1], s=12, alpha=0.6, label="muscolare")
plt.scatter(coordinate[elettrica, 0], coordinate[elettrica, 1], s=12, alpha=0.6, label="elettrica")
plt.xlabel("prima componente")
plt.ylabel("seconda componente")
plt.legend()
plt.show()

print("media della prima componente per tipo:")
print(pd.Series(coordinate[:, 0]).groupby(bici["tipo"].to_numpy()).mean().round(2))

# %% [markdown]
# ## Tocca a te 4: ricostruire le bici
#
# Tieni **due** componenti. Addestra una `PCA(n_components=2)` su `Z` e chiamala `pca_due`. Scrivi in `Z_ricostruiti` le bici
# ricostruite nello spazio standardizzato (`transform` e poi `inverse_transform`). Poi scrivi in `errore_medio` l'errore
# quadratico medio di ricostruzione: la media, sulle 400 bici, della somma dei quadrati delle differenze tra `Z` e `Z_ricostruiti`.

# %% esercizio-4
# Tocca a te
pca_due = None
Z_ricostruiti = None
errore_medio = None

# %%
def _ricostruite_vere():
    V = np.linalg.eigh(np.cov(_Z_vera, rowvar=False))[1][:, ::-1][:, :2]  # i due autovettori più grandi
    return _Z_vera @ V @ V.T  # le colonne sono già centrate: proiettare e tornare indietro




controlla("le bici ricostruite con due componenti", lambda: np.allclose(Z_ricostruiti, _ricostruite_vere()),
          "pca_due = PCA(n_components=2).fit(Z); Z_ricostruiti = pca_due.inverse_transform(pca_due.transform(Z))")
controlla("l'errore medio di ricostruzione",
          lambda: np.isclose(errore_medio, (len(_Z_vera) - 1) / len(_Z_vera) * np.sort(np.linalg.eigvalsh(np.cov(_Z_vera, rowvar=False)))[:2].sum()),
          "errore_medio = ((Z - Z_ricostruiti) ** 2).sum(axis=1).mean()")
if errore_medio is not None:
    print(f"errore medio con due componenti: {errore_medio:.3f}; è la somma degli autovalori scartati, a meno di 399/400")

# %% [markdown]
# Una bici in unità vere, ricostruita con una, due e tre componenti. Per tornare dalle unità standardizzate a km, mm/s, frenate
# e mesi si usa lo scaler al contrario.

# %%
scaler = StandardScaler().fit(X)
righe = {"B001 vera": X.iloc[0].to_numpy()}
for k in (1, 2, 3):
    p = PCA(n_components=k).fit(Zs)
    righe[f"{k} componenti"] = scaler.inverse_transform(p.inverse_transform(p.transform(Zs)))[0]
print(pd.DataFrame(righe, index=FEATURE).T.round(2))

# %% [markdown]
# Con una componente la prima bici ha l'età sbagliata di molti mesi: la prima componente non sa nulla dell'età. Con tre,
# i numeri sono vicini a quelli veri.
#
# ## Tocca a te 5: la PCA senza standardizzare
#
# Lancia una `PCA()` direttamente su `X`, senza standardizzare. Scrivi in `quota_grezza` la quota di varianza della prima
# componente e in `colonna_dominante` il nome della colonna con il peso più grande (in valore assoluto) in quella componente.

# %% esercizio-5
# Tocca a te
quota_grezza = None
colonna_dominante = None

# %%
controlla("quota della prima componente senza standardizzare",
          lambda: np.isclose(quota_grezza, X.var().max() / X.var().sum(), atol=0.001),
          "quota_grezza = PCA().fit(X).explained_variance_ratio_[0]")
controlla("la colonna che domina",
          lambda: colonna_dominante == X.var().idxmax(),
          "colonna_dominante = FEATURE[np.abs(PCA().fit(X).components_[0]).argmax()]")
if quota_grezza is not None:
    print(f"senza standardizzare la prima componente tiene il {quota_grezza:.1%} e coincide con la colonna {colonna_dominante}")

# %% [markdown]
# La vibrazione, il sensore che dice meglio come sta il telaio, passa per ultima. Se la misuri in micrometri al secondo
# (moltiplicata per 1000) la sua varianza supera quella dei km e la prima componente diventa la vibrazione: **cambia solo
# l'unità**. Per questo si standardizza.
#
# ## Una mappa solo per guardare: t-SNE
#
# t-SNE disegna le bici su un piano conservando i vicini. Serve a guardare: la mappa dipende dal seme e dai parametri e non
# sa dove mettere una bici nuova. Per ridurre le colonne di un modello si usa la PCA.

# %%
mappa = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(Zs)
plt.scatter(mappa[~elettrica, 0], mappa[~elettrica, 1], s=12, alpha=0.6, label="muscolare")
plt.scatter(mappa[elettrica, 0], mappa[elettrica, 1], s=12, alpha=0.6, label="elettrica")
plt.xlabel("t-SNE 1 (senza unità)")
plt.ylabel("t-SNE 2 (senza unità)")
plt.legend()
plt.show()

# %% [markdown]
# ## In una pipeline
#
# In un progetto vero lo scaler e la PCA stanno dentro una pipeline, così media, scala e componenti si imparano sul solo
# training (in validazione incrociata, su quello di ogni fold: niente leakage, come nei moduli 3 e 12).

# %%
modello = make_pipeline(StandardScaler(), PCA(n_components=0.90))
ridotte = modello.fit_transform(X)
print(f"da {X.shape[1]} colonne a {ridotte.shape[1]}, con {modello[-1].explained_variance_ratio_.sum():.1%} della varianza")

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


ATTESI = 8
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/13-riduzione-dimensionalita.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Colora la mappa delle prime due componenti con `guasta`: le bici guaste cadono lontano dal centro? La PCA non l'ha mai usata.
# - Moltiplica per 1000 la colonna `vibrazione` e rilancia la PCA senza standardizzare: quale colonna domina adesso?
# - Sul piano delle prime due componenti si vedono gruppi di bici? Cercarli senza etichette è il tema del modulo 14, con k-means e DBSCAN.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# Z = StandardScaler().fit_transform(X)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# covarianza = np.cov(Z, rowvar=False)
# autovalori = np.linalg.eigh(covarianza)[0][::-1]
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# n_componenti = int(np.argmax(np.cumsum(quote) >= 0.90)) + 1
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# pca_due = PCA(n_components=2).fit(Z)
# Z_ricostruiti = pca_due.inverse_transform(pca_due.transform(Z))
# errore_medio = ((Z - Z_ricostruiti) ** 2).sum(axis=1).mean()
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# grezza = PCA().fit(X)
# quota_grezza = grezza.explained_variance_ratio_[0]
# colonna_dominante = FEATURE[np.abs(grezza.components_[0]).argmax()]
# ```

# %% [markdown]
# # 14 · Clustering
#
# Notebook del modulo 14 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/clustering).
#
# Usa le 60 stazioni di *Borgofranco in bici*: per ognuna, la quota di partenze e di arrivi del giorno tra le 7 e le 10 del
# mattino, la posizione e i noleggi. Nessuno ha scritto di che **tipo** sia una stazione: la domanda è se si raggruppano da
# sole, e in quanti gruppi. Segui k-means passo per passo, scegli il numero di gruppi, provi lo scaling e raggruppi la mappa con DBSCAN.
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
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

LOCALE = Path("dati/stazioni.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/stazioni.csv"
stazioni = pd.read_csv(LOCALE if LOCALE.exists() else URL)

_esiti = {}


def controlla(nome, prova, suggerimento):
    """Scrive ✓ o ✗ con un suggerimento. Non si ferma mai con un errore."""
    try:
        giusto = bool(prova())
    except Exception:
        giusto = False
    _esiti[nome] = giusto
    print(f"✓ {nome}" if giusto else f"✗ {nome}: {suggerimento}")


print(f"{len(stazioni)} stazioni, colonne: {', '.join(stazioni.columns)}")

# %% [markdown]
# ## I dati, senza etichette
#
# Le due feature di partenza sono la quota delle **partenze** e degli **arrivi** del mattino, entrambe in percentuale
# del giorno: hanno la stessa unità, quindi per ora non serve scalare. La colonna `tipo` è quella del comune: **non la
# usiamo per raggruppare**, solo per controllare alla fine.

# %%
orari = stazioni[["partenze_mattina", "arrivi_mattina"]].to_numpy()

plt.scatter(orari[:, 0], orari[:, 1], color="C0", s=22)
plt.xlabel("partenze del mattino (% del giorno)")
plt.ylabel("arrivi del mattino (% del giorno)")
plt.show()

# %% [markdown]
# ## k-means a mano: assegna e sposta
#
# Sei stazioni e due centri messi male, sulle prime due. A ogni giro: **assegna** ogni stazione al centro più vicino,
# poi **sposta** ogni centro nella media delle sue stazioni. Ci si ferma quando nessuna stazione cambia gruppo.

# %%
esempio = np.array([[50, 10], [44, 14], [38, 12], [14, 40], [10, 46], [18, 43]], dtype=float)
centri = esempio[[0, 1]].copy()
vecchie = None

for giro in range(1, 10):
    # assegna: per ogni stazione, l'indice del centro con la distanza al quadrato più piccola
    etichette_esempio = np.array([np.argmin([((s - c) ** 2).sum() for c in centri]) for s in esempio])
    inerzia_esempio = sum(((s - centri[g]) ** 2).sum() for s, g in zip(esempio, etichette_esempio))
    print(f"giro {giro}: gruppi {etichette_esempio.tolist()}, inerzia {inerzia_esempio:.1f}")
    if vecchie is not None and np.array_equal(etichette_esempio, vecchie):
        print("nessuna stazione ha cambiato gruppo: k-means si ferma")
        break
    vecchie = etichette_esempio
    # sposta: ogni centro diventa la media delle stazioni del suo gruppo
    centri = np.array([esempio[etichette_esempio == g].mean(axis=0) for g in range(2)])
    print("   nuovi centri:", centri.round(1).tolist())

# %% [markdown]
# L'inerzia scende a ogni passo e il processo si ferma. Ora le stesse idee sulle 60 stazioni, con `KMeans` di scikit-learn
# e quattro gruppi. `n_init=10` ripete l'algoritmo da 10 partenze di k-means++ e tiene la migliore; `random_state=0` rende
# il risultato ripetibile.

# %%
km4 = KMeans(n_clusters=4, n_init=10, random_state=0).fit(orari)
print("inerzia di k-means con k = 4:", round(km4.inertia_, 1))
print("stazioni per gruppo:", np.bincount(km4.labels_).tolist())
print("centri (partenze, arrivi):")
print(km4.cluster_centers_.round(1))

# %% [markdown]
# ## Tocca a te 1: l'inerzia
#
# L'**inerzia** è la somma, su tutte le stazioni, del quadrato della distanza dal centro del proprio gruppo. Calcolala tu
# per il raggruppamento `km4`: i gruppi sono in `km4.labels_` e i centri in `km4.cluster_centers_`. Scrivi il numero in
# `inerzia_a_mano`.

# %% esercizio-1
# Tocca a te: per ogni stazione, il quadrato della distanza dal centro del suo gruppo, e poi la somma
inerzia_a_mano = None

# %%
controlla("inerzia a mano", lambda: np.isclose(inerzia_a_mano, km4.inertia_),
          "inerzia_a_mano = ((orari - km4.cluster_centers_[km4.labels_]) ** 2).sum()")
if inerzia_a_mano is not None:
    print(f"inerzia calcolata: {inerzia_a_mano:.1f}")

# %% [markdown]
# ## Quanti gruppi?
#
# L'inerzia scende sempre quando $k$ cresce. Si guarda **di quanto** scende (il *gomito*) e si affianca la **silhouette**,
# che guarda i gruppi da vicino.

# %%
valori_k = [1, 2, 3, 4, 5, 6]
inerzie = []
silhouette = []
for k in valori_k:
    m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(orari)
    inerzie.append(m.inertia_)
    silhouette.append(silhouette_score(orari, m.labels_) if k > 1 else float("nan"))
    print(f"k = {k}: inerzia {m.inertia_:9.1f}   silhouette {silhouette[-1]:.3f}")

plt.plot(valori_k, inerzie, marker="o", color="C0")
plt.xlabel("numero di gruppi k")
plt.ylabel("inerzia")
plt.show()

# %% [markdown]
# ## Tocca a te 2: la silhouette di una stazione
#
# Per la stazione numero 0 calcola $a$, la distanza euclidea **media** dalle altre stazioni del suo gruppo (in `km4.labels_`,
# escludendo lei stessa), e $b$, la distanza media dalle stazioni del gruppo **più vicino** tra gli altri. Poi
# `silhouette_stazione` $= \frac{b - a}{\max(a, b)}$.

# %% esercizio-2
i = 0
gruppo = km4.labels_[i]

# Tocca a te: distanze da orari[i] a tutte le stazioni (np.linalg.norm con axis=1), poi le medie per gruppo
a = None
b = None
silhouette_stazione = None

# %%
def _silhouette_vera():
    d = np.linalg.norm(orari - orari[i], axis=1)
    dentro = (km4.labels_ == gruppo) & (np.arange(len(orari)) != i)
    fuori = [d[km4.labels_ == g].mean() for g in set(km4.labels_) if g != gruppo]
    return d[dentro].mean(), min(fuori)


controlla("a e b della stazione 0", lambda: np.allclose([a, b], _silhouette_vera()),
          "a = media delle distanze dalle altre del gruppo (senza la stazione i); b = la più piccola tra le medie degli altri gruppi")
controlla("silhouette della stazione 0", lambda: np.isclose(silhouette_stazione, silhouette_samples(orari, km4.labels_)[i]),
          "silhouette_stazione = (b - a) / max(a, b)")
if silhouette_stazione is not None:
    print(f"silhouette della stazione {i}: {silhouette_stazione:.3f}")

# %% [markdown]
# ## Tocca a te 3: la silhouette per ogni $k$
#
# Scrivi in `silhouette_per_k` la lista delle silhouette medie per $k$ da 2 a 6 (con `KMeans(..., n_init=10, random_state=0)`
# e `silhouette_score`), e in `k_migliore` il $k$ con la silhouette più alta.

# %% esercizio-3
# Tocca a te: un ciclo su range(2, 7) come quello sopra, ma solo la silhouette
silhouette_per_k = None
k_migliore = None

# %%
def _silhouette_per_k_vere():
    return [silhouette_score(orari, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(orari)) for k in range(2, 7)]


controlla("silhouette per k da 2 a 6", lambda: np.allclose(silhouette_per_k, _silhouette_per_k_vere()),
          "for k in range(2, 7): KMeans(n_clusters=k, n_init=10, random_state=0).fit(orari), poi silhouette_score(orari, modello.labels_)")
controlla("il k con la silhouette più alta", lambda: k_migliore == 2 + int(np.argmax(_silhouette_per_k_vere())),
          "k_migliore = 2 + int(np.argmax(silhouette_per_k))")
if k_migliore is not None:
    print(f"k scelto: {k_migliore}")

# %% [markdown]
# ## La partenza conta
#
# k-means si ferma a **un** minimo, non per forza al più basso. Con $k = 4$ proviamo tre partenze fissate a mano, sulle
# stazioni indicate dalla loro posizione nel file (da 0), con `n_init=1`, e le confrontiamo con la partenza ragionata.

# %%
for indici in ([0, 1, 2, 45], [0, 3, 14, 22], [1, 2, 7, 57]):
    m = KMeans(n_clusters=4, init=orari[indici], n_init=1).fit(orari)
    print(f"partenza dalle stazioni {indici}: inerzia {m.inertia_:9.1f}, stazioni per gruppo {sorted(np.bincount(m.labels_).tolist(), reverse=True)}")
print(f"k-means++ con 10 prove:                 inerzia {km4.inertia_:9.1f}, stazioni per gruppo {sorted(np.bincount(km4.labels_).tolist(), reverse=True)}")

# %% [markdown]
# Sono **minimi locali**: nessuna stazione vuole cambiare gruppo, ma un raggruppamento molto migliore esiste. k-means++ sceglie
# centri iniziali distanti, `n_init` ripete da partenze diverse. Attenzione: da scikit-learn 1.4 il predefinito di `n_init`
# è `"auto"`, cioè **una sola prova** con k-means++.

# %% [markdown]
# ## Controllare i gruppi con il tipo
#
# Ora, e solo ora, apriamo il `tipo` del comune: per quattro gruppi, quante stazioni di ogni tipo cadono in ogni gruppo?

# %%
print(pd.crosstab(km4.labels_, stazioni["tipo"], rownames=["gruppo"]))
print()
km3 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(orari)
print(f"con k = 3 (silhouette {silhouette_score(orari, km3.labels_):.3f}):")
print(pd.crosstab(km3.labels_, stazioni["tipo"], rownames=["gruppo"]))

# %% [markdown]
# Con $k = 4$ i gruppi coincidono con i tipi. Con $k = 3$ la silhouette è alta, eppure un gruppo fonde due tipi: un gruppo è
# una proposta dell'algoritmo, e si controlla con qualcosa che l'algoritmo non ha usato.

# %% [markdown]
# ## Lo scaling vale anche qui
#
# Mettiamo insieme due colonne con unità diverse: i **noleggi giornalieri** (decine o centinaia) e la **quota del weekend**
# (percentuale). Quattro gruppi con k-means, prima sui numeri originali.

# %%
colonne_scala = ["noleggi_giorno", "quota_weekend"]
grezzi = stazioni[colonne_scala].to_numpy()
km_grezzo = KMeans(n_clusters=4, n_init=10, random_state=0).fit(grezzi)
print(pd.crosstab(km_grezzo.labels_, stazioni["tipo"], rownames=["gruppo"]))
print(f"\nrand index corretto con il tipo (1 = gruppi identici ai tipi): {adjusted_rand_score(stazioni['tipo'], km_grezzo.labels_):.3f}")

# %% [markdown]
# ## Tocca a te 4: standardizzare prima
#
# Standardizza `grezzi` con `StandardScaler` (media 0, deviazione 1 per ogni colonna) e salva il risultato in `scalati`.
# Poi raggruppa `scalati` con `KMeans(n_clusters=4, n_init=10, random_state=0)` e scrivi in `gruppi_scalati` le etichette
# dei gruppi.

# %% esercizio-4
# Tocca a te
scalati = None
gruppi_scalati = None

# %%
controlla("colonne standardizzate", lambda: np.allclose(scalati.mean(axis=0), 0) and np.allclose(scalati.std(axis=0), 1),
          "scalati = StandardScaler().fit_transform(grezzi)")
controlla("i gruppi sulle colonne standardizzate coincidono con i tipi",
          lambda: np.isclose(adjusted_rand_score(stazioni["tipo"], gruppi_scalati), 1.0),
          "gruppi_scalati = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(scalati)")
if gruppi_scalati is not None:
    print(pd.crosstab(gruppi_scalati, stazioni["tipo"], rownames=["gruppo"]))
    print("\nL'inerzia non si confronta tra le due scale: sono unità diverse. Si confrontano i gruppi.")

# %% [markdown]
# ## Quando k-means sbaglia forma
#
# Raggruppiamo le stesse stazioni per **posizione**, in km dal municipio. Con $k = 3$ l'inerzia scende molto, ma guarda
# i gruppi sulla mappa. A destra, DBSCAN con raggio 1,2 km e minimo 3 punti: il rumore è la × grigia.

# %%
mappa = stazioni[["x_km", "y_km"]].to_numpy()
km_mappa = KMeans(n_clusters=3, n_init=10, random_state=0).fit(mappa)
db = DBSCAN(eps=1.2, min_samples=3).fit(mappa)
print(f"k-means sulla mappa, k = 3: inerzia {km_mappa.inertia_:.1f} (con un gruppo solo: {KMeans(n_clusters=1, n_init=10, random_state=0).fit(mappa).inertia_:.1f})")

fig, assi = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
for ax, etichette, titolo in ((assi[0], km_mappa.labels_, "k-means, k = 3"), (assi[1], db.labels_, "DBSCAN, eps = 1,2")):
    rumore = etichette == -1
    ax.scatter(mappa[~rumore, 0], mappa[~rumore, 1], c=etichette[~rumore], cmap="tab10", vmin=0, vmax=9, s=28)
    ax.scatter(mappa[rumore, 0], mappa[rumore, 1], marker="x", color="gray", s=40)
    ax.set_title(titolo)
    ax.set_xlabel("km a est del municipio")
assi[0].set_ylabel("km a nord del municipio")
plt.show()

# %%
print("k-means sulla mappa:")
print(pd.crosstab(km_mappa.labels_, stazioni["tipo"], rownames=["gruppo"]))

# %% [markdown]
# Lo svago è un arco a nord del municipio: k-means lo spezza in due pezzi, e due stazioni di lavoro finiscono con le
# residenziali. Il centro di un gruppo è una media, e per un arco la media cade nel vuoto. L'inerzia scende lo stesso,
# quindi non avverte.

# %% [markdown]
# ## DBSCAN: i gruppi dalla densità
#
# Un punto è **centrale** se ha almeno `min_samples` punti entro il raggio `eps`, **lui compreso**. Un gruppo si forma
# collegando punti centrali vicini; i punti di **bordo** entrano ma non allargano; il resto è **rumore** (etichetta $-1$).

# %%
print("eps    gruppi   rumore")
for eps in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0):
    et = DBSCAN(eps=eps, min_samples=3).fit_predict(mappa)
    print(f"{eps:.1f}    {len(set(et) - {-1}):5d}   {(et == -1).sum():6d}")

# %% [markdown]
# ## Tocca a te 5: contare a mano
#
# Con `eps = 1.2` e `min_samples = 3`, calcola con NumPy, senza `DBSCAN`:
# - `n_centrali`: quanti punti hanno almeno 3 punti entro 1,2 km (lui compreso);
# - `n_rumore`: quanti punti **non** sono centrali e **non** hanno nessun punto centrale entro 1,2 km.
#
# Ti serve la matrice delle distanze, `distanze`, già pronta.

# %% esercizio-5
distanze = np.linalg.norm(mappa[:, None, :] - mappa[None, :, :], axis=2)

# Tocca a te: (distanze <= 1.2) è una matrice di True e False; sommando per riga si contano i vicini
n_centrali = None
n_rumore = None

# %%
def _centrali_e_rumore_veri():
    vicino = distanze <= 1.2
    centrale = vicino.sum(axis=1) >= 3
    rumore = ~centrale & ~(vicino[:, centrale].any(axis=1))
    return centrale.sum(), rumore.sum()


controlla("punti centrali", lambda: n_centrali == _centrali_e_rumore_veri()[0],
          "centrali = (distanze <= 1.2).sum(axis=1) >= 3 ; n_centrali = centrali.sum()")
controlla("punti di rumore", lambda: n_rumore == _centrali_e_rumore_veri()[1],
          "un punto è rumore se non è centrale e nessun centrale gli sta entro 1,2: ~centrali & ~(vicino[:, centrali].any(axis=1))")
if n_rumore is not None:
    print(f"centrali: {n_centrali}, rumore: {n_rumore} (DBSCAN: {(db.labels_ == -1).sum()} rumore)")

# %% [markdown]
# Il controllo con `tipo`: DBSCAN sulla mappa ricostruisce lo svago intero, ma lavoro e nodi finiscono insieme, perché sulla
# mappa stanno tutti in centro. Ogni algoritmo guarda a un aspetto diverso dei dati.

# %%
print(pd.crosstab(db.labels_, stazioni["tipo"], rownames=["gruppo (-1 = rumore)"]))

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/14-clustering.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Raggruppa con k-means su `partenze_mattina`, `arrivi_mattina` e `quota_weekend` standardizzate: cambia il $k$ con la silhouette più alta?
# - Con DBSCAN sulla mappa, cerca la coppia `eps` e `min_samples` che dà tre gruppi e nessun punto di rumore: quanto vale `eps`, e che cosa si fonde?
# - k-means assegna ogni stazione a un solo gruppo. Nel modulo 15 le misture gaussiane danno una probabilità per ogni gruppo, con le ellissi invece delle palle.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# inerzia_a_mano = ((orari - km4.cluster_centers_[km4.labels_]) ** 2).sum()
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# i = 0
# gruppo = km4.labels_[i]
#
# distanze_da_i = np.linalg.norm(orari - orari[i], axis=1)
# altre_del_gruppo = (km4.labels_ == gruppo) & (np.arange(len(orari)) != i)
# a = distanze_da_i[altre_del_gruppo].mean()
# b = min(distanze_da_i[km4.labels_ == g].mean() for g in set(km4.labels_) if g != gruppo)
# silhouette_stazione = (b - a) / max(a, b)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# silhouette_per_k = []
# for k in range(2, 7):
#     modello = KMeans(n_clusters=k, n_init=10, random_state=0).fit(orari)
#     silhouette_per_k.append(silhouette_score(orari, modello.labels_))
#
# k_migliore = 2 + int(np.argmax(silhouette_per_k))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# scalati = StandardScaler().fit_transform(grezzi)
# gruppi_scalati = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(scalati)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# distanze = np.linalg.norm(mappa[:, None, :] - mappa[None, :, :], axis=2)
#
# vicino = distanze <= 1.2
# centrali = vicino.sum(axis=1) >= 3
# n_centrali = int(centrali.sum())
# n_rumore = int((~centrali & ~vicino[:, centrali].any(axis=1)).sum())
# ```

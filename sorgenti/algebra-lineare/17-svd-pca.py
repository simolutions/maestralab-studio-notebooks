# %% [markdown]
# # 17 · SVD e PCA
#
# Notebook del modulo 17 di **Geometria e algebra lineare**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/algebra-lineare/moduli/svd-pca).
#
# Due domande. La prima: **quanto si può comprimere una foto senza che si veda?** La seconda: **le 60 stazioni di
# *Borgofranco in bici* si distinguono con due numeri invece di quattro?** Le risposte stanno tutte in una scomposizione,
# la SVD, che qui usi con le matrici di NumPy: `np.linalg.svd` e poco altro.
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
from sklearn.datasets import load_sample_image
from sklearn.decomposition import PCA

LOCALE = Path("../ml-da-capo/dati/stazioni.csv")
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


print(f"{len(stazioni)} stazioni, {stazioni.shape[1]} colonne: {', '.join(stazioni.columns)}")

# %% [markdown]
# ## Il cerchio che diventa un'ellisse
#
# Parti dalla matrice 2×2 del modulo, $A = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$. `np.linalg.svd(A)` la scrive come $A = U\,\Sigma\,V^T$
# e restituisce tre cose: `U`, i valori singolari `s` (già in ordine decrescente, sono la diagonale di $\Sigma$) e `Vt`, cioè $V^T$.
# I valori singolari **non** sono gli autovalori di $A$: confrontali con le radici degli autovalori di $A^TA$.

# %%
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)

print("valori singolari:           ", s.round(3), "  (3√5 =", round(3 * np.sqrt(5), 3), ", √5 =", round(np.sqrt(5), 3), ")")
print("radici degli autovalori AᵀA:", np.sqrt(np.linalg.eigvalsh(A.T @ A))[::-1].round(3))
print("autovalori di A:            ", np.sort(np.linalg.eigvals(A))[::-1].round(3))
print("A vᵢ = σᵢ uᵢ:", np.allclose(A @ Vt.T, U * s))

# %% [markdown]
# Il segno di una colonna di `U` (e della riga corrispondente di `Vt`) può essere diverso da quello del modulo: il prodotto non cambia.
# Ora il disegno: il cerchio di raggio 1 e la sua immagine. Le righe di `Vt` sono i vettori $\mathbf{v}_i$ sul cerchio,
# e $A\mathbf{v}_i = \sigma_i\mathbf{u}_i$ sono i semiassi dell'ellisse.

# %%
t = np.linspace(0, 2 * np.pi, 200)
cerchio = np.array([np.cos(t), np.sin(t)])
ellisse = A @ cerchio

fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(*cerchio, "--", color="gray", label="cerchio di raggio 1")
ax.plot(*ellisse, color="tab:green", label="la sua immagine")
for i, colore in enumerate(["tab:blue", "tab:orange"]):
    ax.annotate("", xy=Vt[i], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colore))
    ax.annotate("", xy=s[i] * U[:, i], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colore))
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# ## Tocca a te 1: la SVD di una matrice non quadrata
#
# `B` è una matrice 3×2. Con `np.linalg.svd(B)` la `U` verrebbe 3×3, con una colonna in più che non serve a niente. Con l'opzione
# `full_matrices=False` le forme sono quelle "giuste": `U` 3×2, `s` di 2 numeri, `Vt` 2×2.
#
# Scrivi `U_b`, `s_b`, `Vt_b` con `np.linalg.svd(B, full_matrices=False)`, e poi `B_ricostruita`: il prodotto $U\,\Sigma\,V^T$,
# dove $\Sigma$ è la matrice diagonale che ha `s_b` sulla diagonale (`np.diag(s_b)`).

# %%
B = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

# %% esercizio-1
# Tocca a te: la SVD di B e la sua ricostruzione
U_b = None
s_b = None
Vt_b = None
B_ricostruita = None

# %%
controlla("la SVD di B con le forme giuste",
          lambda: U_b.shape == (3, 2) and s_b.shape == (2,) and Vt_b.shape == (2, 2)
          and np.allclose(s_b, np.sqrt(np.linalg.eigvalsh(B.T @ B))[::-1]),
          "U_b, s_b, Vt_b = np.linalg.svd(B, full_matrices=False)")
controlla("B ricostruita", lambda: np.allclose(B_ricostruita, B),
          "B_ricostruita = U_b @ np.diag(s_b) @ Vt_b")

# %% [markdown]
# ## Una foto in grigi
#
# `scikit-learn` porta con sé due foto di prova. Prendi `china.jpg` e falla diventare una matrice di grigi: la media dei tre canali
# (rosso, verde, blu) di ogni pixel. È una matrice di 427 righe e 640 colonne, quasi 273 mila numeri.

# %%
foto = load_sample_image("china.jpg").mean(axis=2)
print("forma della foto:", foto.shape, " numeri:", foto.size)

plt.figure(figsize=(6, 4))
plt.imshow(foto, cmap="gray")
plt.axis("off")
plt.show()

# %% [markdown]
# Ora la SVD di tutta la foto. I valori singolari scendono in fretta: il primo è enorme (è la luminosità media), poi calano.
# L'asse è logaritmico, altrimenti dopo i primi non si vedrebbe più niente.

# %%
U_f, s_f, Vt_f = np.linalg.svd(foto, full_matrices=False)
print("quanti valori singolari:", len(s_f), " i primi:", s_f[:4].round(0))

plt.figure(figsize=(6, 3.5))
plt.semilogy(s_f)
plt.xlabel("posizione k del valore singolare")
plt.ylabel("valore singolare (scala log)")
plt.show()

# %% [markdown]
# ## Tocca a te 2: l'approssimazione di rango $r$
#
# Tenere i primi $r$ pezzi della SVD dà la matrice di rango $r$ più vicina all'originale:
# $A_r = U_{[:,\,:r]}\,\Sigma_{[:r,\,:r]}\,V^T_{[:r,\,:]}$.
#
# Scrivi la funzione `approssima(A, r)` che restituisce $A_r$. Il controllo la prova su matrici di misure diverse:
# non usare numeri fissi, e lascia che `A` sia rettangolare.

# %% esercizio-2
# Tocca a te: la funzione
approssima = None

# %%
def _prova_approssima():
    rng = np.random.default_rng(1)
    for forma, r in [((4, 6), 2), ((8, 3), 1), ((5, 5), 3), ((6, 4), 4)]:
        M = rng.normal(size=forma)
        Mr = approssima(M, r)
        sv = np.linalg.svd(M, compute_uv=False)
        # rango r, e l'errore è la radice dei quadrati dei valori singolari scartati
        if not (Mr.shape == M.shape and np.linalg.matrix_rank(Mr) == r
                and np.isclose(np.linalg.norm(M - Mr), np.sqrt(np.sum(sv[r:] ** 2)))):
            return False
    return True


controlla("approssima di rango r", _prova_approssima,
          "U, s, Vt = np.linalg.svd(A, full_matrices=False) e poi U[:, :r] @ np.diag(s[:r]) @ Vt[:r]")

# %% [markdown]
# ## Tocca a te 3: quanto si perde, quanto si risparmia
#
# Per $r = 5,\ 20,\ 50$ calcola due cose sulla foto, e mettile in due dizionari con chiavi `5`, `20`, `50`:
#
# - `errori[r]`: l'**errore relativo** $\dfrac{\lVert F - F_r\rVert}{\lVert F\rVert}$, dove $F$ è la foto, $F_r$ la sua approssimazione e
#   la norma è `np.linalg.norm` (di una matrice è la radice della somma dei quadrati degli elementi);
# - `salvati[r]`: i numeri da salvare, $r\,(m + n + 1)$ per una matrice $m \times n$: $r$ valori singolari,
#   $r$ vettori lunghi $m$ e $r$ lunghi $n$.

# %% esercizio-3
# Tocca a te: due dizionari
errori = None
salvati = None

# %%
_s_foto = np.linalg.svd(foto, compute_uv=False)
controlla("l'errore relativo",
          lambda: all(np.isclose(errori[r], np.sqrt(np.sum(_s_foto[r:] ** 2) / np.sum(_s_foto ** 2)), rtol=1e-6) for r in (5, 20, 50)),
          "errori[r] = np.linalg.norm(foto - approssima(foto, r)) / np.linalg.norm(foto), per ogni r nel ciclo")
controlla("i numeri salvati",
          lambda: all(salvati[r] == r * (foto.shape[0] + foto.shape[1] + 1) for r in (5, 20, 50)),
          "salvati[r] = r * (foto.shape[0] + foto.shape[1] + 1)")

# %%
if errori is not None and salvati is not None:
    fig, assi = plt.subplots(1, 4, figsize=(13, 3))
    assi[0].imshow(foto, cmap="gray")
    assi[0].set_title("originale: 100%")
    for ax, r in zip(assi[1:], (5, 20, 50)):
        ax.imshow(approssima(foto, r), cmap="gray")
        ax.set_title(f"r = {r}: {salvati[r] / foto.size:.0%} dei numeri")
    for ax in assi:
        ax.axis("off")
    plt.show()
    for r in (5, 20, 50):
        print(f"r = {r:2d}: errore relativo {errori[r]:.1%}, numeri salvati {salvati[r]} su {foto.size}")

# %% [markdown]
# Con $r = 20$ la scena si riconosce ed è salvato meno di un decimo dei numeri. L'errore relativo resta attorno al 10% anche con
# $r = 50$: i pezzi che mancano sono i dettagli fini (le trame, i bordi sottili), a cui l'occhio fa meno caso.
#
# ## Le stazioni di Borgofranco
#
# Seconda domanda. Quattro colonne descrivono come è usata ogni stazione: i `noleggi_giorno`, le quote di `partenze_mattina` e
# `arrivi_mattina` (%), la `quota_weekend` (%). Le coordinate non entrano, e nemmeno il `tipo` (residenziale, lavoro, svago,
# nodo): servirà alla fine solo per controllare se la PCA ha messo vicine le stazioni simili.
#
# Le colonne hanno unità e scale diverse: guarda quanto sono diverse le varianze.

# %%
COLONNE = ["noleggi_giorno", "partenze_mattina", "arrivi_mattina", "quota_weekend"]
X = stazioni[COLONNE].to_numpy(dtype=float)

print("medie:    ", X.mean(axis=0).round(1))
print("varianze: ", X.var(axis=0, ddof=1).round(0))

# %% [markdown]
# I noleggi hanno una varianza da cinque a otto volte più grande delle altre colonne, solo perché si contano in decine invece che in
# percentuali: senza far niente deciderebbero da soli la prima componente. Si **standardizza**: a ogni colonna si toglie la media
# (i dati **centrati**) e si divide per la deviazione standard (`ddof=1`, come nel modulo).
#
# ## Tocca a te 4: dati centrati e SVD
#
# Scrivi:
#
# - `Z`: la tabella `X` centrata e standardizzata (60 righe, 4 colonne), usando `X.mean(axis=0)` e `X.std(axis=0, ddof=1)`;
# - `U_st`, `s_st`, `Vt_st`: la SVD di `Z` con `full_matrices=False`; le righe di `Vt_st` sono le **componenti principali**;
# - `quota`: un vettore di 4 numeri, la **varianza spiegata** da ogni componente, $\sigma_k^2 / \sum_j \sigma_j^2$.

# %% esercizio-4
# Tocca a te: Z, la SVD e le quote
Z = None
U_st = None
s_st = None
Vt_st = None
quota = None

# %%
controlla("dati centrati e standardizzati",
          lambda: Z.shape == X.shape and np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0, ddof=1), 1),
          "Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)")
controlla("le componenti e la varianza spiegata",
          lambda: np.allclose(np.abs(Vt_st), np.abs(PCA().fit(Z).components_))
          and np.allclose(quota, PCA().fit(Z).explained_variance_ratio_),
          "U_st, s_st, Vt_st = np.linalg.svd(Z, full_matrices=False) e poi quota = s_st ** 2 / np.sum(s_st ** 2)")

# %%
if quota is not None:
    print("varianza spiegata:", quota.round(3), " cumulata:", np.cumsum(quota).round(3))

# %% [markdown]
# ## Tocca a te 5: ogni stazione con due numeri
#
# La prima componente porta più della metà della varianza e le prime due oltre l'80%. Descrivi ogni stazione con i suoi **punteggi**
# sulle prime due componenti: sono le coordinate di $Z$ rispetto a quelle due direzioni, cioè $Z\,V_2$, dove $V_2$ ha come colonne
# le prime due righe di `Vt_st`.
#
# Scrivi `punteggi` (una matrice 60×2) e `quota_due`, la varianza spiegata dalle prime due componenti insieme.

# %% esercizio-5
# Tocca a te: i punteggi e la quota delle prime due
punteggi = None
quota_due = None

# %%
controlla("i punteggi sulle prime due componenti",
          lambda: punteggi.shape == (60, 2) and np.allclose(np.abs(punteggi), np.abs(PCA(n_components=2).fit_transform(Z))),
          "punteggi = Z @ Vt_st[:2].T")
controlla("la varianza spiegata dalle prime due",
          lambda: np.isclose(quota_due, PCA(n_components=2).fit(Z).explained_variance_ratio_.sum()),
          "quota_due = quota[:2].sum()")

# %%
if punteggi is not None:
    colori = {"residenziale": "tab:blue", "lavoro": "tab:orange", "svago": "tab:green", "nodo": "tab:red"}
    plt.figure(figsize=(6, 5))
    for tipo, colore in colori.items():
        sel = (stazioni["tipo"] == tipo).to_numpy()
        plt.scatter(punteggi[sel, 0], punteggi[sel, 1], s=25, color=colore, label=tipo)
    plt.xlabel("prima componente")
    plt.ylabel("seconda componente")
    plt.axhline(0, color="gray", lw=0.5)
    plt.axvline(0, color="gray", lw=0.5)
    plt.legend()
    plt.show()
    print("le prime due componenti spiegano il", f"{quota_due:.0%}", "della varianza")

# %% [markdown]
# La PCA non ha mai visto la colonna `tipo`, eppure le stazioni dello stesso tipo stanno vicine: due numeri al posto di quattro bastano
# a distinguere i quattro tipi. Per capire che cosa vuol dire ogni asse, guarda i pesi delle componenti, cioè le righe di `Vt_st`:
# i segni dicono quali colonne crescono insieme.

# %%
if Vt_st is not None:
    print(pd.DataFrame(Vt_st[:2], index=["prima", "seconda"], columns=COLONNE).round(2))

# %% [markdown]
# ## Tocca a te 6: l'errore tipico, la PCA senza centrare
#
# Qui `Zs` ha la scala di `Z` ma **non** ha tolto le medie: le colonne hanno tutte valori positivi grandi. Fai la SVD di `Zs` (con
# `full_matrices=False`) e calcola:
#
# - `Vt_senza`: la prima componente, cioè la prima riga di `Vt` (un vettore di 4 numeri);
# - `coseno_media`: il valore assoluto del coseno dell'angolo tra `Vt_senza` e il vettore delle medie delle colonne di `Zs`,
#   $\dfrac{|\mathbf{v}\cdot\mathbf{m}|}{\lVert\mathbf{v}\rVert\,\lVert\mathbf{m}\rVert}$;
# - `quota_senza`: la quota di varianza che si prende quella prima componente.

# %%
Zs = X / X.std(axis=0, ddof=1)

# %% esercizio-6
# Tocca a te: la SVD di Zs senza centrare
Vt_senza = None
coseno_media = None
quota_senza = None

# %%
_Vt0 = np.linalg.svd(Zs, full_matrices=False)[2][0]
_m = Zs.mean(axis=0)
_s0 = np.linalg.svd(Zs, compute_uv=False)
controlla("la prima componente senza centrare",
          lambda: np.allclose(np.abs(Vt_senza), np.abs(_Vt0)),
          "Vt_senza = np.linalg.svd(Zs, full_matrices=False)[2][0]")
controlla("il coseno con le medie e la quota",
          lambda: np.isclose(coseno_media, abs(_Vt0 @ _m) / np.linalg.norm(_m))
          and np.isclose(quota_senza, _s0[0] ** 2 / np.sum(_s0 ** 2)),
          "coseno_media = abs(Vt_senza @ m) / np.linalg.norm(m), con m = Zs.mean(axis=0); quota_senza = s[0] ** 2 / np.sum(s ** 2)")

# %%
if coseno_media is not None and quota_senza is not None and quota is not None:
    print(f"senza centrare: la prima componente è parallela alle medie (coseno {coseno_media:.3f}) e si prende il {quota_senza:.0%}")
    print(f"con i dati centrati: la prima componente si prende il {quota[0]:.0%}")

# %% [markdown]
# Senza togliere le medie la prima "componente principale" è la direzione del centro dei dati, non quella in cui le stazioni si
# differenziano. Con la quota alta sembra una grande riduzione, ed è solo un'illusione: **centrare è obbligatorio**.
#
# ## Il confronto con scikit-learn
#
# `PCA` di scikit-learn centra da sola e usa la stessa SVD. Le componenti sono le tue, a meno del segno, e le sue varianze sono
# $\sigma_k^2 / (n - 1)$.

# %%
if Vt_st is not None:
    pca = PCA(n_components=2).fit(Z)
    print("componenti uguali a meno del segno:", np.allclose(np.abs(pca.components_), np.abs(Vt_st[:2])))
    print("varianza spiegata (sua, tua):", pca.explained_variance_ratio_.round(3), quota[:2].round(3))
    print("varianze σ²/(n-1):", np.allclose(pca.explained_variance_, s_st[:2] ** 2 / (len(Z) - 1)))

# %% [markdown]
# Nel corso "Machine Learning da capo", [il modulo sulla riduzione della dimensionalità](https://studio.maestralab.it/ml-da-capo/moduli/riduzione-dimensionalita)
# fa la stessa PCA con scikit-learn: ora sai che cosa c'è dentro.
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


ATTESI = 11
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("algebra-lineare/17-svd-pca.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Comprimi la foto **a colori**: tre matrici, una per canale (`load_sample_image("china.jpg")[:, :, c]`). Con quale $r$ i colori sembrano ancora quelli giusti?
# - Rifai la PCA delle stazioni con le sei colonne numeriche, coordinate comprese (`x_km`, `y_km`). Quanta varianza spiegano le prime due componenti, e che cosa è cambiato nel grafico?
# - Prendi i punteggi sulle prime due componenti e raggruppali con `KMeans` (modulo 14 di "Machine Learning da capo"): i gruppi che trova assomigliano ai `tipo`?

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# U_b, s_b, Vt_b = np.linalg.svd(B, full_matrices=False)
# B_ricostruita = U_b @ np.diag(s_b) @ Vt_b
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def approssima(A, r):
#     U, s, Vt = np.linalg.svd(A, full_matrices=False)
#     return U[:, :r] @ np.diag(s[:r]) @ Vt[:r]
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# errori, salvati = {}, {}
# for r in (5, 20, 50):
#     errori[r] = np.linalg.norm(foto - approssima(foto, r)) / np.linalg.norm(foto)
#     salvati[r] = r * (foto.shape[0] + foto.shape[1] + 1)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
# U_st, s_st, Vt_st = np.linalg.svd(Z, full_matrices=False)
# quota = s_st ** 2 / np.sum(s_st ** 2)
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# punteggi = Z @ Vt_st[:2].T
# quota_due = quota[:2].sum()
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# U_s, s_s, Vt_s = np.linalg.svd(Zs, full_matrices=False)
# Vt_senza = Vt_s[0]
# m = Zs.mean(axis=0)
# coseno_media = abs(Vt_senza @ m) / np.linalg.norm(m)
# quota_senza = s_s[0] ** 2 / np.sum(s_s ** 2)
# ```

# %% [markdown]
# # 9 · Valutare un classificatore
#
# Notebook del modulo 9 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/valutare-classificatore).
#
# Usa gli abbonati di *Borgofranco in bici*, con lo stesso modello del modulo 8, e le bici del meccanico. Chi gestisce
# il servizio vuole sapere **come** sbaglia il modello, non solo quanto: costruisci la matrice di confusione, le metriche,
# la scelta della soglia e le curve, e vedi l'accuratezza ingannare quando i positivi sono pochi.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

LOCALE = Path("dati/abbonati.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/abbonati.csv"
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


print(f"{len(dati)} abbonati, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## Il modello da valutare
#
# È quello del modulo 8: una regressione logistica con `C=1` sulle corse al mese, i mesi di abbonamento, i reclami e l'uso
# dell'app. Gli abbonati si dividono **per posizione**: il resto della divisione per 5 vale 0, 1 o 2 per il training, 3 per
# la validazione, 4 per il test. Il test per ora resta chiuso: lo apriremo una volta sola, alla fine.

# %%
dati["usa_app"] = (dati["usa_app"] == "si").astype(int)
FEATURE = ["corse_mese", "mesi_abbonamento", "reclami", "usa_app"]

posto = np.arange(len(dati)) % 5
training, validazione, test = dati[posto < 3], dati[posto == 3], dati[posto == 4]

scalatore = StandardScaler().fit(training[FEATURE])
modello = LogisticRegression(C=1).fit(scalatore.transform(training[FEATURE]), training["rinnova"])

p_va = modello.predict_proba(scalatore.transform(validazione[FEATURE]))[:, 1]
p_te = modello.predict_proba(scalatore.transform(test[FEATURE]))[:, 1]
y_va = validazione["rinnova"].to_numpy()
y_te = test["rinnova"].to_numpy()

print(f"{len(y_va)} abbonati di validazione, {y_va.sum()} rinnovano ({100 * y_va.mean():.1f}%)")
print(f"Accuratezza di chi dice sempre «rinnova»: {100 * y_va.mean():.1f}%")

# %% [markdown]
# ## La matrice di confusione
#
# Il modello dà una **probabilità**; con la soglia 0,5 la trasformiamo in una classe: «rinnova» se $p \geq 0{,}5$.
# La classe **positiva** è l'etichetta 1 (rinnova). Gli esiti sono quattro:
# veri positivi (VP), falsi negativi (FN), falsi positivi (FP) e veri negativi (VN).

# %% [markdown]
# ## Tocca a te 1: i quattro conteggi
#
# Con `previsto` (vero dove il modello dice «rinnova») e `y_va` (le etichette vere), conta nelle variabili `vp`, `fn`, `fp`, `vn`
# quanti abbonati cadono in ciascuna casella. Usa NumPy: `np.sum(...)` su una condizione con `&` conta i casi.

# %% esercizio-1
SOGLIA = 0.5
previsto = p_va >= SOGLIA

# Tocca a te: i quattro conteggi (numeri interi)
vp = None
fn = None
fp = None
vn = None

# %%
_vn, _fp, _fn, _vp = confusion_matrix(y_va, p_va >= 0.5).ravel()
controlla("veri positivi e falsi negativi", lambda: vp == _vp and fn == _fn,
          "vp: previsto & (y_va == 1); fn: ~previsto & (y_va == 1), poi np.sum(...)")
controlla("falsi positivi e veri negativi", lambda: fp == _fp and vn == _vn,
          "fp: previsto & (y_va == 0); vn: ~previsto & (y_va == 0), poi np.sum(...)")
if vp is not None and vn is not None:
    print(f"VP {vp}, FN {fn}, FP {fp}, VN {vn}: giuste {vp + vn} su {len(y_va)}")

# %% [markdown]
# ## Accuratezza, precisione, recall, F1
#
# Dalle quattro caselle si ricavano le misure. Qui le calcoliamo dalla matrice di scikit-learn, così il resto del notebook
# non dipende dalla tua cella:
#
# - accuratezza $= \frac{VP + VN}{\text{tutti}}$: la quota di previsioni giuste;
# - precisione $= \frac{VP}{VP + FP}$: tra i segnalati, quanti lo sono davvero;
# - recall $= \frac{VP}{VP + FN}$: tra i positivi veri, quanti si trovano;
# - F1 $= \frac{2 \cdot \text{precisione} \cdot \text{recall}}{\text{precisione} + \text{recall}}$.

# %%
vn_s, fp_s, fn_s, vp_s = confusion_matrix(y_va, p_va >= 0.5).ravel()
accuratezza = (vp_s + vn_s) / len(y_va)
precisione = vp_s / (vp_s + fp_s)
recall = vp_s / (vp_s + fn_s)
f1 = 2 * precisione * recall / (precisione + recall)

print(f"accuratezza {accuratezza:.3f}, precisione {precisione:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
print(f"Controllo con scikit-learn: precisione {precision_score(y_va, p_va >= 0.5):.3f}, recall {recall_score(y_va, p_va >= 0.5):.3f}")

# Il riferimento: dire «rinnova» a tutti ha recall 1 e precisione pari alla quota dei positivi.
tutti = np.ones_like(y_va)
print(f"Chi dice sempre «rinnova»: accuratezza {accuracy_score(y_va, tutti):.3f}, F1 {f1_score(y_va, tutti):.3f}")

# %% [markdown]
# ## Tocca a te 2: una funzione per le metriche
#
# Cambiando la soglia cambiano le metriche: serve una funzione. Scrivi `metriche(y, p, soglia)`, che dice «rinnova» dove
# `p >= soglia` e restituisce **tre numeri**: `precisione, recall, f1`. Basta NumPy e le formule qui sopra.

# %% esercizio-2
# Tocca a te: la funzione
metriche = None

# %%
_misure = [precision_score, recall_score, f1_score]


def _ok(indice):
    return all(np.isclose(metriche(y_va, p_va, s)[indice], _misure[indice](y_va, p_va >= s)) for s in (0.3, 0.5, 0.7))


controlla("precisione", lambda: _ok(0), "precisione = vp / np.sum(previsto), con previsto = p >= soglia")
controlla("recall", lambda: _ok(1), "recall = vp / np.sum(y == 1)")
controlla("F1", lambda: _ok(2), "f1 = 2 * precisione * recall / (precisione + recall)")

# %% [markdown]
# ## La soglia: lo scambio tra precisione e recall
#
# Proviamo molte soglie, da 0,05 a 0,95 a passi di 0,05, sulla **validazione**. Abbassare la soglia fa dire «rinnova» a più
# abbonati: il recall sale, la precisione scende. Alzarla fa l'opposto. L'accuratezza si muove poco e nasconde lo scambio.

# %%
soglie = np.round(np.arange(0.05, 1.0, 0.05), 2)
tabella = pd.DataFrame({
    "soglia": soglie,
    "precisione": [precision_score(y_va, p_va >= s, zero_division=0) for s in soglie],
    "recall": [recall_score(y_va, p_va >= s) for s in soglie],
    "f1": [f1_score(y_va, p_va >= s) for s in soglie],
    "accuratezza": [accuracy_score(y_va, p_va >= s) for s in soglie],
})
print(tabella.round(3).to_string(index=False))

plt.plot(tabella["soglia"], tabella["precisione"], label="precisione")
plt.plot(tabella["soglia"], tabella["recall"], label="recall")
plt.plot(tabella["soglia"], tabella["f1"], label="F1", linestyle="--")
plt.xlabel("soglia di decisione")
plt.ylabel("valore (0-1)")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 3: scegliere la soglia
#
# Quale soglia? Scegli quella con la **F1 più alta sulla validazione** (mai sul test!). Per ogni valore di `soglie` (già
# definita sopra) calcola la F1 sulla validazione, poi scrivi in `soglia_scelta` la soglia migliore e in `f1_scelto`
# la sua F1.

# %% esercizio-3
# Tocca a te
soglia_scelta = None
f1_scelto = None

# %%
_f1 = [f1_score(y_va, p_va >= s) for s in soglie]
controlla("soglia con la F1 più alta", lambda: np.isclose(soglia_scelta, soglie[int(np.argmax(_f1))]),
          "f1_per_soglia = [f1_score(y_va, p_va >= s) for s in soglie]; poi soglie[np.argmax(f1_per_soglia)]")
controlla("F1 di quella soglia", lambda: np.isclose(f1_scelto, max(_f1)),
          "è il massimo di f1_per_soglia: max(f1_per_soglia)")
if soglia_scelta is not None:
    print(f"Soglia scelta sulla validazione: {soglia_scelta:.2f}, con F1 {f1_scelto:.3f}")

# %% [markdown]
# ## Il test, una volta sola
#
# La soglia è fissata: ora, e solo ora, si apre il test. Se la sua F1 non fosse in linea con quella della validazione, non si
# potrebbe tornare indietro a cambiare la soglia: sarebbe barare. Due insiemi di 240 abbonati non danno numeri identici:
# il modulo 12 mostra come ridurre questo rumore.

# %%
if soglia_scelta is not None:
    previsto_te = p_te >= soglia_scelta
    print(f"Soglia {soglia_scelta:.2f} sul test:")
    print(confusion_matrix(y_te, previsto_te))
    print(classification_report(y_te, previsto_te))
    print(f"Riferimento, sempre «rinnova»: accuratezza {accuracy_score(y_te, np.ones_like(y_te)):.3f}, F1 {f1_score(y_te, np.ones_like(y_te)):.3f}")

# %% [markdown]
# ## Le curve ROC e PR
#
# Invece di una soglia alla volta, le curve le mostrano tutte. La **ROC** ha in verticale il recall e in orizzontale il tasso
# dei falsi positivi; la **PR** ha il recall in orizzontale e la precisione in verticale. L'**AUC** è l'area sotto la ROC, la
# **precisione media** (AP) quella sotto la PR. Le probabilità si passano direttamente: le soglie le prova scikit-learn.

# %%
fpr, tpr, _ = roc_curve(y_va, p_va)
prec, rec, _ = precision_recall_curve(y_va, p_va)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.plot(fpr, tpr)
a1.plot([0, 1], [0, 1], color="gray", linestyle=":")
a1.set_xlabel("tasso dei falsi positivi")
a1.set_ylabel("recall")
a1.set_title("ROC")
a2.plot(rec, prec)
a2.axhline(y_va.mean(), color="gray", linestyle=":")
a2.set_xlabel("recall")
a2.set_ylabel("precisione")
a2.set_title("PR")
plt.tight_layout()
plt.show()

print(f"AUC {roc_auc_score(y_va, p_va):.3f}, precisione media {average_precision_score(y_va, p_va):.3f} (riferimento PR: {y_va.mean():.3f})")

# %% [markdown]
# ## Tocca a te 4: l'AUC contando le coppie
#
# L'AUC è la probabilità che, presi a caso un positivo e un negativo, il positivo abbia il punteggio più alto. Scrivi
# `auc_coppie(y, p)`, che calcola la frazione di coppie (un positivo, un negativo) con $p_{+} > p_{-}$; un pareggio vale
# mezza coppia. Suggerimento: `positivi[:, None] > negativi[None, :]` confronta tutte le coppie in una volta.

# %% esercizio-4
# Tocca a te: la funzione
auc_coppie = None

# %%
_y8 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
_p8 = np.array([0.9, 0.8, 0.4, 0.3, 0.6, 0.35, 0.2, 0.1])
controlla("AUC sugli abbonati", lambda: np.isclose(auc_coppie(y_va, p_va), roc_auc_score(y_va, p_va)),
          "positivi = p[y == 1]; negativi = p[y == 0]; poi la media di positivi[:, None] > negativi[None, :]")
controlla("AUC su otto abbonati a mano", lambda: np.isclose(auc_coppie(_y8, _p8), 13 / 16),
          "su 16 coppie, 13 sono ordinate bene: 13/16 = 0,8125")

# %% [markdown]
# ## Quando i positivi sono pochi
#
# Le bici: il meccanico ne ha 400, e dopo il controllo solo alcune risultano guaste. Qui l'accuratezza inganna.
# Come punteggio prendiamo, senza addestrare niente, le **frenate brusche** del mese: più sono, più la bici è sospetta.

# %%
URL_BICI = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/bici.csv"
LOCALE_BICI = Path("dati/bici.csv")
bici = pd.read_csv(LOCALE_BICI if LOCALE_BICI.exists() else URL_BICI)
y_bici = bici["guasta"].to_numpy()
frenate = bici["frenate_brusche"].to_numpy()

print(f"{len(bici)} bici, {y_bici.sum()} guaste ({100 * y_bici.mean():.1f}%)")
print(f"Come punteggio, le frenate brusche hanno AUC {roc_auc_score(y_bici, frenate):.3f}")
print(f"e precisione media {average_precision_score(y_bici, frenate):.3f}, contro un riferimento di {y_bici.mean():.3f}")

# %% [markdown]
# ## Tocca a te 5: il 96,5% che non vale niente
#
# Calcola tre numeri, tutti sulle 400 bici:
#
# - `acc_sempre_no`: l'accuratezza di chi dice «non guasta» a ogni bici;
# - `precisione_12` e `recall_12`: precisione e recall di chi segnala le bici con **almeno 12** frenate brusche (`frenate >= 12`).

# %% esercizio-5
# Tocca a te
acc_sempre_no = None
precisione_12 = None
recall_12 = None

# %%
controlla("accuratezza di «sempre non guasta»", lambda: np.isclose(acc_sempre_no, accuracy_score(y_bici, np.zeros_like(y_bici))),
          "è la quota di bici non guaste: 1 - y_bici.mean()")
controlla("precisione con 12 frenate", lambda: np.isclose(precisione_12, precision_score(y_bici, frenate >= 12)),
          "segnalate = frenate >= 12; precisione = np.sum(segnalate & (y_bici == 1)) / np.sum(segnalate)")
controlla("recall con 12 frenate", lambda: np.isclose(recall_12, recall_score(y_bici, frenate >= 12)),
          "recall = np.sum(segnalate & (y_bici == 1)) / np.sum(y_bici == 1)")
if acc_sempre_no is not None and precisione_12 is not None:
    print(f"Chi non fa nulla: accuratezza {acc_sempre_no:.3f}. Chi segnala con 12 frenate: precisione {precisione_12:.3f}, recall {recall_12:.3f}.")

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/09-valutare-classificatore.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Addestra `LogisticRegression(C=1, class_weight="balanced")` e rifai la matrice di confusione a soglia 0,5: cosa cambia nel recall e nella precisione? Perché i pesi spostano la soglia effettiva?
# - Con `precision_recall_curve` trova la soglia con il recall almeno 0,9 e la precisione più alta: è la scelta giusta se non puoi permetterti di perdere chi rinnova.
# - La validazione da sola è un solo campione di 240 abbonati. Ripeti la scelta della soglia su un'altra divisione (resto 1 al posto di 3): la soglia migliore resta la stessa? È il tema del modulo 12, la validazione incrociata.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# SOGLIA = 0.5
# previsto = p_va >= SOGLIA
#
# vp = int(np.sum(previsto & (y_va == 1)))
# fn = int(np.sum(~previsto & (y_va == 1)))
# fp = int(np.sum(previsto & (y_va == 0)))
# vn = int(np.sum(~previsto & (y_va == 0)))
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# def metriche(y, p, soglia):
#     previsto = p >= soglia
#     vp = np.sum(previsto & (y == 1))
#     precisione = vp / np.sum(previsto)
#     recall = vp / np.sum(y == 1)
#     f1 = 2 * precisione * recall / (precisione + recall)
#     return precisione, recall, f1
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# f1_per_soglia = [f1_score(y_va, p_va >= s) for s in soglie]
# migliore = int(np.argmax(f1_per_soglia))
# soglia_scelta = float(soglie[migliore])
# f1_scelto = f1_per_soglia[migliore]
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# def auc_coppie(y, p):
#     positivi = p[y == 1]
#     negativi = p[y == 0]
#     vinte = np.sum(positivi[:, None] > negativi[None, :])
#     pareggi = np.sum(positivi[:, None] == negativi[None, :])
#     return (vinte + 0.5 * pareggi) / (len(positivi) * len(negativi))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# y_bici = bici["guasta"].to_numpy()
# frenate = bici["frenate_brusche"].to_numpy()
#
# acc_sempre_no = 1 - y_bici.mean()
# segnalate = frenate >= 12
# precisione_12 = np.sum(segnalate & (y_bici == 1)) / np.sum(segnalate)
# recall_12 = np.sum(segnalate & (y_bici == 1)) / np.sum(y_bici == 1)
# ```

# %% [markdown]
# # 10 · Alberi decisionali
#
# Notebook del modulo 10 di **Machine Learning da capo**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/ml-da-capo/moduli/alberi-decisionali).
#
# Usa i dati di *Borgofranco in bici*: i noleggi di ogni giorno del 2025 e del 2026, con il meteo.
# La domanda: **quali giorni saranno "pieni" (almeno 400 noleggi), con una regola che si possa dire a voce?**
# Costruisci un albero decisionale, vedi come sceglie le domande, quando smette di essere affidabile e come si pota.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara. Durata: 30-40 minuti.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCALE = Path("dati/noleggi.csv")
URL = "https://raw.githubusercontent.com/simolutions/maestralab-studio-notebooks/main/ml-da-capo/dati/noleggi.csv"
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


print(f"{len(dati)} giorni, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## I dati e la divisione
#
# Un giorno è **pieno** se ha almeno 400 noleggi. La classe da prevedere si ricava dai noleggi. Come nel modulo 6, i giorni
# si dividono per posizione: ogni cinque giorni di fila, tre vanno al training, uno alla validazione e uno al test.
# Il test per ora resta chiuso: lo apriamo una volta sola, alla fine.

# %%
dati["pieno"] = (dati["noleggi"] >= 400).astype(int)

posto = np.arange(len(dati)) % 5
X = dati[["temperatura", "pioggia"]]
y = dati["pieno"]

X_tr, y_tr = X[posto < 3], y[posto < 3]
X_va, y_va = X[posto == 3], y[posto == 3]
X_te, y_te = X[posto == 4], y[posto == 4]

print(f"training: {len(y_tr)} giorni, di cui {y_tr.sum()} pieni ({100 * y_tr.mean():.1f}%)")
print(f"validazione: {len(y_va)} giorni · test: {len(y_te)} giorni")
print(f"Chi prevede sempre «pieno» ha, sulla validazione, il {100 * y_va.mean():.1f}%")

plt.scatter(X_tr["temperatura"], X_tr["pioggia"], c=y_tr, cmap="coolwarm", s=10, alpha=0.6)
plt.xlabel("temperatura (°C)")
plt.ylabel("pioggia (mm)")
plt.title("Giorni di training: rosso = pieno, blu = non pieno")
plt.show()

# %% [markdown]
# ## Tocca a te 1: l'entropia di un gruppo
#
# L'impurità misura quanto un gruppo è mescolato. Una delle due versioni è l'**entropia**,
# $H = -\sum_k p_k \log_2 p_k$, con $p_k$ la quota di giorni di classe $k$ (e $0 \log_2 0 = 0$).
#
# Scrivi la funzione `entropia(etichette)`, che riceve un array di 0 e 1, e usala sull'insieme dei giorni di training:
# scrivi il risultato in `entropia_radice`. Un gruppo metà e metà vale 1, un gruppo puro vale 0.

# %% esercizio-1
# Tocca a te: la funzione entropia e il suo valore sul training
entropia = None
entropia_radice = None

# %%
def _entropia_sklearn():
    from sklearn.tree import DecisionTreeClassifier
    albero = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=0).fit(X_tr, y_tr)
    return albero.tree_.impurity[0]


controlla("entropia di gruppi piccoli",
          lambda: np.isclose(entropia(np.array([0, 0, 1, 1])), 1) and np.isclose(entropia(np.array([1, 1, 1])), 0)
          and np.isclose(entropia(np.array([0, 0, 0, 1])), 0.8112781244591328),
          "p = np.bincount(etichette) / len(etichette); togli i p uguali a 0; poi -np.sum(p * np.log2(p)).")
controlla("entropia della radice", lambda: np.isclose(entropia_radice, _entropia_sklearn()),
          "entropia_radice = entropia(y_tr.to_numpy())")

# %% [markdown]
# ## Quanto è mescolato un gruppo: il Gini
#
# L'altra misura è l'**impurità di Gini**, $G = 1 - \sum_k p_k^2$. Con due classi vale 0 in un gruppo puro e 0,5 in un gruppo metà e metà.

# %%
def gini(etichette):
    """Gini di un gruppo di etichette 0/1 (0 se il gruppo è vuoto)."""
    etichette = np.asarray(etichette)
    if len(etichette) == 0:
        return 0.0
    p = np.bincount(etichette, minlength=2) / len(etichette)
    return 1 - np.sum(p ** 2)


print("Gini di un gruppo metà e metà:", gini([0, 1, 0, 1]))
print("Gini di un gruppo puro:", gini([1, 1, 1]))
print(f"Gini della radice (tutti i giorni di training): {gini(y_tr.to_numpy()):.4f}")

# %% [markdown]
# ## Come l'albero sceglie la domanda
#
# Una domanda del tipo «temperatura ≤ soglia» divide i giorni in due figli. Il suo punteggio è il **Gini pesato** dei figli:
# la media dei loro Gini, pesata con quanti giorni ci finiscono. Le soglie da provare stanno a metà tra due valori consecutivi.
# Proviamole tutte per la temperatura.

# %%
def gini_pesato_soglia(valori, etichette, soglia):
    """Gini pesato dei due figli della domanda «valore ≤ soglia»."""
    a_sinistra = valori <= soglia
    n, n_sinistra = len(etichette), a_sinistra.sum()
    return (n_sinistra * gini(etichette[a_sinistra]) + (n - n_sinistra) * gini(etichette[~a_sinistra])) / n


temperatura_tr = X_tr["temperatura"].to_numpy()
y_arr = y_tr.to_numpy()

distinti = np.unique(temperatura_tr)
soglie = (distinti[:-1] + distinti[1:]) / 2
punteggi = np.array([gini_pesato_soglia(temperatura_tr, y_arr, s) for s in soglie])

migliore = soglie[np.argmin(punteggi)]
print(f"{len(soglie)} soglie provate. La migliore è «temperatura ≤ {migliore:.2f}», con Gini pesato {punteggi.min():.4f}")

plt.plot(soglie, punteggi)
plt.axvline(migliore, color="C1", linestyle="--")
plt.xlabel("soglia sulla temperatura (°C)")
plt.ylabel("Gini pesato dei due figli")
plt.show()

# %% [markdown]
# ## Tocca a te 2: e se la domanda fosse sulla pioggia?
#
# Fai lo stesso per la **pioggia**: prova tutte le soglie a metà tra due valori consecutivi e tieni il Gini pesato più basso.
# Usa `gini_pesato_soglia`, già definita sopra. Scrivi il risultato in `gini_pioggia`: sarà più alto di quello della temperatura.

# %% esercizio-2
pioggia_tr = X_tr["pioggia"].to_numpy()

# Tocca a te: soglie a metà tra due valori consecutivi, poi il minimo dei Gini pesati
gini_pioggia = None

# %%
def _gini_pioggia_sklearn():
    from sklearn.tree import DecisionTreeClassifier
    t = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_tr[["pioggia"]], y_tr).tree_
    return (t.n_node_samples[1] * t.impurity[1] + t.n_node_samples[2] * t.impurity[2]) / t.n_node_samples[0]


controlla("Gini pesato migliore sulla pioggia", lambda: np.isclose(gini_pioggia, _gini_pioggia_sklearn()),
          "valori = np.unique(pioggia_tr); soglie = (valori[:-1] + valori[1:]) / 2; poi il min di gini_pesato_soglia(pioggia_tr, y_arr, s) per ogni s.")
if gini_pioggia is not None:
    print(f"Pioggia: {gini_pioggia:.4f} · temperatura: {punteggi.min():.4f}. L'albero sceglie la temperatura per la radice.")

# %% [markdown]
# ## Lo stesso albero con scikit-learn
#
# `DecisionTreeClassifier` fa tutto questo, ripetuto in ogni figlio. Con `max_depth=2` l'albero ha al massimo due domande in fila.
# `export_text` lo scrive come un elenco di regole.

# %%
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

albero = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_tr, y_tr)
print(export_text(albero, feature_names=list(X.columns)))

plt.figure(figsize=(9, 5))
plot_tree(albero, feature_names=list(X.columns), class_names=["non pieno", "pieno"], filled=True, fontsize=8)
plt.show()

print(f"Importanza delle feature: temperatura {albero.feature_importances_[0]:.3f}, pioggia {albero.feature_importances_[1]:.3f}")
print(f"Accuratezza sulla validazione: {albero.score(X_va, y_va):.3f}")

# %% [markdown]
# ## Fin dove farlo crescere
#
# Senza limiti l'albero divide finché ogni foglia è pura. Guarda cosa fanno l'accuratezza di training e quella di validazione
# al crescere della profondità massima.

# %%
profondita = list(range(1, 14))
acc_training, acc_validazione_pr, foglie_pr = [], [], []
for p in profondita:
    a = DecisionTreeClassifier(max_depth=p, random_state=0).fit(X_tr, y_tr)
    acc_training.append(a.score(X_tr, y_tr))
    acc_validazione_pr.append(a.score(X_va, y_va))
    foglie_pr.append(a.get_n_leaves())

print("profondità  foglie  training  validazione")
for p, f, t, v in zip(profondita, foglie_pr, acc_training, acc_validazione_pr):
    print(f"{p:10d}  {f:6d}  {t:8.3f}  {v:11.3f}")

plt.plot(profondita, acc_training, marker="o", label="training")
plt.plot(profondita, acc_validazione_pr, marker="o", label="validazione")
plt.xlabel("profondità massima")
plt.ylabel("accuratezza")
plt.legend()
plt.show()

# %% [markdown]
# Il training sale sempre; la validazione si ferma e poi scende. È l'overfitting del modulo 6: le domande in fondo all'albero
# spiegano le stranezze dei giorni di training, non il servizio.
#
# ## Potare un albero
#
# L'alternativa è far crescere l'albero e poi tagliare i rami che abbassano poco l'impurità rispetto alle foglie che aggiungono:
# `ccp_alpha`. Più è alto, più l'albero si accorcia.

# %%
completo = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
print(f"Albero senza limiti: {completo.get_depth()} livelli, {completo.get_n_leaves()} foglie")

print("alfa     foglie  training  validazione")
for alfa in [0, 0.001, 0.004, 0.005, 0.01, 0.05]:
    a = DecisionTreeClassifier(ccp_alpha=alfa, random_state=0).fit(X_tr, y_tr)
    print(f"{alfa:<7}  {a.get_n_leaves():6d}  {a.score(X_tr, y_tr):8.3f}  {a.score(X_va, y_va):11.3f}")

# %% [markdown]
# ## Tocca a te 3: scegli α sulla validazione
#
# Per ogni valore della lista `ALFE`, addestra un albero con `ccp_alpha=alfa` sul training e misura l'accuratezza sulla **validazione**
# (non sul test!). Scrivi in `alfa_migliore` il valore con l'accuratezza più alta, e in `acc_validazione` quell'accuratezza.

# %% esercizio-3
ALFE = [0, 0.001, 0.004, 0.005, 0.01, 0.05]

# Tocca a te: un albero per ogni α, l'accuratezza sulla validazione, poi il massimo
alfa_migliore = None
acc_validazione = None

# %%
def _accuratezze_vere():
    return [(DecisionTreeClassifier(ccp_alpha=a, random_state=0).fit(X_tr, y_tr).predict(X_va) == y_va).mean() for a in ALFE]


controlla("α migliore sulla validazione", lambda: alfa_migliore == ALFE[int(np.argmax(_accuratezze_vere()))],
          "un ciclo su ALFE: DecisionTreeClassifier(ccp_alpha=alfa, random_state=0).fit(X_tr, y_tr).score(X_va, y_va), poi np.argmax.")
controlla("accuratezza di validazione di quell'α", lambda: np.isclose(acc_validazione, max(_accuratezze_vere())),
          "è il massimo delle accuratezze che hai calcolato (max(...)).")

# %% [markdown]
# ## Quando il valore è un numero: l'albero di regressione
#
# Per prevedere i `noleggi` (un numero) la previsione di una foglia è la **media** dei noleggi dei suoi giorni, e l'impurità
# è l'MSE attorno a quella media. Usiamo la sola temperatura e guardiamo la previsione al variare della profondità.

# %%
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

noleggi = dati["noleggi"]
T_tr, T_va = X_tr[["temperatura"]], X_va[["temperatura"]]
noleggi_tr, noleggi_va = noleggi[posto < 3], noleggi[posto == 3]

griglia = pd.DataFrame({"temperatura": np.linspace(-2, 30, 300)})
plt.scatter(T_tr["temperatura"], noleggi_tr, s=8, alpha=0.3, color="gray")
for p in [2, 4, 8]:
    r = DecisionTreeRegressor(max_depth=p, random_state=0).fit(T_tr, noleggi_tr)
    plt.plot(griglia["temperatura"], r.predict(griglia), label=f"profondità {p}")
plt.xlabel("temperatura (°C)")
plt.ylabel("noleggi")
plt.legend()
plt.show()

print("profondità  foglie  RMSE training  RMSE validazione")
for p in [1, 2, 3, 4, 6, 8]:
    r = DecisionTreeRegressor(max_depth=p, random_state=0).fit(T_tr, noleggi_tr)
    print(f"{p:10d}  {r.get_n_leaves():6d}  {root_mean_squared_error(noleggi_tr, r.predict(T_tr)):13.1f}  "
          f"{root_mean_squared_error(noleggi_va, r.predict(T_va)):16.1f}")

# %% [markdown]
# La previsione è **a gradini**: ogni foglia è un solo numero.
#
# ## Tocca a te 4: le due foglie del primo taglio
#
# Un albero di regressione di profondità 1 divide i giorni di training con la domanda «temperatura ≤ 9,6». Calcola la previsione
# delle due foglie: `media_sinistra`, la media dei noleggi dei giorni di training con temperatura **≤ 9,6**, e `media_destra`,
# quella dei giorni con temperatura **> 9,6**.

# %% esercizio-4
temperatura_arr = T_tr["temperatura"].to_numpy()
noleggi_arr = noleggi_tr.to_numpy()

# Tocca a te: le due medie
media_sinistra = None
media_destra = None

# %%
def _foglie_vere():
    t = DecisionTreeRegressor(max_depth=1, random_state=0).fit(T_tr, noleggi_tr).tree_
    return t.threshold[0], t.value[1, 0, 0], t.value[2, 0, 0]


controlla("le due previsioni del primo taglio",
          lambda: np.isclose(_foglie_vere()[0], 9.6, atol=1e-4)
          and np.allclose([media_sinistra, media_destra], _foglie_vere()[1:]),
          "noleggi_arr[temperatura_arr <= 9.6].mean() e noleggi_arr[temperatura_arr > 9.6].mean()")
if media_sinistra is not None and media_destra is not None:
    print(f"Sotto i 9,6 °C si prevedono {media_sinistra:.0f} noleggi, sopra {media_destra:.0f}.")

# %% [markdown]
# ## Lo scaling non serve a un albero
#
# Per k-NN e per la discesa standardizzare le feature era essenziale. Per un albero ogni domanda guarda una feature sola,
# e lo scaling non cambia l'ordine dei giorni lungo quella feature. Verifichiamolo.

# %%
from sklearn.preprocessing import StandardScaler

scalatore = StandardScaler().fit(X_tr)
libero = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
libero_scalato = DecisionTreeClassifier(random_state=0).fit(scalatore.transform(X_tr), y_tr)

stesse = np.array_equal(libero.predict(X_va), libero_scalato.predict(scalatore.transform(X_va)))
print("Stesse previsioni sulla validazione, con e senza scaling:", stesse)
print(f"Soglia della radice: {libero.tree_.threshold[0]:.2f} °C senza scaling, {libero_scalato.tree_.threshold[0]:.3f} con lo scaling")

# %% [markdown]
# ## Il test, una volta sola
#
# Abbiamo scelto α sulla validazione. Solo ora apriamo il test, una volta, per l'albero scelto e per quello senza limiti.

# %%
scelto = DecisionTreeClassifier(ccp_alpha=0.005, random_state=0).fit(X_tr, y_tr)
print(f"Albero potato (α = 0,005, {scelto.get_n_leaves()} foglie): test {scelto.score(X_te, y_te):.3f}")
print(f"Albero senza limiti ({libero.get_n_leaves()} foglie): test {libero.score(X_te, y_te):.3f}")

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


ATTESI = 6
mancano = [n for n, ok in _esiti.items() if not ok]
if len(_esiti) == ATTESI and not mancano:
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("ml-da-capo/10-alberi-decisionali.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Aggiungi `umidita` alle feature, sostituendo i valori mancanti con la mediana del training (come nel modulo 3). L'albero senza limiti
#   la usa? E l'albero di profondità 2? Confronta `feature_importances_`.
# - Prova `min_samples_leaf` (10, 20, 40) al posto di `max_depth`: quale foglia minima dà la validazione migliore?
# - Un albero solo cambia molto se cambiano pochi giorni di training: addestralo su tre sottoinsiemi diversi e confronta la radice.
#   Il modulo 11 mette insieme tanti alberi per risolvere proprio questo.

# %% [markdown]
# ## Soluzioni
#
# Una per ogni *Tocca a te*. Copiale nella cella giusta solo dopo averci provato.

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# def entropia(etichette):
#     p = np.bincount(etichette, minlength=2) / len(etichette)
#     p = p[p > 0]
#     return -np.sum(p * np.log2(p))
#
#
# entropia_radice = entropia(y_tr.to_numpy())
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# pioggia_tr = X_tr["pioggia"].to_numpy()
#
# valori = np.unique(pioggia_tr)
# soglie_pioggia = (valori[:-1] + valori[1:]) / 2
# gini_pioggia = min(gini_pesato_soglia(pioggia_tr, y_arr, s) for s in soglie_pioggia)
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# ALFE = [0, 0.001, 0.004, 0.005, 0.01, 0.05]
#
# accuratezze = []
# for alfa in ALFE:
#     potato = DecisionTreeClassifier(ccp_alpha=alfa, random_state=0).fit(X_tr, y_tr)
#     accuratezze.append(potato.score(X_va, y_va))
#
# alfa_migliore = ALFE[int(np.argmax(accuratezze))]
# acc_validazione = max(accuratezze)
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# temperatura_arr = T_tr["temperatura"].to_numpy()
# noleggi_arr = noleggi_tr.to_numpy()
#
# media_sinistra = noleggi_arr[temperatura_arr <= 9.6].mean()
# media_destra = noleggi_arr[temperatura_arr > 9.6].mean()
# ```

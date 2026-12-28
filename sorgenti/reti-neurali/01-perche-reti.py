# %% [markdown]
# # 1 · Perché le reti
#
# Notebook del modulo 1 di **Reti neurali da zero**, su MaestraLab Studio: [apri il modulo](https://studio.maestralab.it/reti-neurali/moduli/perche-reti).
#
# La domanda è: **perché una retta non basta per prevedere i noleggi di ogni ora, e che cosa fa in più una rete?**
# Parti dallo XOR, il caso più piccolo che nessuna retta risolve, poi confronti sui dati veri di *Borgofranco in bici*
# una retta, una retta con le feature fatte a mano e una rete, e infine togli dati per vedere l'overfitting.
# Fai le celle **Tocca a te** nell'ordine: ognuna ha subito sotto un controllo. Alla fine, se i controlli
# sono tutti giusti, compare il codice da scrivere nel modulo. Durata: circa 30 minuti.
#
# Le soluzioni sono in fondo, se ti blocchi. Prima provaci senza: è lì che si impara.

# %%
# Preparazione: esegui questa cella per prima (Runtime → Esegui tutto va bene).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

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
    return 1 / (1 + np.exp(-z))


X = dati[["ora", "feriale", "temperatura", "pioggia"]].to_numpy()  # le quattro colonne grezze
y = dati["noleggi"].to_numpy()  # il valore da prevedere
Z = None  # le colonne portate a una scala comune: le costruisci più avanti

print(f"{len(dati)} ore, colonne: {', '.join(dati.columns)}")

# %% [markdown]
# ## Lo XOR, il caso più piccolo
#
# Due ingressi che valgono 0 o 1. L'uscita deve essere 1 quando sono **diversi** e 0 quando sono uguali.
# Nessuna retta separa i quattro punti: una retta ne sbaglia sempre almeno uno. Una rete con due neuroni nascosti sì.
#
# I pesi sono quelli del modulo, scritti a mano:
#
# - $h_1 = \sigma(6(x_1 - x_2) - 4)$ si accende quando $x_1$ supera $x_2$;
# - $h_2 = \sigma(6(x_2 - x_1) - 4)$ si accende nel caso opposto;
# - $\hat{y} = \sigma(6 h_1 + 6 h_2 - 3)$ dice sì se almeno uno dei due è acceso.

# %%
# I quattro punti: una riga per punto, colonne x1 e x2. La classe giusta è 0, 0, 1, 1.
punti = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
classi = np.array([0, 0, 1, 1])

# %% [markdown]
# ## Tocca a te 1: la rete dello XOR
#
# Calcola, per tutti e quattro i punti insieme, `h1`, `h2` e `y_hat` (tre vettori di quattro numeri).
# Usa `punti[:, 0]` per $x_1$ e `punti[:, 1]` per $x_2$, e la funzione `sigmoide`.
# Nel modulo, a mano, nel punto $(1,\ 0)$ viene $\hat{y} \approx 0{,}908$.

# %% esercizio-1
# Tocca a te: tre righe
h1 = None
h2 = None
y_hat = None

# %%
def _xor(x1, x2):
    """La stessa rete scritta un punto alla volta: serve solo al controllo."""
    a = sigmoide(6 * (x1 - x2) - 4)
    b = sigmoide(6 * (x2 - x1) - 4)
    return a, b, sigmoide(6 * a + 6 * b - 3)


controlla("la rete dello XOR",
          lambda: np.allclose(h1, [_xor(*p)[0] for p in punti]) and np.allclose(h2, [_xor(*p)[1] for p in punti])
          and np.allclose(y_hat, [_xor(*p)[2] for p in punti]) and np.array_equal(y_hat > 0.5, classi == 1),
          "h1 = sigmoide(6 * (punti[:, 0] - punti[:, 1]) - 4); h2 con i due ingressi scambiati; y_hat = sigmoide(6 * h1 + 6 * h2 - 3)")

# %%
if y_hat is not None:
    for (x1, x2), c, p in zip(punti, classi, y_hat):
        print(f"({x1}, {x2})  classe {c}  uscita {p:.3f}")

# %% [markdown]
# ## I noleggi di Borgofranco
#
# Ora i dati veri: un'ora per riga, per tutto il 2026. Guarda i noleggi medi di ogni ora, nei giorni feriali e nei festivi.
# Nei feriali ci sono due picchi (chi va al lavoro, chi torna), nei festivi una collina il pomeriggio.
# Una retta sull'ora può solo salire o solo scendere: non disegna nessuna delle due forme.

# %%
profilo = dati.groupby(["feriale", "ora"])["noleggi"].mean().unstack(0)
plt.plot(profilo.index, profilo[1], label="feriali")
plt.plot(profilo.index, profilo[0], label="festivi")
plt.xlabel("Ora del giorno")
plt.ylabel("Noleggi medi per ora")
plt.legend()
plt.show()

# %% [markdown]
# ## Tocca a te 2: dividere per giorno
#
# Per valutare un modello si tengono da parte alcune ore. Ma le 24 ore di uno stesso giorno si somigliano molto:
# se finissero metà nel training e metà nella validazione, la validazione sarebbe troppo facile.
# Si divide quindi **per giorno**:
#
# - `giorno`: il numero del giorno di ogni ora (le ore 0-23 del primo giorno hanno 0, le successive 1, e così via);
# - `posto`: il resto di `giorno` diviso per 5;
# - `training`: vero dove il posto è 0, 1 o 2; `validazione`: vero dove il posto è 3 (il 4 è il test, che qui non si apre).
#
# Sono quattro array lunghi quanto la tabella: `training` e `validazione` sono booleani.

# %% esercizio-2
# Tocca a te: quattro righe
giorno = None
posto = None
training = None
validazione = None

# %%
controlla("la divisione per giorno",
          lambda: np.array_equal(training, np.repeat(np.arange(365) % 5, 24) <= 2)
          and np.array_equal(validazione, np.repeat(np.arange(365) % 5, 24) == 3)
          and training.sum() == 5256 and validazione.sum() == 1752,
          "giorno = np.arange(len(dati)) // 24; posto = giorno % 5; training = posto <= 2; validazione = posto == 3")

# %%
if training is not None:
    Z = StandardScaler().fit(X[training]).transform(X)  # media e deviazione solo dal training
    print(f"training: {training.sum()} ore ({len(np.unique(giorno[training]))} giorni), "
          f"validazione: {validazione.sum()} ore ({len(np.unique(giorno[validazione]))} giorni)")

# %% [markdown]
# ## Tocca a te 3: la retta di riferimento
#
# Il primo modello è una `LinearRegression` sulle quattro colonne grezze (già portate a una scala comune in `Z`),
# addestrata sul training. Poi misura l'R² **sulla validazione**.
#
# Scrivi `retta` (il modello addestrato) e `r2_retta` (un numero). Ricorda: `r2_score(vero, previsto)`.

# %% esercizio-3
# Tocca a te: due righe
retta = None
r2_retta = None

# %%
_posto = np.repeat(np.arange(365) % 5, 24)
_tr, _va = _posto <= 2, _posto == 3


def _r2_minimi_quadrati(M):
    """R² in validazione di una regressione lineare con i minimi quadrati, scritta con NumPy."""
    A = np.column_stack([M, np.ones(len(M))])
    coef = np.linalg.lstsq(A[_tr], y[_tr], rcond=None)[0]
    previsti = A[_va] @ coef
    return 1 - ((y[_va] - previsti) ** 2).sum() / ((y[_va] - y[_va].mean()) ** 2).sum()


controlla("la retta di riferimento",
          lambda: np.isclose(r2_retta, _r2_minimi_quadrati(X), atol=1e-4) and hasattr(retta, "coef_"),
          "retta = LinearRegression().fit(Z[training], y[training]); r2_retta = r2_score(y[validazione], retta.predict(Z[validazione]))")

# %% [markdown]
# Un R² basso: la retta spiega meno di un quarto della variabilità dei noleggi.
#
# ## Tocca a te 4: le feature fatte a mano
#
# Si può aiutare la retta con colonne nuove. Qui costruisci l'**interazione ora × tipo di giorno**:
# una colonna per ognuna delle 48 coppie (ora, feriale o festivo), che vale 1 per le ore di quella coppia e 0 per le altre,
# più la temperatura e la pioggia.
#
# - `codice`: per ogni ora un numero da 0 a 47, `ora + 24 * feriale`;
# - `X_inter`: la matrice con 50 colonne: `np.eye(48)[codice]` ha già le 48 colonne a 0 e 1; aggiungi in fondo temperatura e pioggia con `np.column_stack`;
# - `r2_inter`: l'R² in validazione di una `LinearRegression` su `X_inter`, addestrata sul training.

# %% esercizio-4
# Tocca a te: tre righe (più il modello)
codice = None
X_inter = None
r2_inter = None

# %%
_ref_inter = np.column_stack([np.eye(48)[(dati["ora"] + 24 * dati["feriale"]).to_numpy()], dati[["temperatura", "pioggia"]].to_numpy()])
controlla("le feature fatte a mano",
          lambda: X_inter.shape == (8760, 50) and np.allclose(X_inter[:, :48].sum(axis=1), 1)
          and np.isclose(r2_inter, _r2_minimi_quadrati(_ref_inter), atol=1e-3),
          "codice = (dati['ora'] + 24 * dati['feriale']).to_numpy(); X_inter = np.column_stack([np.eye(48)[codice], dati[['temperatura', 'pioggia']].to_numpy()]); poi LinearRegression sul training")

# %% [markdown]
# Con le feature giuste la retta arriva a un R² molto più alto. Ma qualcuno ha dovuto **pensarle**: guardare il grafico,
# capire che l'ora non è un numero e che la forma cambia con il tipo di giorno.
#
# ## Tocca a te 5: la rete
#
# Ora la rete: **le stesse quattro colonne grezze**, nessuna idea scritta a mano. Usa un `MLPRegressor` con due strati nascosti,
# da 32 e 16 neuroni: `MLPRegressor((32, 16), max_iter=500, random_state=0)`. Addestralo sul training (`Z[training]`, `y[training]`).
#
# Scrivi `rete` (il modello addestrato) e `r2_rete` (l'R² in validazione).

# %% esercizio-5
# Tocca a te: due righe
rete = None
r2_rete = None

# %%
_ref_rete = MLPRegressor((32, 16), max_iter=500, random_state=0).fit(Z[_tr], y[_tr]) if Z is not None else None
controlla("la rete sui noleggi",
          lambda: tuple(rete.hidden_layer_sizes) == (32, 16)
          and np.isclose(r2_rete, r2_score(y[_va], _ref_rete.predict(Z[_va])), atol=0.02) and r2_rete > 0.9,
          "rete = MLPRegressor((32, 16), max_iter=500, random_state=0).fit(Z[training], y[training]); r2_rete = r2_score(y[validazione], rete.predict(Z[validazione]))")

# %% [markdown]
# La rete riceve le quattro colonne grezze e fa meglio delle cinquanta colonne scritte a mano. Quanti parametri ha?
# Ogni neurone ha un peso per ogni ingresso e un bias: $32 \cdot 5 + 16 \cdot 33 + 1 \cdot 17$. Controlla, e guarda tre giorni di validazione.

# %%
if rete is not None and retta is not None:
    print("parametri:", sum(w.size for w in rete.coefs_) + sum(b.size for b in rete.intercepts_))
    giorni3 = np.flatnonzero(validazione)[:72]  # i primi tre giorni di validazione
    plt.plot(y[giorni3], label="noleggi veri", color="black")
    plt.plot(retta.predict(Z[giorni3]), label="retta")
    plt.plot(rete.predict(Z[giorni3]), label="rete")
    plt.xlabel("Ore (tre giorni di validazione)")
    plt.ylabel("Noleggi per ora")
    plt.legend()
    plt.show()

# %% [markdown]
# ## Tocca a te 6: con pochi dati
#
# Una rete non è sempre meglio. Togli i dati: tieni **solo le prime 120 ore di training** (cinque giorni) e addestra di nuovo retta e rete.
# Poi confronta, sulle stesse 120 ore e sulla validazione.
#
# - `prime120`: gli indici delle prime 120 ore di training (`np.flatnonzero(training)[:120]`);
# - `r2_retta_120`: l'R² in validazione di una `LinearRegression` addestrata su quelle ore;
# - `r2_rete_120` e `r2_rete_120_training`: l'R² in validazione e sul training di `MLPRegressor((32, 16), max_iter=2000, random_state=0)` addestrato su quelle ore.

# %% esercizio-6
# Tocca a te: cinque righe (più i due modelli)
prime120 = None
r2_retta_120 = None
r2_rete_120 = None
r2_rete_120_training = None

# %%
_p120 = np.flatnonzero(_tr)[:120]
_rete120 = MLPRegressor((32, 16), max_iter=2000, random_state=0).fit(Z[_p120], y[_p120]) if Z is not None else None
controlla("pochi dati",
          lambda: np.array_equal(prime120, _p120)
          and np.isclose(r2_retta_120, r2_score(y[_va], LinearRegression().fit(Z[_p120], y[_p120]).predict(Z[_va])), atol=1e-4)
          and np.isclose(r2_rete_120, r2_score(y[_va], _rete120.predict(Z[_va])), atol=0.05)
          and np.isclose(r2_rete_120_training, r2_score(y[_p120], _rete120.predict(Z[_p120])), atol=0.05)
          and r2_rete_120_training > 0.8 and r2_rete_120 < r2_retta_120,
          "prime120 = np.flatnonzero(training)[:120]; addestra LinearRegression e MLPRegressor((32, 16), max_iter=2000, random_state=0) su Z[prime120]; R² con r2_score")

# %%
if r2_rete_120 is not None:
    print("                R² training   R² validazione")
    print(f"rete            {r2_rete_120_training:11.2f}   {r2_rete_120:14.2f}")
    print(f"retta           {r2_score(y[prime120], LinearRegression().fit(Z[prime120], y[prime120]).predict(Z[prime120])):11.2f}   {r2_retta_120:14.2f}")

# %% [markdown]
# Sul training la rete è quasi perfetta; su ore nuove ha un R² **negativo**, peggio che prevedere sempre la media: ha imparato anche il rumore
# di quelle 120 ore. È l'**overfitting**, e per riconoscerlo serve la validazione: confrontare retta e rete sul training avrebbe dato la rete come vincitrice.
# Con tutte le 5256 ore, la stessa rete batte la retta.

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
    print("Tutto giusto. Il codice del modulo è:", codice_completamento("reti-neurali/01-perche-reti.ipynb"))
else:
    print(f"Controlli giusti: {sum(_esiti.values())} di {ATTESI}. Rivedi le celle con ✗ e riesegui i controlli.")

# %% [markdown]
# ## Per andare oltre
#
# - Cambia la rete: prova `(4,)`, `(32,)` e `(64, 64, 64)` e confronta l'R² in validazione. Una rete più grande è sempre meglio? E con le sole 120 ore?
# - Rifai la divisione **ora per ora**, a caso, invece che per giorno: l'R² in validazione sale. Perché non è un buon segno?
# - Il modulo 2 apre il neurone: che cosa fa uno solo di quei 32 neuroni, con i suoi pesi e il suo bias, e come si disegna il suo confine di decisione.

# %% [markdown]
# ## Soluzioni

# %% [markdown] soluzione-1
# **Soluzione 1**
#
# ```python
# h1 = sigmoide(6 * (punti[:, 0] - punti[:, 1]) - 4)
# h2 = sigmoide(6 * (punti[:, 1] - punti[:, 0]) - 4)
# y_hat = sigmoide(6 * h1 + 6 * h2 - 3)
# ```

# %% [markdown] soluzione-2
# **Soluzione 2**
#
# ```python
# giorno = np.arange(len(dati)) // 24
# posto = giorno % 5
# training = posto <= 2
# validazione = posto == 3
# ```

# %% [markdown] soluzione-3
# **Soluzione 3**
#
# ```python
# retta = LinearRegression().fit(Z[training], y[training])
# r2_retta = r2_score(y[validazione], retta.predict(Z[validazione]))
# ```

# %% [markdown] soluzione-4
# **Soluzione 4**
#
# ```python
# codice = (dati["ora"] + 24 * dati["feriale"]).to_numpy()
# X_inter = np.column_stack([np.eye(48)[codice], dati[["temperatura", "pioggia"]].to_numpy()])
# modello = LinearRegression().fit(X_inter[training], y[training])
# r2_inter = r2_score(y[validazione], modello.predict(X_inter[validazione]))
# ```

# %% [markdown] soluzione-5
# **Soluzione 5**
#
# ```python
# rete = MLPRegressor((32, 16), max_iter=500, random_state=0).fit(Z[training], y[training])
# r2_rete = r2_score(y[validazione], rete.predict(Z[validazione]))
# ```

# %% [markdown] soluzione-6
# **Soluzione 6**
#
# ```python
# prime120 = np.flatnonzero(training)[:120]
# retta_120 = LinearRegression().fit(Z[prime120], y[prime120])
# rete_120 = MLPRegressor((32, 16), max_iter=2000, random_state=0).fit(Z[prime120], y[prime120])
# r2_retta_120 = r2_score(y[validazione], retta_120.predict(Z[validazione]))
# r2_rete_120 = r2_score(y[validazione], rete_120.predict(Z[validazione]))
# r2_rete_120_training = r2_score(y[prime120], rete_120.predict(Z[prime120]))
# ```

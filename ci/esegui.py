"""Controllo dei notebook, in CI e in locale: python ci/esegui.py [notebook ...]

Per ogni notebook:
1. lo esegue così com'è, con le celle "Tocca a te" vuote: nessuna cella deve fermarsi con un
   errore, e il codice del modulo non deve comparire;
2. ne fa una copia risolta (ogni cella con il tag esercizio-N prende il codice della cella
   soluzione-N) e la esegue: tutti i controlli devono essere giusti e deve comparire il codice
   del modulo, uguale a quello che calcola MaestraLab Studio.
"""

import copy
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RADICE = Path(__file__).resolve().parent.parent


def codice_completamento(percorso: str) -> str:
    """Lo stesso conto di src/lib/corsi-lab/notebook.ts: FNV-1a a 32 bit, base32 di Crockford."""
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


def tag(cella, prefisso: str):
    for t in cella.get("metadata", {}).get("tags", []):
        if t.startswith(prefisso):
            return t[len(prefisso):]
    return None


def esegui(nb, cartella: Path):
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(cartella)}}).execute()
    return nb


def uscite(nb) -> str:
    testo = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                testo.append(o.get("text", ""))
            elif "data" in o and "text/plain" in o["data"]:
                testo.append(o["data"]["text/plain"])
    return "".join(testo)


def risolto(nb):
    soluzioni = {}
    for c in nb.cells:
        n = tag(c, "soluzione-")
        if n is None:
            continue
        m = re.search(r"```python\n(.*?)```", c.source, re.S)
        if not m:
            raise SystemExit(f"soluzione-{n} senza blocco ```python")
        soluzioni[n] = m.group(1).strip()
    copia = copy.deepcopy(nb)
    esercizi = [c for c in copia.cells if tag(c, "esercizio-") is not None]
    if not esercizi or {tag(c, "esercizio-") for c in esercizi} != set(soluzioni):
        raise SystemExit("ogni cella esercizio-N deve avere la sua soluzione-N, e viceversa")
    for c in esercizi:
        c.source = soluzioni[tag(c, "esercizio-")]
    return copia


def controlla(percorso: Path) -> None:
    relativo = percorso.resolve().relative_to(RADICE).as_posix()
    if not re.fullmatch(r"[a-z0-9-]+/\d{2}[a-z]?-[a-z0-9-]+\.ipynb", relativo):
        raise SystemExit(f"{relativo}: il nome deve essere corso/NN-slug-del-modulo.ipynb (NNb- per un modulo facoltativo)")
    atteso = codice_completamento(relativo)
    nb = nbformat.read(percorso, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and c.get("outputs"):
            raise SystemExit(f"{relativo}: salva il notebook senza output (Modifica → Cancella tutti gli output)")

    vuoto = uscite(esegui(copy.deepcopy(nb), percorso.parent))
    if atteso in vuoto:
        raise SystemExit(f"{relativo}: il codice compare anche con gli esercizi vuoti")
    if "✓" in vuoto:
        raise SystemExit(f"{relativo}: un controllo è giusto anche con l'esercizio vuoto")

    pieno = uscite(esegui(risolto(nb), percorso.parent))
    if "✗" in pieno:
        sbagliati = [r for r in pieno.splitlines() if r.startswith("✗")]
        raise SystemExit(f"{relativo}: con le soluzioni alcuni controlli falliscono:\n" + "\n".join(sbagliati))
    if atteso not in pieno:
        raise SystemExit(f"{relativo}: con le soluzioni non compare il codice {atteso}")
    print(f"ok  {relativo}  ({atteso})")


if __name__ == "__main__":
    notebook = [Path(p) for p in sys.argv[1:]] or sorted(RADICE.glob("*/[0-9][0-9]*-*.ipynb"))
    if not notebook:
        raise SystemExit("nessun notebook trovato")
    for p in notebook:
        controlla(p)

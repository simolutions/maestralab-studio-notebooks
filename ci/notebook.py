"""Sorgenti dei notebook: python ci/notebook.py costruisci | controlla | estrai <notebook.ipynb>

Ogni notebook <corso>/NN-slug.ipynb nasce da un sorgente sorgenti/<corso>/NN-slug.py, più facile da
leggere e da modificare del JSON. Il sorgente è diviso in celle da righe che iniziano con "# %%":

    # %% [markdown]                cella di testo: ogni riga perde il "# " iniziale ("#" da solo = riga vuota)
    # %%                           cella di codice
    # %% esercizio-1               cella di codice con il tag esercizio-1
    # %% [markdown] soluzione-1    cella di testo con il tag soluzione-1

- costruisci: riscrive ogni .ipynb dal suo sorgente (senza output, id delle celle fissi);
- controlla: si ferma se un .ipynb non ha il sorgente o non coincide con quello che ne esce (in CI);
- estrai: scrive il sorgente di un notebook che non lo ha ancora.
"""

import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RADICE = Path(__file__).resolve().parent.parent
SORGENTI = RADICE / "sorgenti"
METADATI = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
SEPARATORE = re.compile(r"^# %%(?: \[(markdown)\])?(?: ([a-z]+-\d+))?\s*$")


def da_sorgente(testo: str):
    celle, corrente = [], None
    for riga in testo.splitlines():
        m = SEPARATORE.match(riga)
        if m:
            corrente = {"testo": m.group(1) == "markdown", "tag": m.group(2), "righe": []}
            celle.append(corrente)
        elif corrente is None:
            if riga.strip():
                raise SystemExit(f"testo prima della prima cella: {riga!r}")
        elif corrente["testo"]:
            if riga != "#" and not riga.startswith("# ") and riga.strip():
                raise SystemExit(f"riga di una cella di testo senza '# ' davanti: {riga!r}")
            corrente["righe"].append(riga[2:])
        else:
            corrente["righe"].append(riga)
    nb = new_notebook(metadata=METADATI)
    for i, c in enumerate(celle, 1):
        sorgente = "\n".join(c["righe"]).strip("\n")
        cella = (new_markdown_cell if c["testo"] else new_code_cell)(sorgente)
        cella.id = f"cella-{i:02d}"
        if c["tag"]:
            cella.metadata["tags"] = [c["tag"]]
        nb.cells.append(cella)
    return nb


def a_sorgente(nb) -> str:
    blocchi = []
    for c in nb.cells:
        tags = c.get("metadata", {}).get("tags", [])
        testa = "# %%" + (" [markdown]" if c.cell_type == "markdown" else "") + (f" {tags[0]}" if tags else "")
        if c.cell_type == "markdown":
            corpo = "\n".join(("# " + r) if r else "#" for r in c.source.split("\n"))
        else:
            corpo = c.source
        blocchi.append(testa + "\n" + corpo)
    return "\n\n".join(blocchi) + "\n"


def sorgente_di(notebook: Path) -> Path:
    return SORGENTI / notebook.resolve().relative_to(RADICE).with_suffix(".py")


def notebook_di(sorgente: Path) -> Path:
    return RADICE / sorgente.resolve().relative_to(SORGENTI).with_suffix(".ipynb")


def json_di(nb) -> str:
    return nbformat.writes(nb) + "\n"


def costruisci() -> None:
    for s in sorted(SORGENTI.glob("*/[0-9][0-9]*-*.py")):
        destinazione = notebook_di(s)
        destinazione.write_text(json_di(da_sorgente(s.read_text())))
        print(f"scritto  {destinazione.relative_to(RADICE)}")


def controlla() -> None:
    errori = []
    for n in sorted(RADICE.glob("*/[0-9][0-9]*-*.ipynb")):
        s = sorgente_di(n)
        if not s.exists():
            errori.append(f"{n.relative_to(RADICE)}: manca il sorgente {s.relative_to(RADICE)}")
        elif n.read_text() != json_di(da_sorgente(s.read_text())):
            errori.append(f"{n.relative_to(RADICE)}: diverso dal sorgente (lancia python ci/notebook.py costruisci)")
    for s in sorted(SORGENTI.glob("*/[0-9][0-9]*-*.py")):
        if not notebook_di(s).exists():
            errori.append(f"{s.relative_to(RADICE)}: manca il notebook (lancia python ci/notebook.py costruisci)")
    if errori:
        raise SystemExit("\n".join(errori))
    print("ok  notebook e sorgenti coincidono")


def estrai(notebook: Path) -> None:
    s = sorgente_di(notebook)
    s.parent.mkdir(parents=True, exist_ok=True)
    s.write_text(a_sorgente(nbformat.read(notebook, as_version=4)))
    print(f"scritto  {s.relative_to(RADICE)}")


if __name__ == "__main__":
    comando, *argomenti = sys.argv[1:] or [""]
    if comando == "costruisci":
        costruisci()
    elif comando == "controlla":
        controlla()
    elif comando == "estrai" and len(argomenti) == 1:
        estrai(Path(argomenti[0]))
    else:
        raise SystemExit(__doc__)

# Notebook di MaestraLab Studio

I notebook dei corsi di [MaestraLab Studio](https://studio.maestralab.it), da aprire in Google Colab
dal modulo del corso. Ogni notebook ha le celle **Tocca a te** con un controllo sotto, le soluzioni
in fondo e, quando i controlli sono tutti giusti, un codice da scrivere nel modulo.

| Cartella | Corso |
| --- | --- |
| [`ml-da-capo/`](ml-da-capo) | Machine Learning da capo |
| [`reti-neurali/`](reti-neurali) | Reti neurali da zero |
| [`algebra-lineare/`](algebra-lineare) | Geometria e algebra lineare (in preparazione) |

I dati stanno in `<corso>/dati/`, con il significato delle colonne in `colonne.md`. Sono dati
inventati, generati da MaestraLab Studio con un seme fisso: i numeri dei moduli e dei notebook
coincidono.

## Regole per un notebook nuovo

- Si scrive il **sorgente** `sorgenti/<corso>/NN-<slug-del-modulo>.py` (celle separate da `# %%`,
  vedi `ci/notebook.py`) e il notebook si ricava con `python ci/notebook.py costruisci`. Il `.ipynb`
  non si modifica a mano: la CI controlla che coincida con il sorgente.
- Nome: `<corso>/NN-<slug-del-modulo>.ipynb`, salvato **senza output**.
- Ogni esercizio è una cella di codice con il tag `esercizio-N`; la sua soluzione è una cella di
  testo con il tag `soluzione-N` e un blocco ```` ```python ````.
- Le celle di controllo usano `controlla(...)`, che non si ferma mai con un errore.
- Solo librerie e versioni presenti in Colab (vedi `requirements-ci.txt`).

La CI (`ci/esegui.py`) esegue ogni notebook due volte: così com'è, dove nessuna cella deve dare
errore e il codice non deve comparire, e con le soluzioni al posto degli esercizi, dove tutti i
controlli devono essere giusti e il codice deve essere quello che si aspetta il modulo.

```bash
pip install -r requirements-ci.txt
python ci/notebook.py costruisci
python ci/notebook.py controlla
MPLBACKEND=Agg python ci/esegui.py
```

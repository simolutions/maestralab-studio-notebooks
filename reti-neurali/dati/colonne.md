# Borgofranco in bici, ora per ora: i dati

Dati sintetici di un bike sharing immaginario, generati da MaestraLab Studio per il corso Reti neurali da zero.
Gli altri dati di Borgofranco (noleggi giornalieri, abbonati, stazioni, bici) sono in [`ml-da-capo/dati`](../../ml-da-capo/dati).
Le cifre scritte a mano si caricano con `sklearn.datasets.load_digits` (Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, licenza CC BY 4.0).

## noleggi_ora.csv

Borgofranco in bici: i noleggi di ogni ora del 2026, con la temperatura e la pioggia di quell'ora. Gli stessi giorni (e lo stesso meteo del giorno) di noleggi.csv del corso Machine Learning da capo.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `data` | data | Giorno (AAAA-MM-GG) |
| `ora` | numero | Ora di inizio (0 = da mezzanotte all'una, 23 = dalle 23 a mezzanotte) |
| `giorno_settimana` | categoria | Giorno della settimana (lun … dom) |
| `feriale` | numero | 1 se è un giorno lavorativo, 0 se sabato, domenica o festa nazionale |
| `temperatura` | numero | Temperatura nell'ora (°C) |
| `pioggia` | numero | Pioggia caduta nell'ora (mm) |
| `noleggi` | numero | Noleggi iniziati nell'ora (il valore da prevedere) |

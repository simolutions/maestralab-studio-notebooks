# Borgofranco in bici: i dati

Dati sintetici di un bike sharing immaginario, generati da MaestraLab Studio per il corso Machine Learning da capo.

## noleggi.csv

Borgofranco in bici: noleggi di ogni giorno nel 2025 e nel 2026, con il meteo.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `data` | data | Giorno (AAAA-MM-GG) |
| `stagione` | categoria | Stagione astronomica |
| `giorno_settimana` | categoria | Giorno della settimana (lun … dom) |
| `festivo` | numero | 1 se sabato, domenica o festa nazionale, altrimenti 0 |
| `temperatura` | numero | Temperatura media del giorno (°C) |
| `umidita` | numero | Umidità relativa media (circa il 2% dei giorni manca) (%) |
| `vento` | numero | Velocità media del vento (km/h) |
| `pioggia` | numero | Pioggia caduta nel giorno (mm) |
| `noleggi` | numero | Noleggi del giorno (il valore da prevedere) |

## abbonati.csv

Borgofranco in bici: gli abbonati a fine 2026 e se hanno rinnovato l'abbonamento.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `id` | categoria | Codice dell'abbonato (non serve al modello) |
| `eta` | numero | Età (circa il 3% manca) (anni) |
| `zona` | categoria | Zona della stazione di partenza più usata |
| `studente` | categoria | Abbonamento a tariffa studenti (si/no) |
| `mesi_abbonamento` | numero | Da quanti mesi è abbonato (al massimo 60) (mesi) |
| `corse_mese` | numero | Corse medie al mese |
| `km_medi` | numero | Chilometri medi per corsa (circa il 2% manca) (km) |
| `usa_app` | categoria | Usa l'app per sbloccare la bici (si/no) |
| `reclami` | numero | Reclami inviati nell'ultimo anno |
| `rinnova` | numero | 1 se ha rinnovato l'abbonamento, 0 se no (il valore da prevedere) |

## stazioni.csv

Borgofranco in bici: le stazioni e come vengono usate (medie del 2026).

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `stazione` | categoria | Codice della stazione (non serve al modello) |
| `x_km` | numero | Posizione est-ovest dal municipio (km) |
| `y_km` | numero | Posizione nord-sud dal municipio (km) |
| `noleggi_giorno` | numero | Noleggi medi al giorno che partono dalla stazione |
| `partenze_mattina` | numero | Quota delle partenze del giorno tra le 7 e le 10 (%) |
| `arrivi_mattina` | numero | Quota degli arrivi del giorno tra le 7 e le 10 (%) |
| `quota_weekend` | numero | Quota dei noleggi della settimana fatti il sabato e la domenica (%) |
| `tipo` | categoria | Il tipo di stazione secondo il comune: non serve al clustering, serve a controllarlo alla fine |

## bici.csv

Borgofranco in bici: le bici della flotta con i dati dei sensori di novembre 2026 e il controllo del meccanico.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `bici` | categoria | Codice della bici (non serve al modello) |
| `tipo` | categoria | Muscolare o elettrica |
| `eta_mesi` | numero | Mesi dall'entrata in servizio (mesi) |
| `km_mese` | numero | Chilometri percorsi nel mese (km) |
| `vibrazione` | numero | Vibrazione media del telaio misurata dal sensore (mm/s) |
| `frenate_brusche` | numero | Frenate brusche registrate nel mese |
| `guasta` | numero | 1 se il meccanico ha trovato un guasto al controllo successivo: non serve al modello, serve a controllarlo |

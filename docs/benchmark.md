# Benchmark CardSense

Photos de cartes **fictives** générées avec une graine fixe (`cardsense_bench --count 50 --seed 42`), machine virtuelle 2 vCPU Xeon 2,3 GHz. La colonne « Contrôles OK avec correction » correspond aux cartes acceptées (MRZ valide et, si activé, cohérente avec la zone visuelle).

Cartes fictives générées (graine 42, 50 par niveau), moteur OCR : svm, contrôle de la zone visuelle activé

| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes | Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | Temps médian / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| facile | 50 | 98.0 % | 100.0 % | 94.0 % | 99.2 % | 94.0 % | 92.0 % | 94.0 % | 0 | 213 / 236 ms |
| moyen | 50 | 78.0 % | 100.0 % | 82.0 % | 95.5 % | 82.0 % | 82.0 % | 82.0 % | 0 | 180 / 219 ms |
| difficile | 50 | 68.0 % | 90.0 % | 58.0 % | 86.8 % | 60.0 % | 62.0 % | 62.0 % | 1 | 145 / 177 ms |
| **total** | 150 | 81.3 % | 96.7 % | 78.0 % | 93.8 % | 78.7 % | 78.7 % | 79.3 % | 1 | 175 / 225 ms |

Cartes fictives générées (graine 42, 50 par niveau), moteur OCR : svm, sans contrôle de la zone visuelle

| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes | Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | Temps médian / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| facile | 50 | 98.0 % | 100.0 % | 94.0 % | 99.2 % | 94.0 % | 94.0 % | 94.0 % | 0 | 113 / 186 ms |
| moyen | 50 | 78.0 % | 100.0 % | 82.0 % | 95.5 % | 82.0 % | 82.0 % | 82.0 % | 0 | 115 / 181 ms |
| difficile | 50 | 68.0 % | 90.0 % | 58.0 % | 86.8 % | 60.0 % | 64.0 % | 62.0 % | 1 | 155 / 189 ms |
| **total** | 150 | 81.3 % | 96.7 % | 78.0 % | 93.8 % | 78.7 % | 80.0 % | 79.3 % | 1 | 117 / 188 ms |

Cartes fictives générées (graine 42, 50 par niveau), moteur OCR : cnn, contrôle de la zone visuelle activé

| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes | Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | Temps médian / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| facile | 50 | 98.0 % | 100.0 % | 84.0 % | 99.0 % | 88.0 % | 90.0 % | 88.0 % | 1 | 78 / 94 ms |
| moyen | 50 | 78.0 % | 100.0 % | 80.0 % | 95.3 % | 82.0 % | 82.0 % | 82.0 % | 0 | 71 / 80 ms |
| difficile | 50 | 68.0 % | 90.0 % | 54.0 % | 86.7 % | 58.0 % | 58.0 % | 58.0 % | 0 | 67 / 78 ms |
| **total** | 150 | 81.3 % | 96.7 % | 72.7 % | 93.7 % | 76.0 % | 76.7 % | 76.0 % | 1 | 72 / 86 ms |

Cartes fictives générées (graine 42, 50 par niveau), moteur OCR : cnn, sans contrôle de la zone visuelle

| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes | Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | Temps médian / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| facile | 50 | 98.0 % | 100.0 % | 84.0 % | 99.0 % | 88.0 % | 90.0 % | 84.0 % | 3 | 45 / 56 ms |
| moyen | 50 | 78.0 % | 100.0 % | 80.0 % | 95.3 % | 82.0 % | 82.0 % | 80.0 % | 1 | 45 / 53 ms |
| difficile | 50 | 68.0 % | 90.0 % | 54.0 % | 86.7 % | 58.0 % | 60.0 % | 54.0 % | 3 | 51 / 71 ms |
| **total** | 150 | 81.3 % | 96.7 % | 72.7 % | 93.7 % | 76.0 % | 77.3 % | 72.7 % | 7 | 47 / 65 ms |

Cartes fictives générées (graine 42, 50 par niveau), moteur OCR : tesseract, sans contrôle de la zone visuelle

| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes | Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | Temps médian / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| facile | 50 | 98.0 % | 100.0 % | 0.0 % | 97.2 % | 0.0 % | 58.0 % | 42.0 % | 8 | 113 / 138 ms |
| moyen | 50 | 78.0 % | 100.0 % | 0.0 % | 93.7 % | 2.0 % | 50.0 % | 40.0 % | 5 | 115 / 150 ms |
| difficile | 50 | 68.0 % | 90.0 % | 0.0 % | 86.2 % | 0.0 % | 32.0 % | 30.0 % | 1 | 112 / 151 ms |
| **total** | 150 | 81.3 % | 96.7 % | 0.0 % | 92.4 % | 0.7 % | 46.7 % | 37.3 % | 14 | 113 / 147 ms |

Débit sur 60 photos fictives (2 cœurs logiques), moteur cnn

| Threads | Images/s | Accélération | MRZ valides |
|---|---|---|---|
| 1 | 10.6 | x1.00 | 49 / 60 |
| 2 | 20.3 | x1.92 | 49 / 60 |
| 4 | 18.8 | x1.78 | 49 / 60 |

# CardSense : lecture de la MRZ d'une carte d'identité en C++

![CI](https://github.com/mohammed-mrabet/cardsense/actions/workflows/ci.yml/badge.svg)

CardSense lit la **zone de lecture automatique (MRZ)** d'une carte d'identité photographiée et vérifie ses données. À partir d'une simple photo, il :

1. **détecte la carte** et la **redresse** (correction de perspective) ;
2. **contrôle la qualité** de la capture (flou, zones saturées, exposition, résolution) ;
3. **localise la MRZ** et retrouve le **sens de la carte** ;
4. **lit la MRZ case par case** avec, au choix :
   - un **réseau convolutif (CNN)** entraîné avec JAX, exporté en **ONNX** et exécuté en C++ avec `cv::dnn` ;
   - un classifieur **HOG + SVM** entraîné en C++ ;
   - **Tesseract** (LSTM), gardé comme point de comparaison ;
5. **analyse les champs** selon la norme ICAO 9303 (TD1, TD2, TD3), **corrige les erreurs d'OCR** grâce aux sommes de contrôle, puis **valide** le document ;
6. **compare la MRZ au texte imprimé** sur la carte (nom, numéro, dates). C'est la seule protection du nom, qui n'a pas de somme de contrôle.

Le projet fournit aussi :
- une **ligne de commande** ;
- un **traitement par lots multi-thread** ;
- un **service REST** avec une **page de démonstration** ;
- un **benchmark reproductible**.

Il est écrit en **C++20** avec OpenCV 4, l'API C++ de Tesseract 5, cpp-httplib, GoogleTest et CMake.

> **Données 100 % fictives.** Toutes les cartes de ce dépôt sont **générées par le programme**. Elles portent l'État « Utopia » (code `UTO`, réservé par l'ICAO aux spécimens), la mention « SPÉCIMEN » et des noms inventés. Le CNN et le SVM sont entraînés sur des caractères générés à partir d'un fichier de police. Aucune pièce d'identité réelle n'a été utilisée.

![Étapes de la chaîne de traitement](docs/images/pipeline.jpg)

## Résultats mesurés

Le benchmark génère 150 photos fictives (50 faciles, 50 moyennes, 50 difficiles) à partir d'une graine fixe : `cardsense_bench --count 50 --seed 42`. Les résultats sont donc reproductibles. Mesures relevées sur une machine virtuelle de 2 vCPU (Xeon 2,3 GHz). Le détail par niveau se trouve dans [`docs/benchmark.md`](docs/benchmark.md), et la CI le recalcule à chaque push.

| Lecture de la MRZ | Contrôle du texte imprimé | Caractères justes | **MRZ exacte** | Cartes acceptées | **Faux positifs** | Temps médian |
|---|---|---|---|---|---|---|
| **HOG + SVM** (par défaut) | oui | 93,8 % | **79,3 %** | 78,7 % | **1** | 175 ms |
| HOG + SVM | non | 93,8 % | 79,3 % | 80,0 % | 1 | 117 ms |
| **CNN ONNX** | oui | 93,7 % | 76,0 % | 76,7 % | **1** | **72 ms** |
| CNN ONNX | non | 93,7 % | 72,7 % | 77,3 % | 7 | 47 ms |
| Tesseract 5 | non | 92,4 % | 37,3 % | 46,7 % | 14 | 113 ms |

Les temps varient d'environ 20 % d'une exécution à l'autre sur cette machine virtuelle.

Les colonnes et ce qu'elles montrent :

- **MRZ exacte** : les trois lignes sont identiques à la vérité terrain, après corrections. La détection de la carte réussit dans 81 % des cas, et c'est la première limite : 98 % en facile, 78 % en moyen, 68 % en difficile.
- **Faux positif** : une carte acceptée alors qu'elle contient une erreur. C'est le cas le plus grave pour un contrôle d'identité. Presque tous concernent le **nom**, qui n'a pas de somme de contrôle.
- **Apport du contrôle du texte imprimé** :
  - avec le CNN, les faux positifs passent de **7 à 1**, et les MRZ exactes de 72,7 % à 76,0 % (noms corrigés d'après le recto) ;
  - le faux positif restant de chaque moteur est une carte dont le nom imprimé n'a pas pu être lu non plus ;
  - le prix à payer : quelques refus de plus quand le texte imprimé est mal lu, et environ 25 à 60 ms par carte.
- **CNN contre SVM** :
  - le CNN est **2 à 3 fois plus rapide**, car toutes les cases d'une ligne passent dans le réseau en un seul lot ;
  - il obtient 98,05 % de précision sur des glyphes de validation inédits ;
  - pourtant, sur la chaîne complète, le SVM reste un peu plus précis. J'ai gardé le SVM par défaut et documenté cet écart plutôt que de le masquer.
- **Limite :** ces chiffres portent sur des cartes **synthétiques**, imprimées dans la police DejaVu Sans Mono. Ils ne disent rien des performances sur de vrais documents imprimés en OCR-B.

**Débit en traitement par lots** (`cardsense_bench --count 20 --moteur cnn --debit 1,2,4`, 60 photos, machine de 2 cœurs) :

| Threads | Images/s | Accélération |
|---|---|---|
| 1 | 10,6 | x1,00 |
| 2 | 20,3 | **x1,92** |
| 4 | 18,8 | x1,78 (plus de threads que de cœurs) |

**Optimisation mesurée :** Tesseract et OpenCV sont compilés avec OpenMP sous Ubuntu. Sur de petites images (une ligne de MRZ, un champ imprimé), les threads OpenMP coûtent plus qu'ils ne rapportent :
- un scan passe de **178 ms à 73 ms** avec `OMP_THREAD_LIMIT=1` ;
- en lot, on passe d'environ 5 à plus de 10 images/s sur 1 thread.

Cette variable n'est lue qu'au chargement de la bibliothèque, avant `main()`. Si elle n'est pas définie, les programmes se relancent donc une fois avec `OMP_THREAD_LIMIT=1`. Une valeur choisie par l'utilisateur est toujours respectée.

## Choix techniques

**Détection de la carte** (`src/detector.cpp`)
- Le détecteur cherche des contours de Canny sur **chaque canal couleur**. Un bandeau bleu foncé sur un bureau violet a la même luminosité que le fond, mais pas la même couleur.
- Il essaie aussi un seuillage d'Otsu sur la luminosité et sur la saturation.
- Il garde le meilleur quadrilatère convexe selon trois critères : la surface, le remplissage et l'écart au format ID-1 (rapport 1,586).
- **Contrainte ID-1** : si le quadrilatère est trop allongé, une bande de la carte a été perdue. Le détecteur prolonge alors les côtés, dans le sens où les bords prolongés existent dans l'image.

**Localisation de la MRZ** (`src/mrz_locator.cpp`)
- Un *black-hat* fait ressortir le texte, puis un gradient horizontal et des fermetures morphologiques fusionnent les caractères en lignes, puis en un bloc.
- Le bloc large collé à un bord est la MRZ. S'il est en haut, la carte est retournée.

**Lecture case par case** (`src/glyphs.cpp`)
- La MRZ est imprimée en chasse fixe. La grille (pas et décalage) est ajustée par **moindres carrés** sur le centre des composantes connexes.
- Chaque case est normalisée en un glyphe de 24 × 36 pixels, puis classée.
- Les deux classifieurs apprennent sur les **mêmes glyphes synthétiques**, rendus par le code C++ avec des déformations aléatoires : voisins collés, inclinaison, flou, épaisseur du trait, basse résolution, bruit, case décalée.
- **CNN** :
  - architecture : 3 × (convolution 3×3, ReLU, max-pooling), puis une couche dense de 128 neurones et 37 classes, soit 126 501 paramètres ;
  - entraîné avec JAX + Optax (`training/train_cnn.py`) ;
  - exporté à la main en ONNX opset 11 avec `onnx.helper`, puis exécuté en C++ par `cv::dnn`, par lots.
- **SVM** : descripteurs HOG et noyau RBF, entraîné au premier lancement en 5 s environ, puis mis en cache.

**Analyse ICAO 9303** (`src/mrz.cpp`, sans dépendance)
- Sommes de contrôle 7-3-1, formats TD1, TD2 et TD3, numéros de document longs, siècle des dates.
- **Corrections, de la plus sûre à la plus risquée :**
  - selon le type de chaque position : `O` → `0` dans une date ;
  - remplissage lu comme `K` ;
  - lettres parasites après la fin du nom ;
  - codes pays inconnus, vérifiés contre la liste ISO 3166 et les codes ICAO ;
  - un nom qui contient encore un chiffre rend le document invalide ;
  - enfin, substitution guidée par une somme de contrôle, **retenue seulement si elle est unique et si le contrôle global devient lui aussi valide**.

**Contrôle croisé avec la zone visuelle** (`src/visual_zone.cpp`)
- La position des champs imprimés est décrite par un modèle de carte en JSON (`assets/templates/`).
- La position de chaque champ est **ancrée sur la MRZ** qui vient d'être localisée. Un redressement imparfait, par exemple un bandeau perdu, décale toute la carte, alors que la MRZ, elle, est trouvée précisément.
- Chaque champ est relu avec Tesseract (français, pour les accents). Le canal rouge efface le filigrane « SPÉCIMEN ». Le programme retient la bande de texte la plus encrée, près de la position attendue.
- **Nom ou prénoms différents** : le document est invalide.
- **Un ou deux caractères différents** sur une lecture sûre : la MRZ est **corrigée** d'après le texte imprimé, sauf si l'écart porte sur I/L, que Tesseract confond en minuscules.
- **Numéro et dates différents** : l'écart est signalé, sans bloquer, car ces champs sont déjà protégés par la MRZ.

**Parallélisme** (`src/batch.cpp`)
- Tesseract et `cv::dnn::Net` ne sont pas partageables entre threads. Chaque travailleur (`std::jthread`) possède donc son propre lecteur, et les images sont distribuées par un compteur atomique.
- Le serveur REST garde une réserve de lecteurs (mutex + variable de condition).

## Utilisation

```bash
# Ubuntu 24.04
sudo apt install build-essential cmake ninja-build pkg-config libopencv-dev libtesseract-dev \
     libleptonica-dev tesseract-ocr-eng tesseract-ocr-fra libgtest-dev nlohmann-json3-dev libcpp-httplib-dev

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
OMP_THREAD_LIMIT=1 ctest --test-dir build

# Photos de cartes fictives (avec la vérité terrain en JSON)
./build/cardsense_synth --out dataset --count 12 --difficulty mixed

# Une photo ; --debug enregistre les images de chaque étape
./build/cardsense scan dataset/0001.jpg
./build/cardsense scan dataset/0001.jpg --moteur cnn --json --debug debug/

# Un dossier en parallèle (JSON Lines)
./build/cardsense lot dataset --threads 4 --sortie resultats.jsonl

# Service REST + page de démo sur http://localhost:8080
./build/cardsense_serveur --port 8080
curl -F image=@dataset/0001.jpg localhost:8080/api/scan

# Benchmarks
./build/cardsense_bench --count 50 --seed 42 --moteur svm
./build/cardsense_bench --count 20 --moteur cnn --debit 1,2,4
```

Codes de sortie de `cardsense scan` :
- `0` : carte valide ;
- `2` : MRZ lue mais non valide (somme de contrôle, code pays ou nom différent du recto) ;
- `1` : erreur.

**API REST** (`apps/cardsense_serveur.cpp`) :

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | page de démonstration (`web/index.html`) |
| GET | `/api/sante` | état du service |
| POST | `/api/scan[?images=1]` | photo (multipart `image`, ou corps `image/jpeg`) ; renvoie le résultat JSON |
| GET | `/api/exemple?niveau=facile\|moyen\|difficile` | photo d'une carte **fictive** générée à la volée |

Le service limite les photos à 10 Mo, les traite en mémoire et ne les enregistre jamais.

![Page de démonstration](docs/images/demo.png)

**Réentraîner le CNN :**

```bash
./build/cardsense glyphes training/train.bin --graine 1 --par-classe 400
./build/cardsense glyphes training/val.bin --graine 2 --par-classe 100
pip install jax optax onnx
python3 training/train_cnn.py training/train.bin training/val.bin assets/models/mrz_glyphes_cnn.onnx
```

**Docker :**

```bash
docker build -t cardsense .
docker run --rm -v "$PWD/dataset:/data" cardsense scan /data/0001.jpg --json
docker run --rm -p 8080:8080 --entrypoint cardsense_serveur cardsense
```

![Sortie de la ligne de commande](docs/images/cli.png)

## Organisation du code

```
include/cardsense/   mrz.hpp (ICAO 9303), vision.hpp (géométrie, détection, qualité, MRZ),
                     glyphs.hpp (CNN, SVM), visual_zone.hpp, scanner.hpp, batch.hpp, synth.hpp
src/                 implémentations, liste des codes pays
apps/                cardsense (CLI), cardsense_serveur (REST), cardsense_synth, cardsense_bench
training/            entraînement du CNN (JAX) et export ONNX
assets/              modèle ONNX, modèle de carte JSON, polices DejaVu (et leur licence)
web/                 page de démonstration (HTML/JS, sans dépendance)
tests/               51 tests GoogleTest : MRZ (spécimens ICAO), géométrie, CNN/SVM,
                     zone visuelle, lots parallèles, chaîne complète
```

**Qualité du code et CI :**
- compilation avec `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, avertissements traités comme des erreurs ;
- tests aussi exécutés sous **AddressSanitizer** et **UBSan** ;
- la CI GitHub Actions compile et teste, vérifie les sanitizers, la ligne de commande, le traitement par lots, le service REST et l'image Docker, puis publie le benchmark et le débit dans le résumé du job.

## Limites et pistes

- **Données réelles** : rien n'a été mesuré sur de vrais documents. Il faudrait un jeu de données réel, collecté avec consentement et anonymisé, ainsi qu'un modèle entraîné sur la police OCR-B.
- **CNN** : il est plus rapide mais, sur la chaîne complète, encore moins précis que le SVM, alors que sa précision sur des glyphes isolés est de 98 %. Pistes :
  - générer des glyphes plus proches des vraies cases découpées (bruit de segmentation, flou de mouvement) ;
  - essayer un ensemble CNN + SVM.
- **Détection** : la détection de la carte est le premier facteur d'échec. Elle bute sur les objets du fond collés à la carte et sur les fortes perspectives.
- **Zone visuelle** : sur les photos difficiles, Tesseract lit mal les champs imprimés. Cela provoque des refus, mais jamais d'acceptation à tort. Le modèle de carte est propre à un type de document.
- **Reflets** : la mesure actuelle ne distingue pas un reflet localisé d'une zone claire surexposée.

## Développement assisté par IA

Ce projet a été développé **avec l'aide d'un assistant IA (Claude, d'Anthropic)**, qui a produit une grande partie du code, des tests, du script d'entraînement et de cette documentation sous ma direction. J'ai relu le code, et je m'attache à comprendre et à pouvoir expliquer chaque choix : algorithmes de détection, architecture et export du CNN, contrôles ICAO, contrôle croisé, parallélisme et limites mesurées.

Tous les chiffres ci-dessus ont été produits par `cardsense_bench` dans l'environnement de développement. La CI les recalcule à chaque push.

## Licence

Code sous licence MIT (voir `LICENSE`). Polices DejaVu sous leur licence propre (`assets/LICENSE-DejaVu.txt`).

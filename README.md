# RoadSign - Détection et reconnaissance des panneaux

**Équipe : Zouhair Eouichak, Malak Bartal, Aymane Elyoussi**  
**Groupe : TP B - UIR - Année 2026-2027**

[Rapport technique](deliverables/RoadSign_Rapport_Technique.pdf) · [Soutenance](deliverables/RoadSign_Soutenance.pptx) · [Dossier de conception](deliverables/RoadSign_Dossier_de_Conception.pdf) · [Note de cadrage](deliverables/RoadSign_Note_de_Cadrage.pdf)

![Deux panneaux localisés et reconnus par RoadSign](output/robustness/annotated.png)

Édition TP B fondée sur [RoadSign TP A](https://github.com/cleora88/RoadSign-TP-A). Le code, les modèles et les mesures proviennent de ce projet. Les documents présentent une nouvelle lecture de ces résultats.

## Livrables

Le dossier `deliverables/` contient le rapport technique (10 pages), la note de cadrage (2 pages), le dossier de conception (4 pages) et la présentation PowerPoint (15 diapositives avec notes orales).

- `src/roadsign/`, `scripts/`, `tests/` : code, procédures et tests.
- `data/manifests/` : découpages sauvegardés et audit des annotations.
- `results/classification/` : cinq expériences de 30 époques, historiques et meilleurs poids.
- `results/detection/` : YOLOv8n et Faster R-CNN, entraînés pendant 40 époques chacun.
- `results/evaluation/` : choix sur validation, configuration gelée, résultats finaux, prédictions, métriques par classe et analyse des erreurs.
- `output/demo/` : image originale, image annotée et JSON du démonstrateur.
- `output/test_json/` : sortie métier pour chacune des 300 scènes de test GTSDB.
- `output/figures/` : courbes, matrices de confusion et exemples d’erreurs.

Les données complètes, environnements virtuels, caches et fichiers temporaires ne sont pas inclus. Deux images de démonstration sont fournies et les poids entraînés sont inclus.

## Résultats finaux

| Mesure | Configuration recommandée : YOLO + SignCNN |
|---|---:|
| Exactitude du classifieur | 0,9736 |
| F1 macro du classifieur | 0,9642 |
| AP50 de localisation | 0,9607 |
| AP50 de la chaîne à 43 types | 0,9440 |
| Précision / rappel métier | 0,9566 / 0,9169 |
| Latence moyenne après préchauffage | 11,28 ms/image |
| Débit local | 88,68 images/s |
| Poids combinés | 7,94 Mo |

Matériel : NVIDIA GeForce RTX 4070 Laptop GPU. Détails logiciels et matériels dans `environment.json` et `requirements-lock.txt`. Les mesures de vitesse excluent le disque et le chargement initial des modèles.

## Installation et démonstration

Depuis la racine du dossier, avec Python 3.14 et un GPU NVIDIA compatible CUDA :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --progress-bar on torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install --progress-bar on -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/demo.py --image output/demo/input.png --output output/demo_run
```

La démonstration utilise les poids livrés et l’image fournie, sans télécharger les datasets. Elle sauvegarde `input.png`, `annotated.png` et `result.json` dans le dossier de sortie. Le premier appel à froid est plus lent que le benchmark après préchauffage. La commande n’ouvre aucun serveur.

## Données et reproduction

Les URL officielles et les références sont dans `docs/data-sources.md` et `docs/archive-provenance.json`. Les noms et SHA-256 attendus des quatre archives figurent dans `docs/local-archive-inventory.json`.

Pour restaurer les données complètes puis reconstruire les figures et rapports à partir des résultats enregistrés :

```powershell
.\.venv\Scripts\python.exe -u scripts/run_all.py --archives "D:\Datasets\traffic-sign-archives"
```

Le test final et les choix de modèles sont gelés dans `results/evaluation/frozen.json`. La commande vérifie les empreintes et réutilise le rapport final existant sans nouvelle inférence sur le test. Les scripts d’entraînement et leurs paramètres sont fournis pour reproduire séparément les expériences dans une nouvelle copie de travail. Ne pas régler les modèles ou les seuils à partir du test officiel.

## Protocole et limites

Graine 2026; validation dérivée uniquement du train officiel. GTSRB est séparé par piste; GTSDB par groupes de scènes. Les groupes et doublons exacts sont disjoints. La similarité des scènes reste heuristique. Une seule graine a été mesurée et la reproduction CUDA n’est pas garantie bit à bit.

La validation GTSDB couvre 30 types et le test en couvre 38 sur 43 possibles. COCO AP moyenne les classes avec vérité terrain; les métriques fixes comptent toutes les fausses prédictions. Le test ne contient qu’une scène sombre. ENF4 est complété par cinq conditions contrôlées en validation. Le flou réduit le rappel de 89,7 % à 65,8 %. Les scores ne sont pas calibrés et aucune carte embarquée ou nouvelle caméra n’a été évaluée. Les limites sont détaillées dans le rapport.

## Démonstration et robustesse

Depuis la racine avec l’environnement installé, lancer la scène à deux panneaux.

```powershell
.\.venv\Scripts\python.exe scripts/demo.py --image output/robustness/input.png --output output/meeting
```

Lire output/meeting/annotated.png et output/meeting/result.json. Les classes attendues sont 13 et 40.

Après restauration des données GTSDB, exécuter avec le même interpréteur `scripts/robustness.py`. Le fichier results/evaluation/robustness_validation.json contient les prédictions par scène dans l’ordre de files et les métriques agrégées. Chaque transformation PIL part de l’original. Le test officiel reste réservé.

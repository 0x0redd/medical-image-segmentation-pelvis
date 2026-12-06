# Revue de littérature : segmentation automatique du bassin et détection des fractures pelviennes

Dec 4, 2026 · @othmane ferrah

## Résumé

En CT, la segmentation anatomique du bassin (os iliaques, sacrum) est pratiquement résolue : les modèles nnU-Net atteignent un Dice d'environ 0,98 à 0,99. Le vrai défi actuel est la **segmentation des fragments de fracture** (meilleur IoU de 0,93 en CT et 0,77 en radiographie au challenge PENGWIN 2024) et la **détection/classification** des fractures, surtout sur radiographie (AUC poolée de 0,94 dans une méta-analyse de 2026).

- **Périmètre** : segmentation automatique du bassin (CT, radiographie, un peu d'IRM) et identification des fractures pelviennes (détection, localisation, classification AO/OTA ou Tile, segmentation des fragments).
- **Période** : priorité aux travaux 2022-2026, avec les références fondatrices plus anciennes quand elles servent de base (CTPelvic1K, U-Net, nnU-Net).
- **Sources** : l'article fourni, la base Consensus (Semantic Scholar, OpenAlex, PubMed) et des recherches web. Chaque article cité a un lien vers sa fiche ou sa publication.
- **Tendance de fond** : on passe de pipelines « segmentation puis analyse » entraînés sur un seul centre à des modèles en cascade basés sur nnU-Net, des modèles de fondation (TotalSegmentator, SAM, nnInteractive) et des approches interactives pour les fragments ambigus.

## Article de départ : Liu et al. (2025), Frontiers in Medicine

[Automatic pelvic fracture segmentation: a deep learning approach and benchmark dataset](https://doi.org/10.3389/fmed.2025.1511487) (Liu, Yibulayimu, Zhu et al., Front. Med. 12:1511487, avril 2025) atteint un Dice moyen de 0,986 et une ASSD de 0,234 mm pour segmenter les fragments osseux du bassin fracturé en CT. C'est la version étendue de leur article MICCAI 2023.

- **Pipeline en 3 étapes** : (1) un nnU-Net 3D en cascade (basse puis pleine résolution) extrait os iliaque gauche, os iliaque droit et sacrum ; (2) un U-Net 3D (backbone nnU-Net) sépare dans chaque os le fragment principal et les fragments mineurs ; (3) une analyse en composantes connexes (CCA) isole les fragments mineurs et supprime ceux de moins de 1 cm³.
- **Distance-weighted loss** : une *fracture distance map* (FDM) calculée autour de la *contact fracture surface* (CFS, zone où les fragments se touchent ou se compriment) pondère les pertes Dice et cross-entropy, pour forcer l'attention sur la surface de fracture.
- **Entraînement** : *deep supervision* multi-échelle (pondération FDM plus forte dans les couches superficielles) et *smooth transition* (on passe progressivement d'une perte uniforme à la perte pondérée).
- **Données** : pré-entraînement sur CTPelvic1K (plus de 1 000 CT, majoritairement sans fracture), puis ajustement sur **PENGWIN**, 150 CT fracturés de 6 centres chinois et 7 scanners, 120 en entraînement et 30 en test. Annotations sur 3D Slicer, accord inter-annotateurs IoU 0,984.
- **Métriques** : DSC, ASSD, HD95 (moyenne et médiane) et un **Local Dice (LDSC)** dans un rayon de 10 mm autour de la CFS.
- **Comparaisons** : surpasse le *max-flow* (graph cut, utilisé dans des logiciels commerciaux) et une méthode transformer. Le max-flow ne donne qu'un DSC d'environ 0,27 sur les fragments mineurs de l'os iliaque.
- **Limites citées par les auteurs** : au plus 3 labels par os (fond, principal, mineurs), donc les petits fragments non séparés échappent à la CCA ; pas de validation externe ; fractures incomplètes mais déformées mal délimitées.
- **Code et données** : [github.com/YzzLiu/FracSegNet](https://github.com/YzzLiu/FracSegNet).

La section « Related work » de l'article donne aussi une bonne grille de lecture : méthodes classiques (seuillage, croissance de région, watershed, *sheetness*, graph cut / max-flow), méthodes par atlas ou recalage, puis deep learning.

## Familles de méthodes de segmentation du bassin

Les CNN de type U-Net, en particulier nnU-Net en cascade, dominent la segmentation du bassin en CT. Les transformers et les modèles de fondation apportent surtout de la généralisation et de l'interactivité, pas encore un gain net de précision.

### 1. Méthodes classiques (avant \~2018)

- **Seuillage, croissance de région, watershed, filtres de *sheetness*** : rapides mais sensibles à la faible densité de l'os trabéculaire, qui crée des trous dans les masques ([Liu et al., 2025](https://doi.org/10.3389/fmed.2025.1511487)).
- **Graph cut / max-flow** : encore utilisés dans des logiciels commerciaux pour séparer les fragments, mais semi-automatiques et peu fiables quand les fragments sont comprimés.
- **Atlas, recalage et modèles statistiques de forme** : efficaces sur un bassin sain, mais le recalage échoue en présence de fractures. Le *level set* revient aujourd'hui en hybride avec le deep learning, par exemple [GUMP-Net](https://consensus.app/papers/details/w:91b4fbda-2938-41d5-8c43-c507cf9b7274/?utm_source=claude_desktop) (Wang et al., 2026, contour actif géodésique + réseau).

### 2. CNN, U-Net et nnU-Net (référence actuelle)

- **U-Net 2D/3D, V-Net, U-Net++, Attention U-Net** : base de la plupart des travaux. [Krawczyk et al. (2021)](https://consensus.app/papers/details/w:d6a0eeff-9f67-4573-84e9-c0483476f80f/?utm_source=claude_desktop) comparent FCN, PSPNet, U-Net et SegNet sur CT pelvien.
- **nnU-Net** ([Isensee et al., 2021, Nature Methods](https://doi.org/10.1038/s41592-020-01008-z)) : framework auto-configuré, devenu la ligne de base à battre. Il sert dans CTPelvic1K, TotalSegmentator, chez Liu et al. 2025 et chez le vainqueur de PENGWIN.
- **CTPelvic1K** ([Liu P. et al., 2021](https://consensus.app/papers/details/w:f6a18ff6-b0c2-4505-9178-ead48d5fce84/?utm_source=claude_desktop)) : réseau multi-classe (lombaires, sacrum, os iliaques G/D) avec post-traitement par *signed distance function*, Dice 0,987 sur volumes sans métal.
- **Variantes récentes** : [HGSF-Net](https://consensus.app/papers/details/w:89c0cefe-a28e-4de1-8f9f-4b354a3b5374/?utm_source=claude_desktop) (Qin et al., 2026, contexte 2.5D sur 5 coupes), [Li et al. (2025)](https://consensus.app/papers/details/w:f40029bb-b43c-4a0f-ac80-cadfc309d53f/?utm_source=claude_desktop) (fusion multi-échelle + attention linéaire, CTSpine1K et CTPelvic1K), [Bonnet](https://consensus.app/papers/details/w:f3a8a55e-4974-411b-b227-cde525231719/?utm_source=claude_desktop) (Zhu et al., 2026, U-Net creux, 2,69 s par scan, environ 25 fois plus rapide que nnU-Net).

### 3. Transformers et hybrides CNN-transformer

- **Architectures génériques** : [TransUNet](https://consensus.app/papers/details/w:ceb1eb93-a0c3-46ee-8f73-cdfeb45f7c4d/?utm_source=claude_desktop), [UNETR](https://consensus.app/papers/details/w:5c033c49-8478-4f2a-8192-a09f35ee46f0/?utm_source=claude_desktop), [UNETR++](https://consensus.app/papers/details/w:99985b49-9c6d-4b54-8283-4646966af5c3/?utm_source=claude_desktop), [Swin-Unet](https://consensus.app/papers/details/w:89f8f402-a00d-4eba-bbaa-892ceb91254a/?utm_source=claude_desktop). Liu et al. 2025 citent aussi Swin-UNETR, MedNeXt, STU-Net et U-Mamba.
- **Sur le bassin, les résultats sont mitigés** : sur PENGWIN, [Nesheli et al. (2025)](https://consensus.app/papers/details/w:f6533585-305a-46d2-8ee3-c08b8431c4f3/?utm_source=claude_desktop) trouvent U-Net-ResNet50 en 2D meilleur (Dice 0,991) qu'UNETR (sensibilité 0,73). Sur CTPelvic1K, [Tongtao et al. (2026)](https://consensus.app/papers/details/w:297bdb7a-c140-4d34-9d08-f6a4f78d1c00/?utm_source=claude_desktop) obtiennent Dice 0,948 pour U-Net contre 0,817 pour TransUNet.
- **Cas favorables** : en radiographie, [Lee et al. (2024)](https://consensus.app/papers/details/w:7a101d83-d526-4667-94da-e8dbf1a7de48/?utm_source=claude_desktop) trouvent Swin U-Net meilleur qu'Attention U-Net et U-Net (Dice 0,963, 940 patients). [GloLoAtt-Unet](https://consensus.app/papers/details/w:91da14f9-7a36-45a7-b050-294960434bfc/?utm_source=claude_desktop) (Xu et al., 2026) dépasse TransUNet et Swin-UNETR sur CTPelvic.

### 4. Modèles de fondation et segmentation interactive

- **TotalSegmentator** ([Wasserthal et al., 2023, Radiology: AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/)) : nnU-Net entraîné sur 1 204 CT, 104 structures dont 59 os, Dice global 0,943. Il sert souvent d'extracteur prêt à l'emploi, par exemple pour la sous-segmentation du bassin en 81 régions de [Rashed et al. (2026)](https://consensus.app/papers/details/w:e2124e92-b7f8-41fc-b80c-2946f7839e71/?utm_source=claude_desktop).
- **SAM et dérivés** : en zero-shot, SAM marche mieux avec une boîte qu'avec des points ([Mazurowski et al., 2023](https://consensus.app/papers/details/w:a2713c74-90ad-4962-a22b-ff7309f359b8/?utm_source=claude_desktop)). Pour l'os en CT, SAM et SAM2 donnent leurs meilleurs résultats avec une boîte plus le point central de chaque composante ([Magg et al., MIDL 2026](https://consensus.app/papers/details/w:8bbe4fbd-5511-406e-9da4-d11befcd1495/?utm_source=claude_desktop)). [Medical SAM3](https://consensus.app/papers/details/w:285bbb57-d83c-4c34-9372-0a9d0e054860/?utm_source=claude_desktop) (Jiang et al., 2026) montre qu'il faut un fine-tuning complet sur données médicales.
- **nnInteractive** ([Isensee et al., 2025](https://arxiv.org/abs/2503.08373), [poids](https://huggingface.co/MIC-DKFZ/nnInteractive), [code](https://github.com/MIC-DKFZ/nnInteractive)) : segmentation 3D par clics, boîtes, gribouillis ou lasso, sur la même base que TotalSegmentator / nnU-Net, intégrée à Napari et MITK. Meilleur candidat pour montrer ce que l'interaction apporte sur les fragments que FracSegNet rate (ex. cas 002 : un clic par fragment). Direction recommandée par PENGWIN ; PENGWIN 2026 ajoute une tâche interactive.
- **VISTA3D** ([He et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/He_VISTA3D_A_Unified_Segmentation_Foundation_Model_For_3D_Medical_Imaging_CVPR_2025_paper.html), [code](https://github.com/Project-MONAI/VISTA)) : modèle de fondation 3D MONAI / NVIDIA (mode automatique ~127 classes + mode par clics 3D). Couvre le choix « MONAI, modèles de fondation » du brief. Entraîné en partie sur les classes TotalSegmentator ; la liste MONAI inclut *left hip* (95), *right hip* (96) et *sacrum* (97).
- **Adaptation de domaine** : [ReGA](https://consensus.app/papers/details/w:48557e78-1860-4b60-bcf7-fafdc9b67381/?utm_source=claude_desktop) (Ren et al., 2026) adapte au moment du test un modèle de segmentation du bassin à un nouvel hôpital, sans les données source.

## Détection et identification des fractures pelviennes

La littérature se divise en trois tâches : détecter une fracture (oui/non, souvent sur radiographie), la localiser et la classer (AO/OTA, Tile), et segmenter les fragments pour planifier la chirurgie (CT). Les deux premières sont matures sur radiographie ; la troisième est récente et portée par PENGWIN.

### 1. Détection et classification sur radiographie du bassin (PXR)

- **Méta-analyse 2026** : [Wang et al.](https://consensus.app/papers/details/w:d2b451e6-3593-4fb6-bc6e-bd360264d918/?utm_source=claude_desktop) (14 études, 31 166 radiographies) trouvent une AUC poolée de 0,94, une sensibilité de 0,90 et une spécificité de 0,93, avec une forte hétérogénéité. L'IA est comparable ou légèrement meilleure que les cliniciens dans 3 études.
- **Modèles de référence** : [PelviXNet](https://consensus.app/papers/details/w:39011d00-0ceb-4ab1-b9e0-8b5940cf2c5b/?utm_source=claude_desktop) (Cheng et al., 2021, Nature Communications), entraîné avec des annotations par points (supervision faible) sur 5 204 PXR, AUROC 0,973 sur 1 888 PXR.
- **Symétrie gauche/droite** : le réseau siamois [Anatomy-Aware Siamese Network](https://consensus.app/papers/details/w:8fe8b972-4dd4-43c5-8f67-9cf70d30e7a9/?utm_source=claude_desktop) (Chen et al., 2020) exploite l'asymétrie causée par la fracture, AUC 0,977 sur 2 359 PXR.
- **Segmentation au service de la détection** : [PelFANet](https://consensus.app/papers/details/w:0057064d-2692-42d6-b22b-ac4549e71eb7/?utm_source=claude_desktop) (Bhuiyan et al., 2026) fusionne la radiographie et l'os segmenté (AUC 0,93 fractures visibles, 0,87 invisibles). [Bhuiyan et al. (2026, Sci Rep)](https://consensus.app/papers/details/w:f0970a8a-cd02-43e1-94ba-7c1488715e92/?utm_source=claude_desktop) montrent qu'isoler 9 os améliore la détection (AUROC 0,82-0,84).
- **Données synthétiques** : [Rahman et al. (2024)](https://consensus.app/papers/details/w:9a905bf1-fadb-4e92-97c9-960140e892a4/?utm_source=claude_desktop) pré-entraînent sur des radiographies simulées depuis le CT (DRR) au lieu d'ImageNet : AUROC 0,93 contre 0,89 pour les fractures visibles, 0,80 contre 0,73 pour les invisibles.
- **Classification** : [Lee S.H. et al. (2024)](https://consensus.app/papers/details/w:cefa275b-e2da-4569-b9ee-be20e7b7209d/?utm_source=claude_desktop) classent selon AO/OTA (types A/B/C) avec une exactitude de 0,69 à 0,88. [Ye et al. (2023)](https://consensus.app/papers/details/w:5eb85ed3-7da8-4f5a-a3ef-8dba556447ea/?utm_source=claude_desktop) détectent les fractures de l'acétabulum (DenseNet) avec une sensibilité de 0,93 contre 0,75 pour les cliniciens. [Kassem et al. (2023)](https://consensus.app/papers/details/w:9f92a366-b350-4e45-b523-6a9b630d1d56/?utm_source=claude_desktop) ajoutent l'explicabilité.
- **Hanche (col fémoral)**, très étudiée sur les mêmes radiographies : [Cheng et al. (2019)](https://consensus.app/papers/details/w:4e8af907-1402-4437-bccd-c6f71ab3dcff/?utm_source=claude_desktop), [Krogue et al. (2020)](https://consensus.app/papers/details/w:e4436527-9a51-4caf-be2c-0481ea9605fb/?utm_source=claude_desktop), [Yılmaz et al. (2025)](https://consensus.app/papers/details/w:dde321e6-3aad-416d-8d72-a05eb2aa25e3/?utm_source=claude_desktop) (YOLOv5 + classifieurs, 94,7 à 97,7 % contre 84,5 % pour 35 cliniciens).

### 2. Détection, localisation et gradation en CT

- **Détection 2D sur reformats** : [Ukai et al. (2021)](https://consensus.app/papers/details/w:676546e4-53ea-49eb-8ea2-209613328333/?utm_source=claude_desktop) font tourner plusieurs YOLOv3 en parallèle sur des coupes d'orientations différentes, AUC 0,824. [Inoue et al. (2022)](https://consensus.app/papers/details/w:22d9a347-151d-4e89-bd3d-e1027c7f490c/?utm_source=claude_desktop) dépistent bassin, côtes et rachis sur CT corps entier (sensibilité 0,79).
- **Symétrie en 3D** : [Zeng et al. (2023, IEEE TMI)](https://consensus.app/papers/details/w:b08b0e33-ee4e-4dde-9e50-f90d288ebe01/?utm_source=claude_desktop), apprentissage contrastif siamois en 2 étapes avec attention structurelle, exactitude 0,92 et sensibilité 0,93 sur 103 CT de CTPelvic1K.
- **Gradation Tile AO/OTA** : [Dreizin et al. (2021)](https://consensus.app/papers/details/w:f3a7fd27-ba7b-481b-ae9a-007906e304e3/?utm_source=claude_desktop) (réseau triplanaire ResNeXt-50, 373 CT, exactitude 85 % pour l'instabilité translationnelle). [Chen H. et al. (2024, IEEE TMI)](https://consensus.app/papers/details/w:6f688f56-f87b-4adc-b803-50a2d872d39d/?utm_source=claude_desktop) combinent Faster R-CNN et un modèle causal bayésien pour un score interprétable.

### 3. Segmentation des fragments (identification fine pour la chirurgie)

- **FracSegNet** : [Liu et al. (MICCAI 2023)](https://consensus.app/papers/details/w:56a18677-ed02-4c5e-ad00-fa2f7f26faee/?utm_source=claude_desktop) puis [Liu et al. (2025, Front. Med.)](https://doi.org/10.3389/fmed.2025.1511487), voir plus haut. Intégré dans un pipeline complet de planification de réduction ([Liu et al., 2025, Medical Image Analysis](https://consensus.app/papers/details/w:25195eb5-bc05-48e3-9dc7-abfb4d185833/?utm_source=claude_desktop), erreur de réduction 3,3 mm).
- **PENGWIN 2024** ([Sang et al., IEEE TMI 2026](https://arxiv.org/abs/2504.02382)) : le vainqueur CT (MIC-DKFZ) utilise deux nnU-Net et une représentation « bordure-cœur » des fragments (IoU fragments 0,930). En radiographie, le meilleur IoU est 0,774, jugé insuffisant pour décider en peropératoire.
- **Autres approches** : [Zhou et al. (EMBC 2024)](https://consensus.app/papers/details/w:bbfe9c51-9102-4e02-803d-50964db605bb/?utm_source=claude_desktop), attention multi-échelle et supervision de surface (Dice 0,934). [FracSegmentator](https://consensus.app/papers/details/w:5857c1b0-6d4e-4dd8-9d94-cb0864ab27b0/?utm_source=claude_desktop) (Liu et al., AAAI 2026), segmentation d'instances par apprentissage contrastif guidé par des a priori traumatiques, testée sur 4 jeux de données. [Liu D. et al. (2025)](https://consensus.app/papers/details/w:ee24c804-90c2-4bd5-b802-068eedf444f3/?utm_source=claude_desktop), segmentation catégorie puis fragment en radiographie (IoU 0,78).

## Jeux de données publics

Pour la segmentation du bassin, CTPelvic1K et TotalSegmentator sont les bases d'entraînement ; pour les fractures, PENGWIN est le seul benchmark public de fragments annotés, et sa version 2026 passe à 500 CT.

| Jeu de données | Modalité | Taille | Annotations | Usage typique |
| --- | --- | --- | --- | --- |
| [PENGWIN 2026](https://consensus.app/papers/details/w:07621b5e-b1cb-45cc-864d-0b5e3d0c1412/?utm_source=claude_desktop) | CT | 500 cas (340 entraînement, 160 test) | Fragments par os : sacrum, os iliaques, fémur ; clics pour la tâche interactive | Fractures péri-pelviennes, segmentation automatique et interactive, planification de réduction |
| [PENGWIN 2024](https://pengwin.grand-challenge.org) | CT + radiographies simulées | 150 CT (6 centres) + 48 600 radiographies DeepDRR | Sacrum, os iliaques G/D et jusqu'à 30 labels de fragments | Benchmark de segmentation des fragments ([résumé](https://arxiv.org/abs/2504.02382)) |
| [CTPelvic1K](https://consensus.app/papers/details/w:f6a18ff6-b0c2-4505-9178-ead48d5fce84/?utm_source=claude_desktop) | CT | 1 184 volumes, plusieurs sources | Lombaires, sacrum, os iliaques G/D | Pré-entraînement anatomique ; un sous-ensemble contient des fractures (utilisé par Zeng et al. 2023 sur 103 CT) |
| [TotalSegmentator](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/) | CT | 1 204 examens | 104 structures dont 59 os | Modèle et données prêts à l'emploi, extraction de la hanche et du sacrum |
| PXR150 (cité par [Bhuiyan et al., 2026](https://consensus.app/papers/details/w:f0970a8a-cd02-43e1-94ba-7c1488715e92/?utm_source=claude_desktop)) | Radiographie | 150 radiographies | Os du bassin segmentés | Segmentation multi-os en radiographie |

Les grands jeux de radiographies pour la détection (PelviXNet, AMERI, Gachon) sont privés, ce qui limite la comparaison directe entre études.

## Métriques d'évaluation par approche

Chaque approche a ses métriques : recouvrement et distance aux contours pour la segmentation, AUC et sensibilité/spécificité pour la détection, exactitude et F1 pour la classification. Les métriques cliniques et statistiques (comparaison aux lecteurs, intervalles de confiance) s'ajoutent partout. Notation : TP, FP, FN, TN = vrais/faux positifs/négatifs ; A = prédiction, B = vérité terrain.

### 1. Segmentation anatomique du bassin (os iliaques, sacrum, lombaires)

| Métrique | Définition (formule) | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| Dice (DSC) | 2·vol(A∩B) / (vol(A)+vol(B)) = 2TP / (2TP+FP+FN) | 0 à 1, plus haut = mieux | CTPelvic1K, TotalSegmentator, Liu 2025, Nesheli 2025, Lee 2024, Tongtao 2026, GloLoAtt-Unet, Bonnet |
| IoU (Jaccard) | vol(A∩B) / vol(A∪B) = TP / (TP+FP+FN) | 0 à 1 | Nesheli 2025, Tongtao 2026, PENGWIN (IoU-A) |
| mIoU | Moyenne des IoU sur les classes | 0 à 1 | HGSF-Net 2026, Krawczyk 2021 |
| Distance de Hausdorff (HD) | Pire distance entre les surfaces de A et B | mm | CTPelvic1K (post-traitement SDF : HD réduit de 15,1 %), Li 2025 |
| HD95 | 95e percentile de la distance de Hausdorff, moins sensible aux points aberrants | mm (CT), pixels (radio) | Liu 2025, PENGWIN, GloLoAtt-Unet, Zhou 2024 |
| ASSD / ASD | Distance moyenne symétrique entre les surfaces | mm | Liu 2025, PENGWIN, GloLoAtt-Unet, Zhou 2024 |
| Exactitude, sensibilité, spécificité (par voxel ou pixel) | (TP+TN)/total ; TP/(TP+FN) ; TN/(TN+FP) | 0 à 1 | Nesheli 2025 (UNETR : spécificité 0,993, sensibilité 0,73), Lee 2024 |
| Différence de volume | Écart relatif entre volumes prédit et réel | % | Rashed 2026 |
| Accord de surface sous un seuil | % de surface à moins de 2 mm ou 5 mm | % | Rashed 2026 (90 % à 2 mm, 99,9 % à 5 mm) |
| Erreur sur repères anatomiques | Distance entre repère prédit et repère expert | mm | Rashed 2026 (médiane 5,37 mm) |
| Taux de correction manuelle | Part des segments à corriger par un expert | % | Rashed 2026 (93,8 % acceptés sans correction) |
| Temps d'inférence | Temps de calcul par scan | s ou min | Bonnet (2,69 s), Nesheli 2025 (< 1 min), PENGWIN |

### 2. Segmentation des fragments de fracture

Mêmes métriques que la segmentation anatomique, mais calculées **par fragment** et **près de la fracture**, car un Dice global élevé peut cacher une surface de fracture fausse.

| Métrique | Définition | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| IoU-F / IoU-A | IoU par fragment (F) et par structure anatomique (A) | 0 à 1 | PENGWIN 2024 (meilleur IoU-F : 0,930 CT, 0,774 radio) |
| HD95-F, ASSD-F | Distances calculées sur chaque fragment | mm ou pixels | PENGWIN 2024 |
| Dice par catégorie de fragment | Dice séparé pour fragment principal et mineurs, par os | 0 à 1 | Liu 2025 (fragments mineurs de l'os iliaque : 0,27 avec max-flow) |
| Local Dice (LDSC) | Dice limité à un rayon de 10 mm autour de la surface de contact de fracture | 0 à 1 | Liu 2023 (93,8 %), Liu 2025 MedIA (0,940) |
| HD95 médian | Médiane plutôt que moyenne, pour limiter l'effet des échecs | mm | Liu 2025 |
| Gestion des labels manquants | Si un fragment manque : HD95 = diamètre, ASSD = rayon de la sphère englobante | mm | Liu 2025 |
| Accord inter-annotateurs | IoU et Adjusted Rand Index (ARI) entre annotateurs, sert de plafond | 0 à 1 | Liu 2025 (IoU 0,984, ARI 0,993), PENGWIN (IoU-F 0,985) |
| Erreur de réduction (tâche aval) | Erreur cible, de rotation et de translation après planification | mm, degrés | Liu 2025 MedIA (3,27 mm ; 3,48° ; 2,77 mm) |
| Classement de challenge | Moyenne des rangs sur chaque métrique, temps de calcul en départage ; stabilité par bootstrap (tau de Kendall) | rang, 0 à 1 | PENGWIN 2024 (tau 0,916 CT) |

### 3. Détection de fracture (présence oui/non, image ou patient)

| Métrique | Définition | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| AUC / AUROC | Aire sous la courbe ROC (sensibilité contre 1 − spécificité, tous seuils) | 0,5 à 1 | PelviXNet (0,973), Chen 2020 (0,977), Rahman 2024, PelFANet, Ukai 2021, Bhuiyan 2026 |
| AUPRC | Aire sous la courbe précision-rappel, utile si les fractures sont rares | 0 à 1 | PelviXNet (0,963) |
| Sensibilité (rappel) | TP / (TP+FN) : fractures trouvées | 0 à 1 | Presque toutes les études, méta-analyse Wang 2026 (0,90 poolée) |
| Spécificité | TN / (TN+FP) : normaux bien classés | 0 à 1 | PelviXNet, Ye 2023, Wang 2026 (0,93 poolée) |
| Exactitude (accuracy) | (TP+TN) / total | 0 à 1 | Zeng 2023 (0,92), Yılmaz 2025, PelFANet, Wang 2026 |
| Précision (VPP) | TP / (TP+FP) | 0 à 1 | Ukai 2021 (0,907), Inoue 2022 |
| F1-score | 2·précision·rappel / (précision+rappel) | 0 à 1 | Inoue 2022 (0,711), Lee S.H. 2024 |
| Taux de faux positifs sur sujets sains | % de scans sans fracture faussement signalés | % | Ukai 2021 (4 sur 112) |
| Résultats séparés visibles / invisibles | AUC calculée sur fractures visibles et occultes à part | 0 à 1 | Rahman 2024, PelFANet |
| Cartes d'activation (Grad-CAM) | Évaluation qualitative : le modèle regarde-t-il la fracture ? | qualitatif | Bhuiyan 2026, Kassem 2023 |

### 4. Localisation de fracture (détection d'objets, boîtes)

| Métrique | Définition | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| Précision, rappel, F1 par boîte | Une détection compte si son IoU avec la boîte vraie dépasse un seuil | 0 à 1 | Ukai 2021, Inoue 2022, Yılmaz 2025 (YOLOv5) |
| Exactitude de localisation | % de fractures localisées dans la bonne région | 0 à 1 | Zeng 2023 |
| mAP, FROC (standards du domaine) | Précision moyenne sur les seuils ; sensibilité selon le nombre de faux positifs par image | 0 à 1 | Standards en détection d'objets, non rapportés dans les articles cités ici |

### 5. Classification et gradation (AO/OTA, Tile, types de fractures)

| Métrique | Définition | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| Exactitude par classe et globale | Bonnes prédictions / total, par type A/B/C | 0 à 1 | Lee S.H. 2024 (0,69 à 0,88), Dreizin 2021 (85 % et 74 %) |
| F1 par classe, macro-moyenne | F1 calculé par classe puis moyenné, robuste au déséquilibre | 0 à 1 | Lee S.H. 2024 (F1 0,47 à 0,80) |
| AUC par sous-type | Une courbe ROC par type de fracture | 0,5 à 1 | Ye 2023 (types A, B, C de l'acétabulum) |
| MCC (corrélation de Matthews) | Corrélation entre prédiction et vérité, tient compte des 4 cases de la matrice de confusion | −1 à 1 | Dreizin 2021 |
| Matrice de confusion | Tableau prédiction × vérité par classe | effectifs | Dreizin 2021, Lee S.H. 2024 |
| Association aux résultats cliniques | Lien entre grade prédit et transfusion, embolisation, mortalité (test exact de Fisher) | p-valeur | Dreizin 2021 |
| AUC de pronostic | Prédiction d'instabilité hémodynamique ou de mortalité | 0,5 à 1 | Wang 2026 (0,92 et 0,90) |

### 6. Modèles de fondation et segmentation interactive

| Métrique | Définition | Plage / unité | Utilisée par |
| --- | --- | --- | --- |
| Dice ou IoU selon le type de prompt | Performance avec boîte, points, ou boîte + point central | 0 à 1 | Mazurowski 2023, Magg 2026 |
| Courbe performance / nombre de clics | Dice ou IoU après 1, 2, … N interactions | 0 à 1 | Mazurowski 2023, nnInteractive 2025 |
| Performance zero-shot contre fine-tuné | Écart entre modèle sans entraînement spécifique et modèle adapté | points de Dice | Medical SAM3 2026 |
| Performance entre centres | Dice avant et après adaptation à un nouvel hôpital | 0 à 1 | ReGA 2026, Bonnet (test sans réglage sur CTPelvic1K) |

### 7. Évaluation clinique et statistique (toutes approches)

| Métrique | Définition | Utilisée par |
| --- | --- | --- |
| Comparaison avec des lecteurs humains | Même jeu de test lu par l'IA et par des radiologues ou chirurgiens | Yılmaz 2025 (35 cliniciens), Ye 2023 (10), Dreizin 2021, PelviXNet |
| Gain avec assistance IA | Sensibilité et temps de lecture des médecins avec et sans IA | Inoue 2022 |
| Temps de segmentation | Durée manuelle contre assistée | Zhang 2023 (94 min → 18 min) |
| Intervalles de confiance à 95 % | Incertitude sur chaque métrique | PelviXNet, Bhuiyan 2026, Wang 2026 |
| Tests statistiques | t-test, test exact de Fisher, p < 0,05 | Liu 2025, Dreizin 2021, Yılmaz 2025 |
| Validation croisée 5 plis, validation externe | Robustesse des résultats | Liu 2025, Nesheli 2025, Lee 2024, Ye 2023 (externe) |
| Méta-analyse | Estimations poolées (effets aléatoires) et hétérogénéité I² | Wang 2026 (I² > 90 %) |

**À retenir pour ton projet** : en segmentation de fragments, rapporte au minimum Dice, IoU, HD95 et ASSD (globaux et par fragment), plus le Local Dice autour de la fracture, et compare-les à l'accord inter-annotateurs. En détection, rapporte AUC, sensibilité, spécificité et F1 avec leurs intervalles de confiance.

## Tableau comparatif des méthodes

Pour un projet de recherche aujourd'hui, la base la plus sûre est un nnU-Net en cascade (anatomie puis fragments) avec une perte qui cible la surface de fracture, complété par un outil interactif pour corriger les cas ambigus. Les chiffres viennent de jeux de données différents et ne se comparent pas directement d'une ligne à l'autre.

| Famille | Exemples | Tâche et modalité | Résultat rapporté | Points forts | Limites |
| --- | --- | --- | --- | --- | --- |
| Classique (seuillage, région, watershed) | Revue dans [Liu et al. 2025](https://doi.org/10.3389/fmed.2025.1511487) | Os, CT | Non comparable | Rapide, sans données d'entraînement | Trous dans l'os trabéculaire, réglages manuels |
| Graph cut / max-flow | Max-flow (Yuan, Wang) | Fragments, CT | DSC 0,27 sur fragments mineurs de l'os iliaque (dans Liu et al. 2025) | Utilisé dans des logiciels commerciaux | Semi-automatique, échoue sur fragments comprimés |
| Atlas, modèle de forme, level set | [GUMP-Net](https://consensus.app/papers/details/w:91b4fbda-2938-41d5-8c43-c507cf9b7274/?utm_source=claude_desktop) (hybride) | Os, CT | Meilleur que l'état de l'art avec peu de données (préprint) | Interprétable, a priori de forme | Le recalage casse en cas de fracture |
| CNN / nnU-Net | [CTPelvic1K](https://consensus.app/papers/details/w:f6a18ff6-b0c2-4505-9178-ead48d5fce84/?utm_source=claude_desktop), [TotalSegmentator](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/) | Os, CT | Dice 0,987 (CTPelvic1K) ; 0,943 sur 104 structures | Robuste, auto-configuré, code ouvert | Coût de calcul 3D, baisse entre centres |
| nnU-Net en cascade + perte ciblée | [FracSegNet](https://doi.org/10.3389/fmed.2025.1511487), vainqueur [PENGWIN](https://arxiv.org/abs/2504.02382) | Fragments, CT | DSC 0,986 ; IoU fragments 0,930 | État de l'art fragments | 3 labels par os, pas de validation externe |
| Transformers / hybrides | [UNETR](https://consensus.app/papers/details/w:5c033c49-8478-4f2a-8192-a09f35ee46f0/?utm_source=claude_desktop), [TransUNet](https://consensus.app/papers/details/w:ceb1eb93-a0c3-46ee-8f73-cdfeb45f7c4d/?utm_source=claude_desktop), Swin U-Net | Os, CT et radio | Radio : Dice 0,963 (Swin U-Net) ; CT : UNETR sensibilité 0,73 | Contexte global | Souvent pas meilleurs qu'un U-Net bien réglé sur le bassin |
| Modèles de fondation promptables | [SAM / SAM2](https://consensus.app/papers/details/w:8bbe4fbd-5511-406e-9da4-d11befcd1495/?utm_source=claude_desktop), [Medical SAM3](https://consensus.app/papers/details/w:285bbb57-d83c-4c34-9372-0a9d0e054860/?utm_source=claude_desktop), [nnInteractive](https://consensus.app/papers/details/w:213afe4b-78a5-479f-8763-1ed4da37487a/?utm_source=claude_desktop) | Os, fragments, CT | Dépend fortement du prompt | Peu ou pas d'annotation, correction interactive | Zero-shot faible sans fine-tuning médical |
| Détection par CNN (classification) | [PelviXNet](https://consensus.app/papers/details/w:39011d00-0ceb-4ab1-b9e0-8b5940cf2c5b/?utm_source=claude_desktop), DenseNet, ResNet | Fracture oui/non, radio | AUROC 0,973 ; AUC poolée 0,94 | Rapide, utile au triage | Peu localisé, données privées |
| Détection d'objets | YOLOv3/v5, Faster R-CNN ([Ukai](https://consensus.app/papers/details/w:676546e4-53ea-49eb-8ea2-209613328333/?utm_source=claude_desktop), [Chen 2024](https://consensus.app/papers/details/w:6f688f56-f87b-4adc-b803-50a2d872d39d/?utm_source=claude_desktop)) | Localisation, CT et radio | AUC 0,824 (CT) | Boîtes localisées | Pas de contour du fragment |
| Symétrie / siamois / contrastif | [Chen 2020](https://consensus.app/papers/details/w:8fe8b972-4dd4-43c5-8f67-9cf70d30e7a9/?utm_source=claude_desktop), [Zeng 2023](https://consensus.app/papers/details/w:b08b0e33-ee4e-4dde-9e50-f90d288ebe01/?utm_source=claude_desktop) | Détection, radio et CT | AUC 0,977 (radio) ; sensibilité 0,93 (CT) | Exploite l'anatomie bilatérale | Sensible aux asymétries de position |
| Segmentation puis classification | [PelFANet](https://consensus.app/papers/details/w:0057064d-2692-42d6-b22b-ac4549e71eb7/?utm_source=claude_desktop), [multi-os](https://consensus.app/papers/details/w:f0970a8a-cd02-43e1-94ba-7c1488715e92/?utm_source=claude_desktop) | Détection, radio | AUC 0,93 (visibles), 0,87 (invisibles) | Meilleure attention sur l'os, explicable | Pipeline en 2 étapes |
| Gradation Tile / AO-OTA | [Dreizin 2021](https://consensus.app/papers/details/w:f3a7fd27-ba7b-481b-ae9a-007906e304e3/?utm_source=claude_desktop), [Lee 2024](https://consensus.app/papers/details/w:cefa275b-e2da-4569-b9ee-be20e7b7209d/?utm_source=claude_desktop) | Classification, CT et radio | Exactitude 74-85 % (CT) ; 69-88 % (radio) | Aide à la décision clinique | Classes déséquilibrées, accord inter-lecteurs limité |

## Articles récents clés (2022-2026)

Les 6 premiers sont à lire en priorité pour un travail sur la segmentation du bassin fracturé. Triés par année, du plus récent au plus ancien.

| Année | Article | Revue / conférence | Thème | Pourquoi le lire |
| --- | --- | --- | --- | --- |
| 2026 | [Benchmark of Segmentation Techniques for Pelvic Fracture in CT and X-Ray: PENGWIN 2024](https://arxiv.org/abs/2504.02382) (Sang et al.) | IEEE TMI | Fragments CT + radio | **Priorité 1** : état de l'art et comparaison des stratégies |
| 2026 | [AI in Pelvic Fracture Diagnosis and Outcome Prediction: Systematic Review and Meta-analysis](https://consensus.app/papers/details/w:d2b451e6-3593-4fb6-bc6e-bd360264d918/?utm_source=claude_desktop) (Wang et al.) | Mayo Clin Proc Digit Health | Détection radio | **Priorité 2** : synthèse chiffrée de la détection |
| 2026 | [FracSegmentator: Fracture Instance Segmentation with Trauma-Prior-Guided Contrastive Learning](https://consensus.app/papers/details/w:5857c1b0-6d4e-4dd8-9d94-cb0864ab27b0/?utm_source=claude_desktop) (Liu et al.) | AAAI | Fragments CT | **Priorité 3** : instances de fragments, plusieurs sites |
| 2026 | [PENGWIN 2026 Task 1 and Task 2: Peripelvic Fracture Segmentation Dataset](https://consensus.app/papers/details/w:07621b5e-b1cb-45cc-864d-0b5e3d0c1412/?utm_source=claude_desktop) (Liu et al.) | Zenodo | Données CT | 500 CT, tâche interactive |
| 2026 | [Beyond the pelvic ring: multi-bone segmentation for ROI-guided fracture detection](https://consensus.app/papers/details/w:f0970a8a-cd02-43e1-94ba-7c1488715e92/?utm_source=claude_desktop) (Bhuiyan et al.) | Scientific Reports | Segmentation + détection radio | Lien segmentation / détection |
| 2026 | [Invisible Yet Detected: PelFANet](https://consensus.app/papers/details/w:0057064d-2692-42d6-b22b-ac4549e71eb7/?utm_source=claude_desktop) (Bhuiyan et al.) | LNCS | Détection radio | Fractures invisibles |
| 2026 | [Test-time Adaptation of Pelvic Bone Segmentation Models (ReGA)](https://consensus.app/papers/details/w:48557e78-1860-4b60-bcf7-fafdc9b67381/?utm_source=claude_desktop) (Ren et al.) | LNCS | Os CT | Généralisation entre hôpitaux |
| 2026 | [Zero-shot capability of SAM-family models for bone segmentation in CT](https://consensus.app/papers/details/w:8bbe4fbd-5511-406e-9da4-d11befcd1495/?utm_source=claude_desktop) (Magg et al.) | MIDL | Os CT, SAM | Guide de prompting |
| 2026 | [Bonnet: Ultra-Fast Whole-Body Bone Segmentation](https://consensus.app/papers/details/w:f3a8a55e-4974-411b-b227-cde525231719/?utm_source=claude_desktop) (Zhu et al.) | ISBI | Os CT | Vitesse (2,69 s par scan) |
| 2026 | [Anatomy-driven subsegmentation of pelvic and proximal femoral CT](https://consensus.app/papers/details/w:e2124e92-b7f8-41fc-b80c-2946f7839e71/?utm_source=claude_desktop) (Rashed et al.) | BMC Medical Imaging | Os CT | 81 sous-régions depuis TotalSegmentator |
| 2026 | [HGSF-Net: pelvic fracture CT segmentation with 2.5D context](https://consensus.app/papers/details/w:89c0cefe-a28e-4de1-8f9f-4b354a3b5374/?utm_source=claude_desktop) (Qin et al.) | J Mech Med Biol | Os CT | Approche 2.5D légère |
| 2025 | [Automatic pelvic fracture segmentation: a deep learning approach and benchmark dataset](https://doi.org/10.3389/fmed.2025.1511487) (Liu et al.) | Frontiers in Medicine | Fragments CT | **Priorité 4** : ton article de départ |
| 2025 | [Preoperative fracture reduction planning for image-guided pelvic trauma surgery](https://consensus.app/papers/details/w:25195eb5-bc05-48e3-9dc7-abfb4d185833/?utm_source=claude_desktop) (Liu et al.) | Medical Image Analysis | Fragments + réduction | **Priorité 5** : de la segmentation au plan chirurgical |
| 2025 | [Transformer-based and CNN-based models for 2D and 3D pelvic bone segmentation](https://consensus.app/papers/details/w:f6533585-305a-46d2-8ee3-c08b8431c4f3/?utm_source=claude_desktop) (Nesheli et al.) | BMC Musculoskelet Disord | Os CT (PENGWIN) | **Priorité 6** : CNN contre transformers |
| 2025 | [nnInteractive: Redefining 3D Promptable Segmentation](https://consensus.app/papers/details/w:213afe4b-78a5-479f-8763-1ed4da37487a/?utm_source=claude_desktop) (Isensee et al.) | arXiv | Interactif 3D | Outil de correction |
| 2025 | [Lumbar and pelvic CT segmentation with cross-scale fusion and linear self-attention](https://consensus.app/papers/details/w:f40029bb-b43c-4a0f-ac80-cadfc309d53f/?utm_source=claude_desktop) (Li et al.) | Scientific Reports | Os CT | Attention linéaire |
| 2024 | [Deep-learning-based pelvic automatic segmentation in pelvic fractures](https://consensus.app/papers/details/w:7a101d83-d526-4667-94da-e8dbf1a7de48/?utm_source=claude_desktop) (Lee J.M. et al.) | Scientific Reports | Os radio | Swin U-Net, 940 patients |
| 2024 | [Automated AO/OTA classification of pelvic fractures on radiographs](https://consensus.app/papers/details/w:cefa275b-e2da-4569-b9ee-be20e7b7209d/?utm_source=claude_desktop) (Lee S.H. et al.) | Scientific Reports | Classification radio | AO/OTA A/B/C |
| 2024 | [Interpretable severity scoring of pelvic trauma (Tile)](https://consensus.app/papers/details/w:6f688f56-f87b-4adc-b803-50a2d872d39d/?utm_source=claude_desktop) (Chen H. et al.) | IEEE TMI | Gradation CT | Interprétabilité |
| 2024 | [Enhancing fracture diagnosis in pelvic X-rays with images synthesized from 3D-CT](https://consensus.app/papers/details/w:9a905bf1-fadb-4e92-97c9-960140e892a4/?utm_source=claude_desktop) (Rahman et al.) | Scientific Reports | Détection radio | Pré-entraînement sur DRR |
| 2024 | [Cross-scale attention and surface supervision for fractured bone segmentation](https://consensus.app/papers/details/w:bbfe9c51-9102-4e02-803d-50964db605bb/?utm_source=claude_desktop) (Zhou et al.) | EMBC | Os fracturé CT | Supervision de surface |
| 2023 | [Two-stage structure-focused contrastive learning for complex pelvic fractures](https://consensus.app/papers/details/w:b08b0e33-ee4e-4dde-9e50-f90d288ebe01/?utm_source=claude_desktop) (Zeng et al.) | IEEE TMI | Détection CT | Symétrie et contraste |
| 2023 | [Pelvic fracture segmentation using a multi-scale distance-weighted network](https://consensus.app/papers/details/w:56a18677-ed02-4c5e-ad00-fa2f7f26faee/?utm_source=claude_desktop) (Liu et al.) | MICCAI | Fragments CT | Version conférence de FracSegNet |
| 2023 | [TotalSegmentator: robust segmentation of 104 anatomic structures in CT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/) (Wasserthal et al.) | Radiology: AI | Multi-organes CT | Outil de référence |
| 2023 | [Segment anything model for medical image analysis](https://consensus.app/papers/details/w:a2713c74-90ad-4962-a22b-ff7309f359b8/?utm_source=claude_desktop) (Mazurowski et al.) | Medical Image Analysis | SAM | Limites du zero-shot |
| 2023 | [Deep learning to distinguish acetabular fractures on pelvic radiographs](https://consensus.app/papers/details/w:5eb85ed3-7da8-4f5a-a3ef-8dba556447ea/?utm_source=claude_desktop) (Ye et al.) | Frontiers in Physiology | Détection radio | Validation externe |
| 2022 | [Automated fracture screening on whole-body trauma CT](https://consensus.app/papers/details/w:22d9a347-151d-4e89-bd3d-e1027c7f490c/?utm_source=claude_desktop) (Inoue et al.) | Scientific Reports | Détection CT | Aide aux chirurgiens |

**Références fondatrices (avant 2022)** : [CTPelvic1K](https://consensus.app/papers/details/w:f6a18ff6-b0c2-4505-9178-ead48d5fce84/?utm_source=claude_desktop) (Liu P. et al., 2021), [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z) (Isensee et al., 2021), [PelviXNet](https://consensus.app/papers/details/w:39011d00-0ceb-4ab1-b9e0-8b5940cf2c5b/?utm_source=claude_desktop) (Cheng et al., 2021), [Ukai et al. (2021)](https://consensus.app/papers/details/w:676546e4-53ea-49eb-8ea2-209613328333/?utm_source=claude_desktop), [Dreizin et al. (2021)](https://consensus.app/papers/details/w:f3a7fd27-ba7b-481b-ae9a-007906e304e3/?utm_source=claude_desktop), [Chen et al. (2020)](https://consensus.app/papers/details/w:8fe8b972-4dd4-43c5-8f67-9cf70d30e7a9/?utm_source=claude_desktop).

## Limites, tendances et pistes de recherche

Le principal manque est la validation externe : presque tous les modèles sont testés sur un seul pays ou un seul jeu de données, et les fractures incomplètes restent mal définies, même pour les annotateurs.

**Limites récurrentes**

- **Données** : PENGWIN 2024 ne compte que 150 CT, tous issus de centres chinois ; les jeux de radiographies sont privés ; les radiographies de PENGWIN sont simulées, sans vraies images de C-arm.
- **Définition des fragments** : le nombre de fragments varie selon le cas. Les schémas « principal / mineurs » (3 labels par os) simplifient l'annotation mais perdent les petits fragments.
- **Hétérogénéité** : la méta-analyse 2026 relève un I² supérieur à 90 %, avec des métriques et des seuils non standardisés.
- **Changement de domaine** : les performances baissent entre hôpitaux et scanners (voir ReGA).

**Tendances 2024-2026**

- Cascades nnU-Net avec des représentations de fragments plus fines (bordure-cœur, instances, contrastif).
- Segmentation interactive et modèles promptables (nnInteractive, SAM2/SAM3 médicaux) ; PENGWIN 2026 ajoute une tâche à clics.
- Extension au-delà du bassin : fémur et acétabulum (fractures péri-pelviennes).
- Segmentation au service de la détection et de la planification : réduction automatique, vis, navigation robotisée.
- Données synthétiques (DRR) pour la radiographie et le peropératoire.

**Pistes pour ton projet**

1. Partir de FracSegNet ou d'un nnU-Net sur PENGWIN et le comparer à TotalSegmentator pour l'étape anatomique.
2. Tester **nnInteractive** (un clic par fragment manqué, ex. cas 002) et/ou **VISTA3D** (MONAI, mode auto + clics 3D ; classes hanche/sacrum présentes) là où les méthodes automatiques échouent ; SAM2 en alternative 2D.
3. Rapporter Dice, HD95, ASSD et Local Dice, et faire une validation externe (par exemple PENGWIN 2026 ou CTPelvic1K fracturé).

## Sources

Recherches faites le 4 décembre 2026 dans la base Consensus (Semantic Scholar, OpenAlex, PubMed) et sur le web. Les liens Consensus mènent à la fiche de l'article, avec le résumé et le lien vers l'éditeur. Pages consultées directement : [article Frontiers fourni](https://doi.org/10.3389/fmed.2025.1511487), [résumé PENGWIN 2024 (arXiv)](https://arxiv.org/abs/2504.02382), [site PENGWIN](https://pengwin.grand-challenge.org), [TotalSegmentator (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/), [SAM zero-shot os (arXiv)](https://arxiv.org/abs/2411.08629).

Upgrade to Consensus Pro to include more data like study design and key takeaways for every result.: https://consensus.app/pricing/?utm\_source=claude\_desktop

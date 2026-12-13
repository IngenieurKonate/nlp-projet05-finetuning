# Notebook 3 : résultats (Colab, GPU T4, 07/12/2026)

Relevés sur les sorties du notebook 3 (scores_automatiques.csv, bootstrap.csv, resume_eval.json). Test : 500 dialogues, 3 références ; pour chaque résumé, ROUGE et BERTScore gardent la meilleure des trois références. Le meilleur run à 10 % sur la validation est ft-10-s42 (val ROUGE-L 32,16 contre 32,06).

## Scores automatiques

| Système | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Mots par résumé |
|---|---|---|---|---|---|
| Baseline | 20,09 | 6,76 | 18,02 | 86,82 | 7,1 |
| FT 10 % (ft-10-s42) | 45,07 | 20,37 | 36,95 | 90,77 | 24,4 |
| FT 100 % | 46,65 | 22,73 | 38,99 | 91,15 | 24,2 |
| LoRA 100 % | 45,66 | 21,32 | 37,67 | 90,88 | 23,8 |

Longueur moyenne des références : 18,8 mots. Les modèles affinés écrivent des résumés plus longs que les références (environ 24 mots), la baseline beaucoup plus courts (7 mots).

Écart avec le notebook 2 (FT 100 % : ROUGE-L 39,07) : `evaluate` agrège les références autrement que le maximum par résumé de `rouge_score` utilisé ici ; l'ordre des systèmes est le même.

BERTScore (roberta-large, valeurs non recalibrées) varie peu : 86,8 pour une baseline qui recopie une réplique, 91,2 pour le meilleur modèle. Il rapproche des textes du même domaine même quand le sens diffère.

## Bootstrap apparié sur le ROUGE-L par dialogue (1 000 tirages, graine 0)

| Comparaison | Écart | IC 95 % | Tirages où l'ordre s'inverse |
|---|---|---|---|
| FT 100 % - baseline | +20,97 | [19,47 ; 22,42] | 0 % |
| FT 10 % - baseline | +18,92 | [17,43 ; 20,30] | 0 % |
| FT 100 % - FT 10 % | +2,05 | [1,08 ; 3,05] | 0 % |
| FT 100 % - LoRA 100 % | +1,32 | [0,38 ; 2,33] | 0,1 % |
| LoRA 100 % - baseline | +19,65 | [18,23 ; 21,06] | 0 % |

Le bootstrap mesure l'incertitude due au choix des 500 dialogues de test, pas celle due à l'entraînement : l'autre graine à 10 % (ft-10-s43) obtient 38,40 au notebook 2, plus près de FT 100 %.

## ROUGE-L moyen par type de conversation

| Groupe | Effectif | Baseline | FT 10 % | FT 100 % | LoRA 100 % |
|---|---|---|---|---|---|
| 2 locuteurs | 496 | 18,1 | 37,0 | 39,0 | 37,7 |
| 3 locuteurs | 4 | 7,7 | 33,8 | 38,8 | 37,0 |
| Dialogues courts (tiers) | 168 | 19,9 | 40,6 | 42,6 | 41,2 |
| Dialogues moyens | 166 | 18,1 | 37,3 | 39,3 | 38,2 |
| Dialogues longs | 166 | 16,1 | 32,9 | 35,1 | 33,6 |
| Non tronqués | 487 | 18,3 | 37,2 | 39,2 | 37,8 |
| Tronqués (> 512 jetons) | 13 | 9,5 | 26,7 | 32,4 | 33,2 |

Tous les modèles perdent environ 7 points du tiers le plus court au tiers le plus long. Les groupes 3 locuteurs (4 dialogues) et tronqués (13) sont trop petits pour conclure.

## Notation en aveugle (20 dialogues de test, 4 résumés chacun)

Tirage : graine 7, les 4 dialogues à 3 locuteurs et 2 dialogues tronqués forcés, le reste au hasard. Résumés mélangés et étiquetés A à D, clé consultée après la notation complète. Grille du notebook 3, de 1 à 3. Conventions : une réplique recopiée vaut 3 en fidélité et 2 en attribution ; une réplique inventée sans fait affirmé vaut 2 en fidélité ; un résumé tautologique ou hors sujet vaut 1 en concision. Notes : `notation_notes.json` ; tableau complet : `notation_resultats.csv` ; relecture : `notation_a_relire.md`.

| Système | Fidélité | Couverture | Attribution | Concision | ROUGE-L moyen sur ces 20 |
|---|---|---|---|---|---|
| Baseline | 2,20 | 1,10 | 1,90 | 2,50 | 16,6 |
| FT 10 % (ft-10-s42) | 1,40 | 1,50 | 1,45 | 2,30 | 33,5 |
| FT 100 % | 1,60 | 1,95 | 1,70 | 2,30 | 37,6 |
| LoRA 100 % | 1,55 | 1,75 | 1,75 | 2,35 | 35,7 |

Part des notes à 1 (erreur nette), en % :

| Système | Fidélité | Couverture | Attribution | Concision |
|---|---|---|---|---|
| Baseline | 15 | 90 | 10 | 25 |
| FT 10 % | 65 | 50 | 70 | 5 |
| FT 100 % | 60 | 15 | 55 | 10 |
| LoRA 100 % | 60 | 30 | 50 | 15 |

Résumés utilisables (fidélité et attribution >= 2, couverture >= 2), sur 20 : baseline 2, FT 10 % 3, FT 100 % 5, LoRA 100 % 6. Un seul résumé a 3 partout (FT 100 %, D14).

Corrélation de Spearman entre ROUGE-L et chaque critère, 80 résumés : fidélité -0,12 (p = 0,27) ; couverture +0,62 (p < 0,001) ; attribution +0,08 (p = 0,48) ; concision +0,09 (p = 0,43). Sur les 60 résumés affinés : fidélité +0,29 (p = 0,02) ; couverture +0,48 (p < 0,001) ; attribution +0,34 (p = 0,007) ; concision +0,32 (p = 0,01).

Désaccords : parmi les 20 résumés du quart supérieur en ROUGE-L (>= 37,3), 12 ont une note de 1 en fidélité ou en attribution ; aucun résumé du quart inférieur n'a 3 partout. Exemples : D09 FT 100 % (51,9), D16 LoRA (48,3), D07 FT 10 % (47,6), D03 LoRA (39,0).

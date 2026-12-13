# Projet 05 : fine-tuning d'un résumeur de dialogues

**Bachirou Konate** · ENSA Tétouan, filière BDAI · Module de traitement automatique du langage naturel · encadré par Pr. Anass Belcaid

Adaptation de `google/flan-t5-small` au résumé de conversations sur le jeu DialogSum : mesure du modèle d'origine, fine-tuning complet sur 10 %, 30 % et 100 % des données, adaptation LoRA, puis évaluation automatique et notation en aveugle. Tout s'exécute sur Google Colab avec un GPU T4.

## Organisation

| Dossier | Contenu |
|---|---|
| `notebooks/` | les quatre notebooks, à exécuter dans l'ordre |
| `results/` | chiffres relevés à l'exécution, notes de la notation |
| `modeles/lora-100-s42/` | l'adaptateur LoRA retenu (2,6 Mo) |
| `rapport/` | le rapport (source LaTeX et PDF) |

| Notebook | Questions de l'énoncé | Ce qu'il produit |
|---|---|---|
| `01_donnees_et_baseline` | Q1, Q2 | profil des données, contrôle de fuite, train nettoyé, scores et prédictions du modèle d'origine |
| `02_finetuning_et_lora` | Q3, Q4 | six entraînements (FT 10 % et 30 % avec deux graines, FT 100 %, LoRA 100 %), courbes, comparaison, coûts |
| `03_evaluation_finale` | Q5 | ROUGE et BERTScore par résumé, bootstrap, scores par type de conversation, notation en aveugle et son analyse |
| `04_utiliser_le_modele` | livrable | charge les modèles entraînés et résume un dialogue saisi dans une zone de texte |

## Reproduire

1. Ouvrir chaque notebook dans Colab (*Fichier > Importer un notebook*) avec un GPU T4 (*Exécution > Modifier le type d'exécution*).
2. Exécuter les cellules une par une, dans l'ordre des notebooks. Chacun installe ses dépendances dans sa première cellule.
3. Les sorties sont écrites dans `MyDrive/projet05_bachirou/`.

Les notebooks s'enchaînent par Drive : le notebook 2 lit la liste du train nettoyé écrite par le notebook 1, et le notebook 3 lit les prédictions des notebooks 1 et 2.

**Entraînements déjà faits.** Les six runs du notebook 2 (environ 2 h de GPU) sont dans `MyDrive/projet05_bachirou/entrainements_existants/02_entrainement/` (modèles, adaptateur, historiques et prédictions). Avec `REPRENDRE = True`, le notebook 2 recharge ces runs au lieu de les réentraîner ; avec `REPRENDRE = False`, il refait tout avec le même code. Le notebook 1 vérifie que sa liste de train nettoyé est identique à celle utilisée par ces runs.

## Environnement

Google Colab, GPU Tesla T4, Python 3, torch 2.14.1 (celui du noyau Colab). Bibliothèques : voir `requirements.txt` (transformers 5.24.0, datasets 4.8.5, peft 0.22.0, accelerate 1.16.0, evaluate 0.4.6, rouge_score 0.1.2, bert_score 0.3.13, scikit-learn 1.6.1).

Données : `knkarthick/dialogsum` sur le Hub Hugging Face, lu depuis ses fichiers CSV (`hf://datasets/knkarthick/dialogsum/{train,validation,test}.csv`). Le test a trois résumés de référence par dialogue.

## Réglages

- Consigne : `Summarize the following conversation.\n\n{dialogue}\n\nSummary:` ; entrée tronquée à 512 jetons, résumé à 128.
- Entraînement : fp32, AdamW, lots de 16, échauffement 5 %, weight decay 0,01, taux 3e-4 (1e-3 pour LoRA) ; validation à chaque époque, meilleur checkpoint choisi sur le ROUGE-L de validation.
- LoRA : rang 16, alpha 32, dropout 0,05, modules `q` et `v` de l'attention.
- Génération identique pour tous les modèles : `num_beams=4, max_new_tokens=128, no_repeat_ngram_size=3, length_penalty=1.0, early_stopping=True`.

## Charger un modèle entraîné

Adaptateur LoRA (dans ce dépôt) :

```python
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
base = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
model = PeftModel.from_pretrained(base, "modeles/lora-100-s42").eval()

consigne = "Summarize the following conversation.\n\n{dialogue}\n\nSummary:"
enc = tok(consigne.format(dialogue=dialogue), max_length=512, truncation=True, return_tensors="pt")
sortie = model.generate(**enc, num_beams=4, max_new_tokens=128, no_repeat_ngram_size=3)
print(tok.decode(sortie[0], skip_special_tokens=True))
```

Modèle complet `ft-100-s42` (294 Mo) : il est dans le dossier Google Drive du projet (lien ci-dessous), sous `entrainements_existants/02_entrainement/ft-100-s42/modele`, et se charge avec `AutoModelForSeq2SeqLM.from_pretrained(<ce dossier>)`.

## Liens du projet

- Dépôt GitHub (code, notebooks, résultats, adaptateur LoRA) : https://github.com/IngenieurKonate/nlp-projet05-finetuning
- Dossier Google Drive (modèles entraînés, prédictions, sorties des notebooks) : https://drive.google.com/drive/folders/1k-qQUAOPIAM-BoKizpBE_1_xq91QSQsJ?usp=sharing

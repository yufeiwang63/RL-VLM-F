# Apprendre à un robot à marquer un but avec un VLM

Reproduction simplifiée de l'article [RL-VLM-F](https://arxiv.org/abs/2402.03681) (Wang et al., ICML 2024) sur la tâche **Soccer** de MetaWorld.

Yazid Boukhobza, projet AIHM, Sorbonne Université, décembre 2026.

![Le robot entraîné marque un but](etape4_film.png)

*Le meilleur des trois robots entraînés avec le VLM.*

## L'idée

Le VLM **choisit**, le CNN **note**, le robot **apprend**.

1. **La tâche** : un bras robotique doit pousser un ballon dans un but.
2. **Le VLM** compare deux images et dit laquelle est la plus proche du but.
3. **Trois CNN** apprennent, à partir de ces choix, à noter une seule image.
4. **Le robot** s'entraîne avec ces notes, grâce à l'algorithme SAC.

## Les fichiers

| Fichier | Contenu |
|---|---|
| `RL_VLM_F_soccer.ipynb` | Le code et les résultats des 4 étapes |
| `rapport_RL_VLM_F_soccer.pdf` | Le rapport complet, 8 pages |

Le fichier `RL_VLM_F_tiroir.ipynb`, à la racine, est un premier essai plus simple sur la tâche Open Drawer.

## Les résultats

| | Tirs réussis |
|---|---|
| Robot au hasard | 28 % |
| **Récompense apprise avec le VLM** | **91 %** |
| Récompense apprise avec les vraies réponses | 75 % |

*Moyenne sur 3 robots, 50 tirs par robot, ballon décalé de 1 cm au maximum. Avec trois essais, on ne peut pas conclure que le VLM est meilleur que les vraies réponses.*

- Le VLM donne 80 % de bonnes réponses sur 1 000 paires.
- Le CNN atteint 88 % sur 200 paires jamais vues.

![Récompense apprise](etape4_carte_notes.png)

*La récompense apprise pour chaque position du ballon : vert, bonne note ; rouge, mauvaise note. Le contour bleu indique la position approximative du but. La note est déjà haute devant le but, c'est une des limites.*

## Les différences avec l'article

- Un petit VLM gratuit, **Qwen2.5-VL-3B**, à la place de Gemini-Pro.
- Le VLM est obligé de choisir, et chaque question est posée dans les deux sens.
- Le VLM est interrogé **une seule fois, avant l'entraînement**. Dans l'article, il l'est pendant tout l'entraînement.
- 1 000 paires et 15 000 mouvements, contre 20 000 paires au maximum et environ 1 million de mouvements.

## Lancer le code

1. Ouvrir `RL_VLM_F_soccer.ipynb` dans Google Colab.
2. Choisir un GPU T4, nécessaire pour l'étape 2.
3. Exécuter les cases dans l'ordre et autoriser l'accès à Google Drive, où les résultats sont sauvegardés.

Compter un peu plus d'une heure au total.

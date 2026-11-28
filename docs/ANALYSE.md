# Hi!ckathon #7 — AI & Democracy : sujet et données

## 1. Le sujet

**Thème : AI & Democracy**, porté par Yann Algan (HEC). Point de départ : le discours politique devient de plus en plus émotionnel. À l'Assemblée nationale, la part des discours au registre émotionnel est passée de 27 % à 40 % entre 2007 et la législature 2022, et l'indice de polarisation a été multiplié par 6.

### Tâche 1 : prédiction (leaderboard)
- Prédire l'émotionnalité de chaque discours parlementaire sur deux cibles :
  - `valence_chunks_weighted_mean` : positif ↔ négatif
  - `arousal_chunks_weighted_mean` : calme ↔ intense
- Format : CSV sur le modèle de `y_test_zero.csv` (`id, valence…, arousal…`).
- **10 soumissions maximum.** Le prix « Best score » est connu dimanche à 16 h.
- La métrique n'est pas précisée dans le deck d'ouverture : à demander sur HFactory ou Discord.

### Tâche 2 : innovation
Répondre à une question de société avec une approche d'ingénieur. Il y a 5 pistes indicatives, et on n'est pas obligé d'en déclarer une :
1. **Où l'émotionnalité augmente-t-elle ?** Sur quels thèmes, au-delà de ce que le thème seul explique (10 thèmes et le dataset Vox Populi fournis).
2. **Comparer les parlements** : différences d'émotionnalité, facteurs contextuels et lexicaux (il existe un prix International dédié).
3. **Émotionnalité robuste et explicable** : comprendre ce qui fait vraiment évoluer le discours public.
4. **Émotion et théâtralité** : les discours les plus chargés déclenchent-ils plus d'interruptions et d'exclamations ?
5. **Législatures et IA générative** : quel impact, et comment détecter un discours écrit par une IA ?

### Livrables : avant dimanche 16 h, sur HFactory (activité « Final Sprint »)
- Le code (.py ou .ipynb), noté sur l'exécutabilité, la structure et la documentation.
- Les prédictions sur le leaderboard.
- Un article scientifique de 2 pages et un White Book d'1 page.
- Une page web (une page github.io suffit).
- Une courte vidéo.
- **Évaluation du code dimanche de 16 h à 17 h** : exécution en direct (preprocessing et inférence) sur 10 000 lignes. Sans ça, l'équipe est disqualifiée.
- Dimanche soir, 12 équipes finalistes sont choisies pour un pitch de 3 minutes le lundi.
- Six prix : Best score, Scientific excellence, Innovation, Best pitch, Public's prize, International prize.

## 2. Les fichiers

| Fichier | Lignes | Contenu |
|---|---|---|
| `x_train_final.csv` (2 Go) | 869 896 | 4 sources × 217 474 discours, ids de 0 à 869895 |
| `x_test_final.csv` (860 Mo) | 372 812 | 4 sources × 93 203 discours, ids de 869896 à 1242707 |
| `x_Italia.csv` (950 Mo) | ? | Discours italiens, sans `id` ni `source` ni cible : sert uniquement à la comparaison |
| `sample_x_test.csv/.xlsx` | 10 000 | Probablement le sous-ensemble utilisé pour l'évaluation du code en direct |
| `y_test_zero.csv` | 372 812 | Modèle de soumission, **toutes les valeurs à 0** |
| `Features_dictionary_EN_FR.xlsx` | 342 features | Définition de chaque feature, en anglais et en français |
| `dictionnaire_thematiques_parlement.xlsx` | 10 × 50 termes | Mots-clés FR/EN/IT des 10 thèmes, avec un drapeau « polysémique » |

### Sources et périodes (train)
| Source | Discours | Période |
|---|---|---|
| `assemblee` | 217 474 | 2007-06 → 2024-06 |
| `senat` | 217 474 | 1996-06 → 2026-06 |
| `uk_commons` | 217 474 | 1988-11 → 2019-12 |
| `us_congress` | 217 474 | 1994-01 → 2024-12 |

Le test couvre les mêmes périodes : c'est un **split aléatoire, pas temporel**. Les échantillons d'Italia lus vont de 2006 à 2013. L'Allemagne, citée dans le deck, n'est pas dans les fichiers.

### Les colonnes (218)
`id`, `clean_text` (le discours dans sa langue d'origine), `date`, `source`, et **214 features précalculées** :

| Famille | Nb | Contenu | Calculée sur |
|---|---|---|---|
| A | 29 | Longueur et style : nombre de mots et de phrases, densité de ponctuation, ? et ! | texte d'origine |
| B | 32 | Lexique NRC VAD : moyenne, écart-type, quantiles de valence, arousal et dominance | texte traduit en anglais |
| D | 50 | Embedding GloVe moyen (50 dimensions) | texte traduit en anglais |
| F | 37 | Pronoms, négation, modalité, indices d'applaudissements, de rires et d'interruptions, position des ? et ! | texte d'origine |
| G | 38 | Marqueurs de discours : hésitation, confrontation, intensifieurs, politesse… | texte traduit en anglais |
| H | 28 | Émotion en contexte : mots négatifs à fort arousal, mots après une négation ou avant un « ! »… | texte traduit en anglais + NRC |
| E, I | 128 | TF-IDF (mots et caractères) réduit par SVD | **absentes des CSV** |

## 3. Points d'attention

- **Pas de labels d'entraînement.** HFactory ne propose que `y_test_zero` (des zéros). À chercher dans l'instance de calcul HFactory, sur le Google Drive ou dans le notebook guide, sinon à demander sur Discord. Le nom des cibles (`*_chunks_weighted_mean`) laisse penser à des labels générés par les organisateurs : un score par morceau de texte, puis une moyenne pondérée par la longueur.
- **Les familles E et I (128 features TF-IDF) sont à recalculer** (`TfidfVectorizer` + `TruncatedSVD`). Le dictionnaire précise qu'elles sont ajustées sur le train.
- **Le texte traduit en anglais n'est pas fourni**, alors que les familles B, D, G et H sont calculées dessus.
- **Les CSV sont triés par source, puis par date.** Un `head()` ou un `nrows=` ne lit que des discours de l'Assemblée : il faut toujours tirer un échantillon au hasard.
- **Beaucoup de discours procéduraux** : à l'Assemblée, la longueur médiane est d'environ 80 caractères et environ 55 % des discours font moins de 100 caractères (« La parole est à Mme la ministre. »). Sur l'échantillon de test, toutes sources confondues, la médiane est d'environ 200 caractères.
- **Aucune valeur manquante** dans les features (mesuré sur un échantillon).
- **14 paires de features quasi identiques** (|r| > 0,95), par exemple `nrc_A_fraction_above_060` et `ctx_high_arousal_fraction` (r = 1,000), ou `log_n_tokens` et `log_n_words`. On peut en retirer une de chaque paire.
- **Mémoire** : 2 Go de CSV, donc lire par blocs (`chunksize`) et passer les features en `float32`.
- **Premier indice pour le track 1** : sur un petit échantillon de l'Assemblée, les discours qui touchent un des 10 thèmes ont un arousal lexical un peu plus élevé (environ 0,47 contre 0,45). À confirmer sur toutes les données.

## 4. Repo `hiparis-hackathon-7`
- `src/preprocessing.py` : fonctions génériques (chargement, inspection, valeurs manquantes, doublons).
- `models/model.py` et `app/app.py` : vides.
- `analyse_donnees.py` (dans le dossier Hickathon) : script d'analyse exploratoire qui recalcule tous les chiffres ci-dessus.

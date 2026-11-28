"""
Hi!ckathon #7 — AI & Democracy : analyse exploratoire des données.

Usage : lancer `python analyse_donnees.py` depuis le dossier des données,
ou copier les cellules « # %% » une par une dans Jupyter / VS Code.
Modifier DATA_DIR si les fichiers sont ailleurs (ex. sur HFactory).
Durée : quelques minutes (passes complètes sur ~3,8 Go de CSV).
"""

# %% 0. Imports & configuration
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(".")      # dossier contenant les CSV / XLSX
SAMPLE_N = 200_000        # lignes tirées au hasard pour l'analyse des features
CHUNK = 100_000           # taille des blocs pour les passes complètes
MAX_ROWS = None           # None = fichiers entiers. Attention : CSV triés par source,
                          # donc MAX_ROWS=50_000 ne lit que l'Assemblée (test rapide seulement)
SEED = 42

F_TRAIN = DATA_DIR / "x_train_final.csv"
F_TEST = DATA_DIR / "x_test_final.csv"
F_ITALIA = DATA_DIR / "x_Italia.csv"
F_Y_TEMPLATE = DATA_DIR / "y_test_zero.csv"
F_DICT = DATA_DIR / "Features_dictionary_EN_FR.xlsx"
F_THEMES = DATA_DIR / "dictionnaire_thematiques_parlement.xlsx"

TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
META = ["id", "clean_text", "date", "source"]
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en",
        "us_congress": "en", "italia": "it"}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 80)


def title(txt):
    """Affiche un titre de section."""
    print(f"\n{'=' * 12} {txt} {'=' * 12}")


# %% 1. Dictionnaire des features
feat_dict = pd.read_excel(F_DICT, sheet_name="English").rename(
    columns={"Exact column": "column"})
title("Familles de features (dictionnaire)")
print(feat_dict.groupby("Family").agg(
    n=("column", "size"),
    premiere=("column", "first"),
    derniere=("column", "last"),
    texte_source=("Text / resource", "first")))


# %% 2. Colonnes des fichiers vs dictionnaire
cols = {name: pd.read_csv(path, nrows=0).columns.tolist()
        for name, path in [("train", F_TRAIN), ("test", F_TEST), ("italia", F_ITALIA)]}
train_cols = cols["train"]
FEATURES = [c for c in train_cols if c not in META]
dict_cols = set(feat_dict["column"])
missing_feats = sorted(dict_cols - set(train_cols))

title("Colonnes")
for name, c in cols.items():
    print(f"{name:7s}: {len(c)} colonnes")
print("Colonnes hors dictionnaire :", [c for c in train_cols if c not in dict_cols])
print(f"{len(missing_feats)} features du dictionnaire absentes des CSV, par famille :",
      feat_dict[feat_dict["column"].isin(missing_feats)]["Family"].value_counts().to_dict())
print("Train et test ont les mêmes colonnes :", set(cols["train"]) == set(cols["test"]))
print("Colonnes absentes d'Italia :", set(cols["train"]) - set(cols["italia"]))
print("Cibles présentes dans le train :", [t for t in TARGETS if t in train_cols] or "AUCUNE")


# %% 3. Passe complète : sources, dates, longueur des textes
def scan_meta(path, has_id=True):
    """Lit id/date/source + longueur du texte par blocs, sans garder le texte."""
    usecols = ["date", "clean_text"] + (["id", "source"] if has_id else [])
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK, nrows=MAX_ROWS):
        chunk["n_chars"] = chunk["clean_text"].fillna("").str.len()
        parts.append(chunk.drop(columns="clean_text"))
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    if not has_id:
        df["source"] = "italia"
    return df


def summarize(meta, name):
    """Résumé par source : volumes, période, longueur des discours."""
    title(f"{name} : {len(meta):,} lignes")
    print(meta.groupby("source").agg(
        n=("date", "size"), debut=("date", "min"), fin=("date", "max"),
        chars_median=("n_chars", "median"), chars_moy=("n_chars", "mean"),
        part_courts_100c=("n_chars", lambda s: (s < 100).mean())).round(2))
    print("Dates manquantes :", meta["date"].isna().sum())
    if "id" in meta:
        print(f"ids : {meta['id'].min()} → {meta['id'].max()} | doublons : {meta['id'].duplicated().sum()}")


meta_train = scan_meta(F_TRAIN)
meta_test = scan_meta(F_TEST)
summarize(meta_train, "TRAIN")
summarize(meta_test, "TEST")

title("Type de split train/test")
print("ids communs train/test :", len(set(meta_train["id"]) & set(meta_test["id"])))
both = pd.concat([meta_train.assign(split="train"), meta_test.assign(split="test")])
test_share = pd.crosstab([both["source"], both["year"]], both["split"], normalize="index")["test"]
print("Part du test par (source, année) — si ~constante, split aléatoire :")
print(test_share.groupby(level=0).describe()[["mean", "std", "min", "max"]].round(3))

# Graphiques : volume par année et longueur des discours
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
pd.crosstab(meta_train["year"], meta_train["source"]).plot(ax=axes[0])
axes[0].set_title("Discours (train) par année et source")
for src, g in meta_train.groupby("source"):
    axes[1].hist(np.log10(g["n_chars"] + 1), bins=60, alpha=0.5, label=src)
axes[1].set_title("log10(nb de caractères + 1)")
axes[1].legend()
plt.tight_layout()
plt.show()


# %% 4. Template de soumission
y_tpl = pd.read_csv(F_Y_TEMPLATE)
title("y_test_zero.csv")
print("Shape :", y_tpl.shape, "| colonnes :", y_tpl.columns.tolist())
print("Toutes les cibles valent 0 :", bool((y_tpl[TARGETS] == 0).all().all()))
if MAX_ROWS is None:
    print("ids identiques à x_test_final :", set(y_tpl["id"]) == set(meta_test["id"]))


# %% 5. Échantillon aléatoire du train : textes et features
def load_sample(path, n_total, n=SAMPLE_N):
    """Tire ~n lignes au hasard, features en float32 pour la mémoire."""
    rng = np.random.default_rng(SEED)
    frac = min(1.0, 1.1 * n / n_total)
    return pd.read_csv(path, nrows=n,
                       skiprows=lambda i: i > 0 and rng.random() > frac,
                       dtype={c: "float32" for c in FEATURES})


sample = load_sample(F_TRAIN, len(meta_train))
title(f"Échantillon : {len(sample):,} lignes")
print(sample["source"].value_counts())

title("Exemples de textes")
for src, g in sample.groupby("source"):
    for _, row in g.sample(2, random_state=SEED).iterrows():
        print(f"[{src} | {row['date']}] {str(row['clean_text'])[:300]}\n")

title("Valeurs manquantes (top 15, % des lignes)")
na = sample[FEATURES].isna().mean().sort_values(ascending=False)
print((na[na > 0].head(15) * 100).round(2) if (na > 0).any() else "Aucune")

title("Features constantes")
nunique = sample[FEATURES].nunique()
print(nunique[nunique <= 1].index.tolist() or "Aucune")

KEY = ["log_n_words", "nrc_V_mean", "nrc_A_mean", "nrc_D_mean",
       "exclamation_density", "question_density", "negation_word_fraction",
       "native_applause_cue", "native_laughter_cue", "native_interruption_cue",
       "en_confrontation_density", "ctx_high_arousal_fraction"]
KEY = [c for c in KEY if c in sample]
title("Moyenne de features clés par source")
print(sample.groupby("source")[KEY].mean().T.round(4))

title("Paires de features très corrélées (|r| > 0.95)")
corr = sample[FEATURES].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
high = upper[upper > 0.95].sort_values(ascending=False)
print(f"{len(high)} paires ; top 15 :")
print(high.head(15).round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, col in zip(axes, ["nrc_V_mean", "nrc_A_mean"]):
    sample.boxplot(column=col, by="source", ax=ax, showfliers=False)
    ax.set_title(col)
plt.suptitle("")
plt.tight_layout()
plt.show()


# %% 6. Dictionnaire thématique (10 thèmes, FR/EN/IT)
def load_themes(path, exclude_polysemic=False):
    """Retourne {thème: {'fr': [...], 'en': [...], 'it': [...]}}."""
    themes = {}
    for sheet in pd.ExcelFile(path).sheet_names:
        d = pd.read_excel(path, sheet_name=sheet, header=2).dropna(subset=["Terme (FR)"])
        if exclude_polysemic:
            d = d[d["Polysémique"].ne("oui")]
        themes[sheet] = {"fr": d["Terme (FR)"].tolist(),
                         "en": d["English"].dropna().tolist(),
                         "it": d["Italiano"].dropna().tolist()}
    return themes


def theme_matcher(terms):
    """Regex : sigles (ex. PME, IA) sensibles à la casse, le reste insensible."""
    terms = {str(t).strip() for t in terms if str(t).strip()}
    acr = sorted({t for t in terms if t.isupper() and len(t) <= 5}, key=len, reverse=True)
    words = sorted(terms - set(acr), key=len, reverse=True)
    rx_w = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE) if words else None
    rx_a = re.compile(r"\b(?:" + "|".join(map(re.escape, acr)) + r")\b") if acr else None
    return lambda s: (s.str.contains(rx_w) if rx_w else False) | (s.str.contains(rx_a) if rx_a else False)


themes = load_themes(F_THEMES)
title("Thèmes")
for th, t in themes.items():
    print(f"{th:30s} {len(t['fr'])} termes | ex. : {', '.join(t['fr'][:4])}")

text = sample["clean_text"].fillna("")
for th, t in themes.items():
    flag = pd.Series(False, index=sample.index)
    for src, lang in LANG.items():
        m = sample["source"] == src
        if m.any():
            flag[m] = theme_matcher(t[lang])(text[m]).to_numpy()
    sample[f"theme_{th}"] = flag

theme_cols = [c for c in sample if c.startswith("theme_")]
title("Part des discours mentionnant chaque thème, par source")
print((sample.groupby("source")[theme_cols].mean() * 100).T.round(1))

title("Arousal lexical moyen (nrc_A_mean) : discours du thème vs autres")
print(pd.DataFrame({
    th: {"avec": sample.loc[sample[th], "nrc_A_mean"].mean(),
         "sans": sample.loc[~sample[th], "nrc_A_mean"].mean()}
    for th in theme_cols}).T.round(4))


# %% 7. Italia (comparaison, sans id/source/cibles)
meta_it = scan_meta(F_ITALIA, has_id=False)
summarize(meta_it, "ITALIA")
print(meta_it["year"].value_counts().sort_index())

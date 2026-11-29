# Hi!ckathon #7 — AI & Democracy: Emotion in Parliament

Unsupervised prediction and analysis of parliamentary speech emotionality (`valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`) across four chambers — French National Assembly, French Senate, UK House of Commons, and US Congress (with Italian Parliament speeches for comparison) — without official training labels.

---

## Key Entry Points

- **Main Notebook:** [`notebooks/hickathon7_unsupervised_stronger_ensemble.ipynb`](notebooks/hickathon7_unsupervised_stronger_ensemble.ipynb)
  - Builds transparent, feature-based unsupervised pseudo-targets from the supplied NRC, contextual, linguistic, and GloVe features.
  - Uses leakage-safe, text-grouped validation (`GroupShuffleSplit`) to blend a word + character TF-IDF `Ridge` text student and a nonlinear tabular student (`ExtraTrees` with robust scaling).
  - Refits on training data, generates test predictions aligned to `data/raw/y_test_zero.csv` (`notebooks/submission_unsupervised_ensemble.csv`), and saves model artifacts (`notebooks/unsupervised_emotion_model.joblib`).
- **Project Website:** https://abbashammoud135.github.io/hiparis-hackathon-7/ (source in [`docs/index.html`](docs/index.html))
  - Presents the problem framing, dataset overview, valence–arousal plane, methodology, interactive chamber/theme heatmap explorer, limitations, and team/deliverable links.
- **Deliverables:** [`deliverables/`](deliverables/)
  - Contains the pitch and scientific paper (along with the hackathon deliverables).

---

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(For exact pinned versions, see `requirements-lock.txt`.)*

2. **Run the main notebook:**
   Ensure the raw dataset files (`x_train_final.csv`, `x_test_final.csv`, `y_test_zero.csv`) are in `data/raw/`, then open and run [`notebooks/hickathon7_unsupervised_stronger_ensemble.ipynb`](notebooks/hickathon7_unsupervised_stronger_ensemble.ipynb).

3. **View the website:**
   Visit https://abbashammoud135.github.io/hiparis-hackathon-7/ directly, or preview [`docs/index.html`](docs/index.html) locally:
   ```bash
   python -m http.server 8000 --directory docs
   ```

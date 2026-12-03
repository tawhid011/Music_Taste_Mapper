# Music Taste Mapper: Mapping Hidden Music Personalities

A data mining project (**CSE477 Data Mining, Group 6**) that uses Spotify's audio features to discover natural "music personalities", test whether genre labels match how songs actually sound, and ask whether sound alone can predict popularity.

## Research questions

| | Question | Technique |
|---|---|---|
| **RQ1** | Can songs be grouped into meaningful acoustic personalities? | k-Means (with DBSCAN comparison) |
| **RQ2** | Do Spotify genre labels line up with those sound groups? | Genre vs. cluster cross-tabulation |
| **RQ3** | Can audio features predict whether a song is popular? | Naïve Bayes, Decision Trees |
| **RQ4** | Which sound features tend to appear together? | Apriori association rules |

## Dataset

The [Spotify Tracks Dataset](https://www.kaggle.com/) from Kaggle: **114,000 tracks, 21 columns, 114 genres** (1,000 tracks per genre). After removing duplicate tracks, missing values and invalid zero values, **89,583 unique tracks** remain. A track counts as *popular* when its popularity score is **50 or higher** (about 23.7% of tracks).

Nine audio features are used: `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`.

## Pipeline

1. **Cleaning:** remove duplicate `track_id`s, missing text and invalid tempo or duration values; build the `is_popular` target
2. **Exploratory analysis:** summary statistics, correlations, distributions, popular vs. niche comparison, energy by genre
3. **Normalisation and PCA:** log-transform skewed features, Min-Max scale to [0, 1], reduce dimensions with PCA
4. **Distance comparison:** Euclidean vs. Manhattan nearest neighbours on a 2,000-song sample
5. **Clustering:** k-Means (elbow + silhouette to choose k = 4) compared with DBSCAN
6. **Classification:** Gaussian Naïve Bayes, Decision Tree and class-balanced Decision Tree
7. **Association rules:** Apriori on binned sound tags

## Key findings

- **Audio features overlap heavily.** Energy and loudness correlate at r = 0.76, and energy and acousticness at r = -0.74, so PCA needs only 5-6 components to keep over 80% of the variance.
- **Four music personalities emerge without using labels:** high-energy electronic, upbeat rhythmic, chill acoustic and instrumental.
- **Genre tags cross sound groups.** Genres such as pop and rock spread across several clusters, while acoustic and classical overlap sonically.
- **DBSCAN finds the unusual tracks.** It flags experimental, speech-heavy and live recordings as noise, while k-Means assigns every track to a cluster.
- **Sound describes structure, not fame.** The strongest rule is `Quiet_Track → Low_Energy` (lift 4.90), but popularity has almost no correlation with the audio features (r ≈ 0.01) and the best classifier reaches an ROC-AUC of only 0.628.

### k-Means clusters

| Cluster | Songs | Energy | Acousticness | Instrumentalness | Valence |
|---|---|---|---|---|---|
| 0 | 24,249 | 0.44 | 0.70 | 0.01 | 0.46 |
| 1 | 46,848 | 0.77 | 0.12 | 0.02 | 0.54 |
| 2 | 6,998 | 0.22 | 0.87 | 0.84 | 0.23 |
| 3 | 11,488 | 0.77 | 0.07 | 0.74 | 0.34 |

Full profiles are in `Project/results/tables/kmeans_cluster_profiles.csv`.

### Popularity classification

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gaussian Naïve Bayes | 0.757 | 0.379 | 0.040 | 0.073 | 0.612 |
| Decision Tree (standard) | 0.765 | 0.648 | 0.017 | 0.032 | 0.626 |
| Decision Tree (balanced) | 0.537 | 0.296 | 0.696 | 0.416 | 0.628 |

Accuracy looks decent only because most songs are not popular. The balanced tree finds far more hits (higher recall) at the cost of accuracy, but no model predicts popularity well from sound alone.

## Figures

| | |
|---|---|
| ![Correlation heatmap](Project/results/figures/fig1_correlation_heatmap.png) | ![Cluster map and fingerprints](Project/results/figures/fig7_cluster_map_and_fingerprint.png) |
| Correlation heatmap | Clusters on the PCA map, with their sound fingerprints |

All ten figures are in `Project/results/figures/`.

## Repository structure

```
Group6_Music_Taste_Mapper.ipynb   full analysis, run top to bottom
dataset.csv                       raw Spotify tracks dataset
Project/
  data/original/                  raw data
  data/cleaned/                   cleaned data and data with cluster labels
  results/figures/                fig1-fig10 (PNG)
  results/tables/                 EDA statistics, cluster profiles,
                                  classification results, association rules,
                                  five major discoveries (CSV)
Group6_Music_Taste_Mapper_Complete.zip   packaged copy of the project
```

## Run it yourself

```bash
git clone https://github.com/tawhid011/Music_Taste_Mapper.git
cd Music_Taste_Mapper
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend jupyter
jupyter notebook Group6_Music_Taste_Mapper.ipynb
```

Run the cells in order. The notebook recreates the `Project/` folders, figures and tables.

## Tech

Python · pandas · NumPy · scikit-learn · mlxtend · matplotlib · seaborn

## Team

CSE477 Data Mining, Group 6. Repository owner: [@tawhid011](https://github.com/tawhid011).

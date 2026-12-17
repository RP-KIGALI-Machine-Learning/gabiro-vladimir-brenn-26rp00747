# Practical CAT: Unsupervised Learning

**Student:** GABIRO Vladimir Brenn  
**Registration Number:** 26RP00747

## Question 1 - Isoko Supermarket customer segmentation

### Data preparation

The source file ([isoko_customers.csv](./isoko_customers.csv)) contains **305 rows and 10 columns**. Five records are exact duplicate rows, leaving **300 unique customer records**. Numeric values were parsed as numbers. Missing values occur in Age (6), MonthlyIncome_RWF (8), and Distance_km (5); I replaced these with the respective feature medians because median imputation is less sensitive to the right-skewed monetary distributions. No out-of-range values were found within the documented units.

CustomerID was excluded because it is an identifier. Gender and District were excluded from the distance-based model because they are nominal categories; assigning numeric codes would introduce arbitrary distances. The seven numeric behavioral/value features were used. Income and basket amounts were transformed with `log1p` to reduce the influence of their right tails, then all features were standardized.

![Distribution plots of the Isoko customer features](./figures/Q1_distributions.png)

Two visible patterns are that income and average basket values have long right tails, and visit frequency does not necessarily rise with average basket size. These describe associations in simulated training data, not customer motivations.

### Cluster selection and K-Means

The inertia elbow flattens after k=3, and the silhouette score is also highest at k=3, so three clusters were selected.

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 1228.080 | 0.422 |
| 3 | 515.607 | 0.566 |
| 4 | 324.469 | 0.531 |
| 5 | 301.479 | 0.476 |
| 6 | 281.063 | 0.401 |
| 7 | 270.892 | 0.260 |
| 8 | 258.708 | 0.174 |

![Elbow and silhouette selection plots](./figures/Q1_cluster_selection.png)

| Cluster | Size | Mean age | Mean income (RWF/month) | Visits/month | Mean basket (RWF) | MoMo share | Membership (months) | Segment and recommended action |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 149 | 41.2 | 610,866 | 5.5 | 33,076 | 61.0% | 31.8 | **High-value, larger-basket customers** — test premium bundles and spend-threshold retention rewards. |
| 1 | 91 | 23.5 | 120,050 | 4.0 | 4,613 | 79.3% | 9.5 | **Young, mobile-first starters** — test affordable starter bundles and MoMo-linked welcome offers. |
| 2 | 60 | 50.5 | 225,675 | 15.8 | 6,177 | 22.8% | 51.6 | **Loyal, frequent small-basket shoppers** — test visit-based rewards and relevant add-ons; offer optional MoMo onboarding. |

Cluster numbers are arbitrary identifiers. Segment names are interpretations of group averages, not labels of individual customers.

### Hierarchical clustering and PCA

Ward hierarchical clustering was cut at a height that yields three groups. The dendrogram provides a visual check of this choice.

![Ward hierarchical dendrogram with the three-group cut](./figures/Q1_dendrogram.png)

The K-Means and Ward assignments have an **Adjusted Rand Index (ARI) of 0.989**, indicating very similar partitions despite arbitrary differences in cluster label numbers.

PCA explains **48.53%** of variance in PC1 and **39.56%** in PC2; together the first two components retain **88.09%**, exceeding the 80% target. The largest PC1 loadings are Age (0.504), Membership_Months (0.476), log income (0.386), and MoMo payment share (-0.376). PC1 can be described as a **tenure/age and customer-value contrast**. PC2 is influenced most by Distance_km (0.528), log basket (0.464), VisitsPerMonth (-0.439), and income/MoMo share (about 0.38); it can be described as a **basket/distance/payment-mix versus visit-frequency contrast**. PCA signs are arbitrary, so relative magnitudes and feature relationships matter more than plus/minus signs.

![K-Means groups projected onto the first two principal components](./figures/Q1_pca_clusters.png)

The silhouette score in the two-dimensional PCA view is **0.705**. This view appears to separate the groups well, but it is a projection; PCA discards some information and the full-space clustering remains the basis of the analysis.

### Manager report

Isoko's training data separates into three useful promotion hypotheses after removing five exact duplicate rows and imputing 19 missing numeric cells with feature medians. The three-cluster solution is supported by both the elbow and silhouette methods: the silhouette is strongest at k=3 (0.566), and the K-Means result closely matches Ward hierarchical clustering (ARI 0.989). The groups differ in basket size, customer tenure, visit frequency, and Mobile Money use. A premium-bundle or spend-threshold test may suit the larger-basket group; affordable MoMo-linked welcome offers may suit the younger, mobile-first group; and visit-based rewards with add-on suggestions may suit the frequent, small-basket group.

These recommendations should be treated as experiments, not assumptions. The dataset is simulated and cross-sectional, so it may not represent actual Isoko customers and cannot explain why the patterns occur. In addition, cluster boundaries depend on the selected features, transformations, and scaling. Isoko should validate the segments against current customer data and measure promotion response with a controlled pilot before rolling out segment-specific offers.

---

## Question 2 - Rwanda public-facility energy planning

### Scenario and dataset

Public-service planners in Rwanda could use energy-profile groups to prioritise reliability improvements and renewable-energy investment. I created a **simulated, non-personal dataset of 240 sites** with six numeric features: monthly consumption, outage hours, distance to grid, solar irradiance, facility capacity, and renewable share. A synthetic Site_ID is included only as a record key. The dataset is delivered as [q2_rwanda_energy_sites_simulated.csv](./q2_rwanda_energy_sites_simulated.csv); it does not represent actual facilities.

### Clustering, evaluation, and actions

Features were standardized before clustering because their units and scales differ. The highest silhouette among k=2..7 is **0.457 at k=2** (compared with 0.353 at k=3), so the simpler two-group solution was selected. The elbow suggests that k=3 could be explored if a more detailed pilot is required.

| Cluster | Sites | Mean consumption (kWh/month) | Mean outages (hours/month) | Mean grid distance (km) | Mean renewable share | Interpretation and recommended action |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 158 | 1,663.60 | 20.14 | 1.82 | 26.36% | **Grid-connected / peri-urban group:** audit feeder capacity and energy efficiency, then target upgrades or hybrid backup at high-outage exceptions. |
| 1 | 82 | 534.92 | 63.45 | 11.85 | 69.93% | **Remote / off-grid reliability-priority group:** assess site-level solar-plus-storage feasibility and establish a maintenance plan. |

K-Means agrees strongly with Ward clustering (**ARI 0.983**). The first two PCA components explain **82.46%** of the variance (68.06% + 14.40%). The PCA plot is a useful visual summary; its two-dimensional silhouette is 0.557.

![Simulated energy-site clusters projected onto two principal components](./figures/Q2_pca_clusters.png)

### Limitations

All values and relationships in this second dataset are simulated and encode simplified assumptions, so the results are illustrative only. Real project decisions would also require local measurements, feeder capacity, equipment condition, seasonality, implementation costs, and site-level feasibility assessments. The moderate silhouette also means the selected segment boundaries are not perfect.

---

## Appendix - Notebook screenshots

Genuine execution screenshots captured directly from the Jupyter notebooks are organized in [`screenshots/`](./screenshots/):

### Question 1 (`screenshots/Q1/`)
- [Q11.jpg](./screenshots/Q1/Q11.jpg) — Data loading, dataset dimensions (305 rows × 10 columns), and library setup
- [Q12.jpg](./screenshots/Q1/Q12.jpg) — Schema inspection (`info()`, data types, and non-null counts)
- [Q13.jpg](./screenshots/Q1/Q13.jpg) — Summary statistics across numeric and categorical columns
- [Q14.jpg](./screenshots/Q1/Q14.jpg) — Missing-value counts across all columns
- [Q15.jpg](./screenshots/Q1/Q15.jpg) — Exact duplicate detection (5 rows) and repeated `CustomerID` inspection
- [Q16.jpg](./screenshots/Q1/Q16.jpg) — Nominal category counts (`Gender` and `District`)
- [Q17.jpg](./screenshots/Q1/Q17.jpg) — Numeric range inspection (min, median, max) and feature distribution code
- [Q18.jpg](./screenshots/Q1/Q18.jpg) — Missing numeric cells summary prior to median imputation

### Question 2 (`screenshots/Q2/`)
- [Q21.jpg](./screenshots/Q2/Q21.jpg) — Simulated dataset export, preview (`head()`), and descriptive statistics
- [Q22.jpg](./screenshots/Q2/Q22.jpg) — Quality checks, standardization, and K-Means candidate search (`k = 2..7`)
- [Q23.jpg](./screenshots/Q2/Q23.jpg) — Missing/duplicate checks and inertia/silhouette selection table (`k = 2` chosen)
- [Q24.jpg](./screenshots/Q2/Q24.jpg) — K-Means cluster sizes (158 and 82 sites) and evaluation plot code
- [Q25.jpg](./screenshots/Q2/Q25.jpg) — Energy-site elbow curve, silhouette plot, and cluster feature profiles
- [Q26.jpg](./screenshots/Q2/Q26.jpg) — Ward hierarchical consistency check (ARI = 0.983) and PCA variance table (82.46% in 2 PCs)
- [Q27.jpg](./screenshots/Q2/Q27.jpg) — Two-dimensional PCA cluster scatter plot and 2D silhouette score (0.557)
- [Q28.jpg](./screenshots/Q2/Q28.jpg) — Principal component feature loadings (`PC1` and `PC2`)

---

## Project structure and submission files

```text
CAT/
├── README.md                                 # Main practical report (this document)
├── server.py                                 # Flask web app for Render deployment
├── isoko_model.joblib                        # Saved Question 1 StandardScaler + K-Means model
├── requirements.txt                          # Python dependencies for Render
├── templates/                                # HTML pages (Question 1, Question 2, Predictor)
├── customer_segment_predictor.html           # Standalone HTML/JS customer cluster lookup page
├── Q1_Isoko_Customer_Segmentation.ipynb      # Question 1 analysis notebook
├── Q2_Rwanda_Energy_Segmentation.ipynb       # Question 2 simulation & analysis notebook
├── isoko_customers.csv                       # Question 1 source dataset
├── q2_rwanda_energy_sites_simulated.csv      # Question 2 simulated non-personal dataset
├── figures/                                  # Saved plots embedded in this report
│   ├── Q1_distributions.png
│   ├── Q1_cluster_selection.png
│   ├── Q1_dendrogram.png
│   ├── Q1_pca_clusters.png
│   └── Q2_pca_clusters.png
└── screenshots/                              # Notebook execution screenshots
    ├── Q1/                                   # Q11.jpg – Q18.jpg
    └── Q2/                                   # Q21.jpg – Q28.jpg
```

- [Flask deployment server (`server.py`)](./server.py)
- [Saved Question 1 model (`isoko_model.joblib`)](./isoko_model.joblib)
- [Deployment dependencies (`requirements.txt`)](./requirements.txt)
- [HTML templates (`templates/`)](./templates)
- [Interactive customer segment predictor (`customer_segment_predictor.html`)](./customer_segment_predictor.html)
- [Question 1 notebook (`Q1_Isoko_Customer_Segmentation.ipynb`)](./Q1_Isoko_Customer_Segmentation.ipynb)
- [Question 2 notebook (`Q2_Rwanda_Energy_Segmentation.ipynb`)](./Q2_Rwanda_Energy_Segmentation.ipynb)
- [Question 1 dataset (`isoko_customers.csv`)](./isoko_customers.csv)
- [Question 2 simulated dataset (`q2_rwanda_energy_sites_simulated.csv`)](./q2_rwanda_energy_sites_simulated.csv)

## Deploying on Render

Run locally:
```bash
pip install -r requirements.txt
python server.py
```

Deploy on Render (`render.com`):
1. Push this folder to a GitHub repository.
2. On Render, click **New +** → **Web Service** and connect your GitHub repository.
3. Set **Build Command** to `pip install -r requirements.txt`.
4. Set **Start Command** to `gunicorn server:app`.
5. Click **Create Web Service**.

# Customer Segmentation Using Machine Learning

A customer analytics project that uses the **Online Retail II** transaction dataset to group customers by purchasing behaviour and translate the resulting groups into actionable marketing strategies. The project combines RFM feature engineering, outlier handling, unsupervised clustering, model evaluation, and a Streamlit prediction app.

## Project objective

The goal is to move beyond one-size-fits-all marketing by identifying customers with similar purchasing patterns. The final solution provides **seven actionable customer segments**:

- Four machine-learning segments produced by the selected K-Means model.
- Three additional rule-based segments assigned to customers whose spending and/or purchase frequency fall outside the IQR limits.

## Dataset

**Dataset:** Online Retail II — `Year 2009-2010` worksheet  
**Source:** [UCI Machine Learning Repository – Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)  
**Original worksheet size:** 525,461 transaction rows and 8 columns. After the documented cleaning steps, 399,566 transaction rows remain (76.04% retention). These transactions represent 4,285 customers; 3,810 regular customers are used for clustering, while 475 IQR outliers are assigned to the three rule-based segments.

The dataset contains transactions from a UK-based online retailer. Each row represents an invoice line / product transaction. Although the source workbook contains two yearly worksheets, this project uses only `Year 2009-2010` to keep a consistent observation period.
The dataset is hosted in the repository's GitHub Releases and is loaded directly into the notebook using its release URL. No manual dataset download is required.

### Data dictionary

| Column | Description |
|---|---|
| `Invoice` | Invoice number identifying a transaction. Cancellation/invalid invoice formats are excluded during cleaning. |
| `StockCode` | Product or item code. Only the accepted product-code patterns are retained for this analysis. |
| `Description` | Product description. |
| `Quantity` | Number of units on the invoice line. Non-positive quantities are excluded. |
| `InvoiceDate` | Date and time when the invoice was generated. |
| `Price` | Unit price. Non-positive prices are excluded. |
| `Customer ID` | Customer identifier. Rows without a customer ID are excluded. |
| `Country` | Customer's country. |

## Methodology

1. **Data exploration:** inspect data types, distributions, missing customer IDs, cancellation/invalid invoices, quantities, prices, and stock codes.
2. **Data cleaning:** retain six-digit invoice IDs; keep five-digit stock codes, five-digit codes with alphabetic suffixes, and `PADS`; remove missing customer IDs and duplicate rows; remove non-positive prices and quantities.
3. **RFM feature engineering:**
   - `TotalSpent` (Monetary): sum of `Quantity × Price` per customer.
   - `Frequency`: number of unique invoices per customer.
   - `Recency`: days between the customer's latest invoice and the latest invoice date in the selected dataset.
4. **Outlier handling:** use the IQR rule on `TotalSpent` and `Frequency`. These outliers are not discarded from the business result; they are separated into rule-based segments. The regular-customer subset is used to train and evaluate the clustering models.
5. **Scaling:** apply `StandardScaler` to the three RFM features before distance-based clustering.
6. **Model experimentation:** compare K-Means, Bisecting K-Means, DBSCAN, Agglomerative Clustering, and HDBSCAN.
7. **Evaluation and interpretation:** consider Silhouette Score, Davies–Bouldin Index, cluster count, noise percentage/customer coverage, cluster size distribution, and business interpretability.
8. **Deployment:** export the selected K-Means model, scaler, feature order, IQR thresholds, segment names, and segment profiles to `customer_model.joblib` for use by the Streamlit app.

## Model comparison

The following values are reported from the project notebook. For density-based algorithms, the Silhouette and Davies–Bouldin metrics were calculated on non-noise customers only; their scores should therefore be interpreted alongside the noise percentage and customer coverage rather than compared in isolation.

| Algorithm / configuration | Clusters | Silhouette (higher is better) | Davies–Bouldin (lower is better) | Noise |
|---|---:|---:|---:|---:|
| K-Means (K=3) | 3 | 0.4587 | 0.7667 | 0% |
| **K-Means (K=4) – selected** | **4** | **0.4148** | **0.8883** | **0%** |
| Bisecting K-Means (K=2; best silhouette) | 2 | 0.4447 | 0.9239 | 0% |
| Bisecting K-Means (K=3; lowest DB among tested K) | 3 | 0.4440 | 0.7808 | 0% |
| DBSCAN (`eps=0.4`, `min_samples=6`) | 12 | 0.0457 | 2.6191 | 3.39% |
| Agglomerative (K=2, average linkage) | 2 | 0.4698 | 0.8046 | 0% |
| HDBSCAN (selected practical configuration) | 11 | 0.1603 | 1.9328 | 18.35% |

### Why K-Means with K=4 was selected

Agglomerative Clustering with K=2 achieved the highest reported Silhouette Score, and K-Means with K=3 achieved a lower Davies–Bouldin Index than K-Means with K=4. However, K-Means with K=4 was selected because the four resulting groups provided a more useful level of business detail while retaining coverage of all regular customers. The choice prioritizes actionable customer profiles and interpretability, not the best value of a single metric.

The final K-Means configuration recorded in the notebook is `n_clusters=4`, `init='k-means++'`, `n_init=10`, `max_iter=1000`, and `random_state=42`.

## Final customer segments

| Segment | Interpretation | Suggested action |
|---|---|---|
| RE-ENGAGE | Low spending, low frequency, and relatively high recency | Win-back campaigns, personalized discounts, and promotions. |
| RETAIN | Relatively low spending/frequency, but more recent activity | Loyalty rewards and personalized recommendations. |
| REWARD | Highest spending and frequency, with recent activity | VIP benefits, exclusive offers, and early access. |
| HIGH-VALUE REGULARS | Relatively high spending and frequency | Loyalty incentives and personalized product recommendations. |
| PAMPER | Unusually high total spending (Monetary outlier) | Premium services and personalized high-value offers. |
| UPSELL | Unusually high purchase frequency (Frequency outlier) | Bundles, cross-selling, and volume discounts. |
| DELIGHT | Both unusually high spending and frequency | VIP programs, exclusive gifts, and priority support. |

The negative IDs used internally for `PAMPER`, `UPSELL`, and `DELIGHT` are business-rule labels based on IQR outlier detection; they are not clusters generated by DBSCAN or HDBSCAN.

## Streamlit application

The app accepts three customer values:

- **Total Spending (£):** customer's total spending.
- **Purchase Frequency:** number of purchases/invoices.
- **Recency (Days):** days since the customer's last purchase.

It applies the saved IQR thresholds first. If spending and/or frequency are outliers, it assigns the corresponding rule-based segment. Otherwise, it scales the RFM values with the saved scaler and predicts a cluster using the saved K-Means model. The app then displays the segment, the segmentation method, a recommended business strategy, and the segment's average RFM profile for comparison.

### Project structure

Keep these files in the same project directory:

```text
Online-Retail/
├── customer_segmentation.ipynb
├── app.py
├── customer_model.joblib
├── requirements.txt
└── README.md
```

### Setup and run locally

1. Clone or download the repository and open a terminal in the project folder.
2. (Recommended) Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Confirm that `customer_model.joblib` is beside `app.py`.
5. Start the application:
   ```bash
   streamlit run app.py
   ```
6. Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser.

### Model artifact

`customer_model.joblib` is a serialized dictionary containing:

- `model`: fitted four-cluster K-Means estimator.
- `scaler`: fitted `StandardScaler`.
- `features`: expected feature order (`TotalSpent`, `Frequency`, `Recency`).
- `thresholds`: IQR lower/upper limits for `TotalSpent` and `Frequency`.
- `cluster_names`: mapping from cluster/rule IDs to the seven segment names.
- `segment_profiles`: average RFM values for each named segment.
- `sklearn_version`: scikit-learn version used when exporting the artifact.

Use a compatible scikit-learn version when loading a joblib artifact. Pickle/joblib files are version-sensitive and should only be loaded from a trusted source.

## Notes and limitations

- The app predicts segments from aggregated RFM values; it does not accept raw transaction rows or calculate RFM from an uploaded invoice file.
- The app's spending input is labelled in GBP (£), consistent with the dataset's UK retail context.
- The model comparison includes different clustering approaches and, for DBSCAN/HDBSCAN, different treatment of noise. Their evaluation metrics are not perfectly like-for-like.
- The project is an analytical segmentation prototype. Business recommendations are suggested actions, not measured causal outcomes.

## Acknowledgements

Dataset: [Online Retail II – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
Or
use our release to import directly from our github repo : [Online-Retail Release](https://github.com/Malak-Abdulhamid/Online-Retail/releases/download/v1.0/online_retail_II.xlsx)

# Healthcare Insurance Analytics & Provider Audit Prioritization

**Portfolio project by Hari Priya Kandula** | Python • SQL • SQLite • Machine Learning • Databricks • PySpark • Delta Lake • Power BI

## Project overview

This project examines healthcare insurance claims to understand reimbursement patterns, identify billing characteristics associated with potential provider fraud, and prioritize providers for further review. It combines a local analytics workflow with a separate cloud data engineering demonstration and an interactive business intelligence report.

The objective is to support audit teams in deciding where to investigate—not to determine whether a provider has committed fraud.

## Dataset

Source: [Healthcare Provider Fraud Detection Analysis — Kaggle](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis).

The eight source CSV files include provider-level labels, beneficiary records, inpatient claims and outpatient claims, separated into labeled training and unlabeled testing datasets.

| Dataset | Labeled training | Unlabeled testing |
|---|---:|---:|
| Providers | 5,410 | 1,353 |
| Beneficiaries | 138,556 | 63,968 |
| Inpatient claims | 40,474 | 9,551 |
| Outpatient claims | 517,737 | 125,841 |
| **Total claims** | **558,211** | **135,392** |

Across both datasets, there were 693,603 unique claims. The provider sets did not overlap, although beneficiary identifiers could appear in both datasets. The claim-level analysis and Power BI report use the labeled training dataset.

## What I built

### Data preparation and SQL analytics

- Checked duplicate records, key uniqueness, missing values, date sequences, reimbursement amounts and relationships between tables.
- Preserved medical codes as strings, retained missing death dates and created a missing-deductible indicator instead of treating an unknown deductible as zero.
- Combined inpatient and outpatient claims, joined beneficiary information and engineered claim duration, length of stay, age at claim and reporting periods.
- Aggregated claims into provider-level billing and utilization features.
- Built a SQLite analytical database with a claims fact table and provider/date dimensions, validated foreign keys and reconciled claim counts and reimbursement totals.
- Used SQL aggregations, common table expressions and window functions to analyze provider service mix, monthly reimbursement and billing patterns.

### Key business findings

| Measure | Result |
|---|---:|
| Training claim count | 558,211 |
| Total training reimbursement | $556,543,140 |
| Inpatient share of claims | 7.25% |
| Inpatient share of reimbursement | 73.36% |
| Providers labeled as potential fraud | 506 of 5,410 (9.35%) |
| Reimbursement associated with flagged providers | $295,681,120 (53.13%) |

Inpatient care represented a small proportion of claim volume but a large proportion of reimbursement. Providers with potential-fraud labels also had substantially higher median claim volume and reimbursement than other providers. These patterns support targeted billing review, but high reimbursement by itself does not establish fraud. Service type and legitimate differences in case complexity must be considered.

### Provider review model

I built provider-level models using nine billing and utilization features, excluding provider identifiers and patient demographics. A stratified 80/20 split separated development (4,328 providers) from an internal holdout (1,082 providers). Five-fold cross-validation on the development set compared a baseline, logistic regression and random forest.

| Model | Mean ROC AUC | Mean average precision |
|---|---:|---:|
| Baseline | 0.5000 | 0.0936 |
| Logistic regression | 0.9319 | **0.6849** |
| Random forest | **0.9340** | 0.6724 |

Logistic regression was selected for its higher mean average precision. The review threshold of approximately 0.7923 was chosen using development-fold predictions to balance precision and recall.

**Internal holdout results**

| Metric | Result |
|---|---:|
| Accuracy | 92.98% |
| Precision | 60.16% |
| Recall | 73.27% |
| F1 score | 66.07% |
| ROC AUC | 0.9540 |
| Average precision | 0.7411 |

The model selected 123 of 1,082 holdout providers for review, including 74 of the 101 providers carrying the potential-fraud label. The flagged-provider rate among selected providers was 60.16%, compared with 9.33% overall, a 6.45× review lift. The model also selected 49 providers without a flag and missed 27 with a flag.

A separate set of 1,353 unlabeled Kaggle test providers was scored, with 139 selected for review. Because those providers have no available target labels, their predictive accuracy cannot be measured.

### Databricks / PySpark data engineering demonstration

A separate Databricks notebook uses **synthetic claims** to demonstrate a Bronze–Silver–Gold architecture with Delta tables. The synthetic data are not the Kaggle claims used above.

```mermaid
flowchart LR
    A[Synthetic CSV source] --> B[Bronze: raw ingestion]
    B --> C[Silver: typed and validated claims]
    B --> Q[Quarantine: invalid records after deduplication]
    C --> G[Gold: monthly and provider summaries]
    C --> D[Data quality checks]
    G --> D
```

| Pipeline measure | Result |
|---|---:|
| Raw synthetic records | 100,100 |
| Exact duplicate records removed | 100 |
| Invalid records quarantined | 100 |
| Valid Silver records | 99,900 |
| Gold reimbursement | $118,007,136 |
| Reconciliation difference | 0 |
| Quality checks passed | 6 of 6 |

The notebook demonstrates CSV ingestion into a managed volume, ingestion metadata, schema conversion, deduplication, validation, quarantine, Delta storage, aggregation and automated reconciliation. It runs in a Databricks workspace using the `workspace.healthcare_analytics_demo` schema. It is a full-refresh demonstration, not a deployed production or incremental pipeline.

### Power BI report

The two-page report turns the local analytical outputs into business-facing visuals:

- **Healthcare Claims Overview:** claim count, total and average reimbursement, claims and reimbursement by service type, and reimbursement over time.
- **Provider Audit Analysis:** distribution of potential-fraud labels, reimbursement by service mix and flag status, and model performance on the internal holdout.

The report uses aggregated CSV exports, not the synthetic cloud pipeline.

## Recommended business actions

- Use provider scores to prioritize limited investigative resources, while retaining human review and an appeal or correction process.
- Compare billing patterns among providers offering similar services; unusually large reimbursement may reflect legitimate inpatient activity.
- Monitor claim volume, reimbursement and review outcomes, and validate the model prospectively before relying on its scores in operational decisions.

## Repository files

| File | Purpose |
|---|---|
| `Healthcare_Claims_Analytics_Portable.py` | Local Python analytics, SQLite database creation, model fitting and Power BI export |
| `Healthcare_Claims_ETL_Pipeline.ipynb` | Databricks/PySpark synthetic ETL demonstration |
| `Healthcare_Insurance_Analytics.pbix` | Power BI report |
### Dashboard Preview

**Healthcare Claims Overview**

![Claims Overview](Dashboard_Screenshots/Healthcare_Claims_Overview.png)

**Provider Audit Analysis**

![Provider Audit Analysis](Dashboard_Screenshots/Provider_Audit_Analysis.png)

## Reproduce the project

1. Download and extract the eight Kaggle CSV files into a local folder named `data`.
2. Install Python 3.10 or a compatible newer version and the required packages:

   ```bash
   python -m pip install pandas numpy scikit-learn
   ```

3. From the repository folder, run:

   ```bash
   python Healthcare_Claims_Analytics_Portable.py --data-dir data
   ```

   The script creates or refreshes these generated files in `outputs/`:

   - `Healthcare_Analytics.db`
   - `PowerBI/Claims_Analytics.csv`
   - `PowerBI/Provider_Analytics.csv`
   - `PowerBI/Model_Performance.csv`

   Run using the same data and comparable dependency versions to reproduce the reported metrics. The portable script has been syntax-checked and smoke-tested using synthetic inputs; the listed Kaggle metrics are from the original analysis execution.

4. Open the PBIX in Power BI Desktop. If refreshing on another computer, update the three CSV source paths in Power Query to the generated files.
5. Import the ETL notebook into Databricks and run it with permissions to create the demo schema, managed volume and Delta tables. The notebook generates its own fictional claims; it does not require the Kaggle files. Adjust the catalog and volume path if necessary. It overwrites its named demonstration tables and source files on reruns.

Raw datasets and generated claim-level databases should remain local and are not needed in the public repository.

## Limitations

- The records describe historical claims from 2008–2009; the model was not validated on recent claims or another insurer.
- Potential-fraud labels are not confirmed fraud determinations. Reimbursement associated with flagged providers is not a measure of fraud loss.
- The internal holdout was separated for modeling, but exploratory analysis of labeled data took place before the split. The result is not an independent external validation.
- Class weighting and threshold selection support review prioritization; scores are not calibrated estimates of individual fraud probability.
- The Databricks demonstration uses synthetic data and does not constitute a production deployment or compliance assessment.

## Author

Hari Priya Kandula | Master's in Data Analytics

[GitHub](https://github.com/Haripriyakandula) · [LinkedIn](https://www.linkedin.com/in/haripriya-kandula-7b7092252/)

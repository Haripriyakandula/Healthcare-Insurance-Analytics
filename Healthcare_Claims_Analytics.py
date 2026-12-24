#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import libraries for data analysis

import pandas as pd
import numpy as np
import os

print("Libraries imported successfully")


# In[2]:


# Identify the current project directory

print(os.getcwd())

# Display available CSV files

print([file for file in os.listdir() if file.endswith(".csv")])


# In[6]:


import os

os.chdir(r"C:\Users\dell\Downloads\health")
print(os.getcwd())
print(os.listdir())


# In[7]:


# Loading training datasets for healthcare claims analysis

train_provider = pd.read_csv("Train-1542865627584.csv")

train_beneficiary = pd.read_csv("Train_Beneficiarydata-1542865627584.csv")

train_inpatient = pd.read_csv("Train_Inpatientdata-1542865627584.csv")

train_outpatient = pd.read_csv("Train_Outpatientdata-1542865627584.csv")


# In[8]:


# Loading independent testing datasets

test_provider = pd.read_csv("Test-1542969243754.csv")

test_beneficiary = pd.read_csv("Test_Beneficiarydata-1542969243754.csv")

test_inpatient = pd.read_csv("Test_Inpatientdata-1542969243754.csv")

test_outpatient = pd.read_csv("Test_Outpatientdata-1542969243754.csv")


# In[9]:


# Checking the number of rows and columns in each dataset

print("Training datasets:")
print("Provider:", train_provider.shape)
print("Beneficiary:", train_beneficiary.shape)
print("Inpatient:", train_inpatient.shape)
print("Outpatient:", train_outpatient.shape)

print("\nTesting datasets:")
print("Provider:", test_provider.shape)
print("Beneficiary:", test_beneficiary.shape)
print("Inpatient:", test_inpatient.shape)
print("Outpatient:", test_outpatient.shape)


# In[10]:


# Examining dataset attributes to understand healthcare
# information and identify relationships between datasets.

print("Provider attributes:")
print(train_provider.columns.tolist())

print("\nBeneficiary attributes:")
print(train_beneficiary.columns.tolist())

print("\nInpatient attributes:")
print(train_inpatient.columns.tolist())

print("\nOutpatient attributes:")
print(train_outpatient.columns.tolist())


# In[11]:


# Checking for duplicate records before data integration

print("Training datasets:")

print("Provider:", train_provider.duplicated().sum())

print("Beneficiary:", train_beneficiary.duplicated().sum())

print("Inpatient:", train_inpatient.duplicated().sum())

print("Outpatient:", train_outpatient.duplicated().sum())

print("\nTesting datasets:")

print("Provider:", test_provider.duplicated().sum())

print("Beneficiary:", test_beneficiary.duplicated().sum())

print("Inpatient:", test_inpatient.duplicated().sum())

print("Outpatient:", test_outpatient.duplicated().sum())


# In[12]:


# Checking identifier uniqueness to establish reliable
# relationships between healthcare datasets.

print("Training datasets:")

print("Duplicate Provider IDs:",
      train_provider["Provider"].duplicated().sum())

print("Duplicate Beneficiary IDs:",
      train_beneficiary["BeneID"].duplicated().sum())

print("Duplicate Inpatient Claim IDs:",
      train_inpatient["ClaimID"].duplicated().sum())

print("Duplicate Outpatient Claim IDs:",
      train_outpatient["ClaimID"].duplicated().sum())

print("\nTesting datasets:")

print("Duplicate Provider IDs:",
      test_provider["Provider"].duplicated().sum())

print("Duplicate Beneficiary IDs:",
      test_beneficiary["BeneID"].duplicated().sum())

print("Duplicate Inpatient Claim IDs:",
      test_inpatient["ClaimID"].duplicated().sum())

print("Duplicate Outpatient Claim IDs:",
      test_outpatient["ClaimID"].duplicated().sum())


# In[13]:


# Examining missing values across training datasets

print("Provider missing values:")
print(train_provider.isna().sum())

print("\nBeneficiary missing values:")
print(train_beneficiary.isna().sum())

print("\nInpatient missing values:")
print(train_inpatient.isna().sum())

print("\nOutpatient missing values:")
print(train_outpatient.isna().sum())


# In[14]:


# Identifying missing attributes in testing datasets

print("Provider:")
print(test_provider.isna().sum())

print("\nBeneficiary:")
print(test_beneficiary.isna().sum().loc[
    lambda x: x > 0
])

print("\nInpatient:")
print(test_inpatient.isna().sum().loc[
    lambda x: x > 0
])

print("\nOutpatient:")
print(test_outpatient.isna().sum().loc[
    lambda x: x > 0
])


# In[15]:


# Examining data types before transforming healthcare records

print("Provider data types:")
print(train_provider.dtypes)

print("\nBeneficiary data types:")
print(train_beneficiary.dtypes)

print("\nInpatient data types:")
print(train_inpatient.dtypes)

print("\nOutpatient data types:")
print(train_outpatient.dtypes)


# In[16]:


# Defining medical code attributes as string values

medical_code_types = {}

for column in train_inpatient.columns:
    if "Diagnosis" in column or "Procedure" in column:
        medical_code_types[column] = "string"


# In[17]:


# Preserving original medical code formats during data loading

train_inpatient = pd.read_csv(
    "Train_Inpatientdata-1542865627584.csv",
    dtype=medical_code_types
)

train_outpatient = pd.read_csv(
    "Train_Outpatientdata-1542865627584.csv",
    dtype=medical_code_types
)

test_inpatient = pd.read_csv(
    "Test_Inpatientdata-1542969243754.csv",
    dtype=medical_code_types
)

test_outpatient = pd.read_csv(
    "Test_Outpatientdata-1542969243754.csv",
    dtype=medical_code_types
)


# In[18]:


# Verifying medical code formats and retained observations

print(train_inpatient[medical_code_types.keys()].dtypes)

print("\nSample procedure codes:")
print(train_inpatient["ClmProcedureCode_1"].dropna().head())

print("\nDataset dimensions:")
print(train_inpatient.shape)
print(train_outpatient.shape)
print(test_inpatient.shape)
print(test_outpatient.shape)


# In[19]:


# Converting beneficiary dates into datetime format

for data in [train_beneficiary, test_beneficiary]:
    data["DOB"] = pd.to_datetime(
        data["DOB"], format="%Y-%m-%d"
    )

    data["DOD"] = pd.to_datetime(
        data["DOD"], format="%Y-%m-%d"
    )


# In[21]:


# Converting claim start and end dates consistently
# across inpatient and outpatient datasets

for data in [train_inpatient, train_outpatient,
             test_inpatient, test_outpatient]:

    data["ClaimStartDt"] = pd.to_datetime(
        data["ClaimStartDt"], format="%Y-%m-%d"
    )

    data["ClaimEndDt"] = pd.to_datetime(
        data["ClaimEndDt"], format="%Y-%m-%d"
    )


# In[22]:


# Converting hospital admission and discharge dates

for data in [train_inpatient, test_inpatient]:

    data["AdmissionDt"] = pd.to_datetime(
        data["AdmissionDt"], format="%Y-%m-%d"
    )

    data["DischargeDt"] = pd.to_datetime(
        data["DischargeDt"], format="%Y-%m-%d"
    )


# In[23]:


# Confirming successful date conversion

print(train_beneficiary[["DOB", "DOD"]].dtypes)

print(train_inpatient[
    ["ClaimStartDt", "ClaimEndDt",
     "AdmissionDt", "DischargeDt"]
].dtypes)

print(train_outpatient[
    ["ClaimStartDt", "ClaimEndDt"]
].dtypes)

print("\nMissing death dates:")
print("Training:", train_beneficiary["DOD"].isna().sum())
print("Testing:", test_beneficiary["DOD"].isna().sum())


# In[24]:


# Validating beneficiary date consistency

print("Training death dates before birth:",
      (train_beneficiary["DOD"] < train_beneficiary["DOB"]).sum())

print("Testing death dates before birth:",
      (test_beneficiary["DOD"] < test_beneficiary["DOB"]).sum())


# In[25]:


# Identifying claims with invalid date sequences

print("Training inpatient:",
      (train_inpatient["ClaimEndDt"] <
       train_inpatient["ClaimStartDt"]).sum())

print("Training outpatient:",
      (train_outpatient["ClaimEndDt"] <
       train_outpatient["ClaimStartDt"]).sum())

print("Testing inpatient:",
      (test_inpatient["ClaimEndDt"] <
       test_inpatient["ClaimStartDt"]).sum())

print("Testing outpatient:",
      (test_outpatient["ClaimEndDt"] <
       test_outpatient["ClaimStartDt"]).sum())


# In[26]:


# Checking hospital admission and discharge consistency

print("Training invalid hospital stays:",
      (train_inpatient["DischargeDt"] <
       train_inpatient["AdmissionDt"]).sum())

print("Testing invalid hospital stays:",
      (test_inpatient["DischargeDt"] <
       test_inpatient["AdmissionDt"]).sum())


# In[27]:


# Examining financial attributes across claims datasets

claim_datasets = {
    "Training Inpatient": train_inpatient,
    "Training Outpatient": train_outpatient,
    "Testing Inpatient": test_inpatient,
    "Testing Outpatient": test_outpatient
}

financial_columns = [
    "InscClaimAmtReimbursed",
    "DeductibleAmtPaid"
]

for name, data in claim_datasets.items():

    print("\n", name)

    print(data[financial_columns].describe().round(2))


# In[28]:


# Identifying unusual financial values

for name, data in claim_datasets.items():

    print("\n", name)

    print("Negative values:")
    print((data[financial_columns] < 0).sum())

    print("Zero values:")
    print((data[financial_columns] == 0).sum())


# In[29]:


# Investigating missing inpatient deductibles
# in relation to claim reimbursement

for name, data in [
    ("Training Inpatient", train_inpatient),
    ("Testing Inpatient", test_inpatient)
]:

    print("\n", name)

    print(pd.crosstab(
        data["DeductibleAmtPaid"].isna(),
        data["InscClaimAmtReimbursed"] == 0,
        rownames=["Deductible Missing"],
        colnames=["Zero Reimbursement"]
    ))


# In[30]:


# Creating an indicator for missing deductible information
# without changing the original financial amounts

for data in claim_datasets.values():

    data["DeductibleMissing"] = (
        data["DeductibleAmtPaid"].isna().astype(int)
    )


# In[31]:


# Confirming that missing deductible records
# are correctly identified

for name, data in claim_datasets.items():

    print("\n", name)
    print(data["DeductibleMissing"].value_counts())


# In[33]:


# Validating relationships between claims,
# beneficiaries and healthcare providers

relationships = [
    ("Training Inpatient", train_inpatient,
     train_beneficiary, train_provider),

    ("Training Outpatient", train_outpatient,
     train_beneficiary, train_provider),

    ("Testing Inpatient", test_inpatient,
     test_beneficiary, test_provider),

    ("Testing Outpatient", test_outpatient,
     test_beneficiary, test_provider)
]

for name, claims, beneficiaries, providers in relationships:

    print("\n", name)

    print("Unmatched beneficiaries:",
          (~claims["BeneID"].isin(
              beneficiaries["BeneID"]
          )).sum())

    print("Unmatched providers:",
          (~claims["Provider"].isin(
              providers["Provider"]
          )).sum())


# In[34]:


# Checking provider overlap between training and testing

print("Overlapping providers:",
      train_provider["Provider"].isin(
          test_provider["Provider"]
      ).sum())

# Checking beneficiary overlap

print("Overlapping beneficiaries:",
      train_beneficiary["BeneID"].isin(
          test_beneficiary["BeneID"]
      ).sum())


# In[35]:


# Checking claim identifier uniqueness across all claim datasets

all_claim_ids = pd.concat([
    train_inpatient["ClaimID"],
    train_outpatient["ClaimID"],
    test_inpatient["ClaimID"],
    test_outpatient["ClaimID"]
], ignore_index=True)

print("Total claim records:", len(all_claim_ids))

print("Unique claim identifiers:", all_claim_ids.nunique())

print("Repeated claim identifiers:", all_claim_ids.duplicated().sum())


# In[36]:


# Combining training claims while preserving service types

train_claims = pd.concat([
    train_inpatient.assign(ClaimType="Inpatient"),
    train_outpatient.assign(ClaimType="Outpatient")
], ignore_index=True)


# In[37]:


# Combining testing claims using the same approach

test_claims = pd.concat([
    test_inpatient.assign(ClaimType="Inpatient"),
    test_outpatient.assign(ClaimType="Outpatient")
], ignore_index=True)


# In[38]:


# Verifying that all original claims are retained

print("Training dimensions:", train_claims.shape)
print(train_claims["ClaimType"].value_counts())

print("\nTesting dimensions:", test_claims.shape)
print(test_claims["ClaimType"].value_counts())

print("\nDuplicate training claims:",
      train_claims["ClaimID"].duplicated().sum())

print("Duplicate testing claims:",
      test_claims["ClaimID"].duplicated().sum())


# In[39]:


# Selecting beneficiary attributes for healthcare analysis

beneficiary_columns = [
    "BeneID",
    "DOB",
    "Gender",
    "Race",
    "State",
    "County"
]


# In[40]:


# Integrating beneficiary information with training claims

train_claims_enriched = train_claims.merge(
    train_beneficiary[beneficiary_columns],
    on="BeneID",
    how="left",
    validate="many_to_one"
)

# Applying the same integration to testing claims

test_claims_enriched = test_claims.merge(
    test_beneficiary[beneficiary_columns],
    on="BeneID",
    how="left",
    validate="many_to_one"
)


# In[41]:


# Confirming that joining beneficiary information
# does not increase claim counts or reimbursement totals

print("Training dimensions:", train_claims_enriched.shape)
print("Testing dimensions:", test_claims_enriched.shape)

print("\nTraining reimbursement difference:",
      train_claims_enriched["InscClaimAmtReimbursed"].sum() -
      train_claims["InscClaimAmtReimbursed"].sum())

print("Testing reimbursement difference:",
      test_claims_enriched["InscClaimAmtReimbursed"].sum() -
      test_claims["InscClaimAmtReimbursed"].sum())


# In[42]:


# Calculating claim duration and hospitalization length

for data in [train_claims_enriched, test_claims_enriched]:

    data["ClaimDuration"] = (
        data["ClaimEndDt"] - data["ClaimStartDt"]
    ).dt.days

    data["LengthOfStay"] = (
        data["DischargeDt"] - data["AdmissionDt"]
    ).dt.days


# In[43]:


# Creating time-based attributes for trend analysis

for data in [train_claims_enriched, test_claims_enriched]:

    data["ClaimYear"] = data["ClaimStartDt"].dt.year

    data["ClaimMonth"] = data["ClaimStartDt"].dt.month

    data["YearMonth"] = (
        data["ClaimStartDt"].dt.strftime("%Y-%m")
    )


# In[44]:


print("Training claims:")

print(train_claims_enriched[
    ["ClaimDuration", "LengthOfStay"]
].describe())

print("\nTesting claims:")

print(test_claims_enriched[
    ["ClaimDuration", "LengthOfStay"]
].describe())

print("\nAvailable claim years:")
print(train_claims_enriched["ClaimYear"].value_counts())


# In[45]:


# Calculating beneficiary age based on the recorded
# birth date and claim start date

for data in [train_claims_enriched, test_claims_enriched]:

    claim_date = data["ClaimStartDt"]
    birth_date = data["DOB"]

    birthday_pending = (
        (claim_date.dt.month < birth_date.dt.month) |
        (
            (claim_date.dt.month == birth_date.dt.month) &
            (claim_date.dt.day < birth_date.dt.day)
        )
    )

    data["AgeAtClaim"] = (
        claim_date.dt.year - birth_date.dt.year -
        birthday_pending.astype(int)
    )


# In[46]:


# Examining age distributions and unusual age values

for name, data in [
    ("Training", train_claims_enriched),
    ("Testing", test_claims_enriched)
]:

    print("\n", name)
    print(data["AgeAtClaim"].describe())

    print("Negative ages:",
          (data["AgeAtClaim"] < 0).sum())

    print("Ages over 120:",
          (data["AgeAtClaim"] > 120).sum())

    print("Missing ages:",
          data["AgeAtClaim"].isna().sum())


# In[47]:


# Categorizing beneficiaries by age at the time of a claim

for data in [train_claims_enriched, test_claims_enriched]:

    data["AgeGroup"] = pd.cut(
        data["AgeAtClaim"],
        bins=[0, 64, 74, 84, np.inf],
        labels=["Under 65", "65-74", "75-84", "85+"],
        include_lowest=True
    )


# In[48]:


# Analyzing claim volume and reimbursement by age group

age_group_analysis = train_claims_enriched.groupby(
    "AgeGroup", observed=True
).agg(
    Total_Claims=("ClaimID", "count"),
    Unique_Beneficiaries=("BeneID", "nunique"),
    Total_Reimbursement=("InscClaimAmtReimbursed", "sum"),
    Average_Reimbursement=("InscClaimAmtReimbursed", "mean")
)

print(age_group_analysis.round(2))


# In[49]:


# Analyzing financial performance and healthcare
# utilization across claim types

claim_type_analysis = train_claims_enriched.groupby(
    "ClaimType"
).agg(
    Total_Claims=("ClaimID", "count"),
    Unique_Beneficiaries=("BeneID", "nunique"),
    Total_Reimbursement=("InscClaimAmtReimbursed", "sum"),
    Average_Reimbursement=("InscClaimAmtReimbursed", "mean"),
    Median_Reimbursement=("InscClaimAmtReimbursed", "median")
)

# Calculating claim volume contribution

claim_type_analysis["Claim_Percentage"] = (
    claim_type_analysis["Total_Claims"] /
    claim_type_analysis["Total_Claims"].sum() * 100
)

# Calculating reimbursement contribution

claim_type_analysis["Reimbursement_Percentage"] = (
    claim_type_analysis["Total_Reimbursement"] /
    claim_type_analysis["Total_Reimbursement"].sum() * 100
)

print(claim_type_analysis.round(2).T)


# In[50]:


# Examining provider-level potential fraud distribution

provider_fraud_summary = (
    train_provider["PotentialFraud"].value_counts()
    .rename_axis("PotentialFraud")
    .reset_index(name="Providers")
)

provider_fraud_summary["Percentage"] = (
    provider_fraud_summary["Providers"] /
    len(train_provider) * 100
)

print(provider_fraud_summary.round(2))


# In[51]:


# Summarizing billing activity for each healthcare provider

def create_provider_summary(data):

    return data.groupby("Provider").agg(
        Total_Claims=("ClaimID", "count"),
        Unique_Beneficiaries=("BeneID", "nunique"),
        Total_Reimbursement=("InscClaimAmtReimbursed", "sum"),
        Average_Reimbursement=("InscClaimAmtReimbursed", "mean"),
        Maximum_Reimbursement=("InscClaimAmtReimbursed", "max"),
        Average_Claim_Duration=("ClaimDuration", "mean"),
        Missing_Deductibles=("DeductibleMissing", "sum")
    ).reset_index()


# In[52]:


# Applying consistent aggregation to both datasets

train_provider_summary = create_provider_summary(
    train_claims_enriched
)

test_provider_summary = create_provider_summary(
    test_claims_enriched
)

print("Training dimensions:", train_provider_summary.shape)
print("Testing dimensions:", test_provider_summary.shape)

print(train_provider_summary.head().to_string(index=False))


# In[53]:


# Calculating inpatient and outpatient claim counts
# for each healthcare provider

def create_service_summary(data):

    service_summary = pd.crosstab(
        data["Provider"],
        data["ClaimType"]
    )

    service_summary = service_summary.reindex(
        columns=["Inpatient", "Outpatient"],
        fill_value=0
    )

    return service_summary.rename(columns={
        "Inpatient": "Inpatient_Claims",
        "Outpatient": "Outpatient_Claims"
    }).reset_index()


# In[54]:


# Integrating service counts with provider summaries

train_provider_summary = train_provider_summary.merge(
    create_service_summary(train_claims_enriched),
    on="Provider",
    validate="one_to_one"
)

test_provider_summary = test_provider_summary.merge(
    create_service_summary(test_claims_enriched),
    on="Provider",
    validate="one_to_one"
)


# In[55]:


# Creating additional provider-level indicators

for data in [train_provider_summary, test_provider_summary]:

    data["Inpatient_Claim_Percentage"] = (
        data["Inpatient_Claims"] /
        data["Total_Claims"] * 100
    )

    data["Claims_Per_Beneficiary"] = (
        data["Total_Claims"] /
        data["Unique_Beneficiaries"]
    )

    print("\nProvider dimensions:", data.shape)

    print("Inconsistent claim totals:",
          (data["Inpatient_Claims"] +
           data["Outpatient_Claims"] !=
           data["Total_Claims"]).sum())


# In[56]:


# Integrating provider billing features
# with the training classification target

train_provider_analysis = train_provider_summary.merge(
    train_provider,
    on="Provider",
    how="left",
    validate="one_to_one"
)


# In[57]:


# Confirming provider counts and label completeness

print("Training dimensions:",
      train_provider_analysis.shape)

print("\nMissing labels:",
      train_provider_analysis["PotentialFraud"].isna().sum())

print("\nPotential fraud distribution:")
print(train_provider_analysis["PotentialFraud"].value_counts())

# Verifying total reimbursement after aggregation

print("\nReimbursement difference:",
      train_provider_analysis["Total_Reimbursement"].sum() -
      train_claims["InscClaimAmtReimbursed"].sum())

print("\nClaim count difference:",
      train_provider_analysis["Total_Claims"].sum() -
      len(train_claims))


# In[58]:


# Selecting provider billing characteristics for comparison

comparison_columns = [
    "Total_Claims",
    "Unique_Beneficiaries",
    "Total_Reimbursement",
    "Average_Reimbursement",
    "Maximum_Reimbursement",
    "Average_Claim_Duration",
    "Inpatient_Claim_Percentage",
    "Claims_Per_Beneficiary"
]


# In[59]:


# Comparing median billing characteristics

provider_comparison = train_provider_analysis.groupby(
    "PotentialFraud"
)[comparison_columns].median().T

print(provider_comparison.round(2))


# In[60]:


# Calculating average billing characteristics

provider_mean_comparison = train_provider_analysis.groupby(
    "PotentialFraud"
)[comparison_columns].mean().T

print(provider_mean_comparison.round(2))


# In[61]:


# Categorizing providers based on their service mix

train_provider_analysis["ServiceMix"] = np.select(
    [
        train_provider_analysis["Inpatient_Claims"] == 0,
        train_provider_analysis["Outpatient_Claims"] == 0
    ],
    [
        "Outpatient Only",
        "Inpatient Only"
    ],
    default="Mixed Services"
)


# In[62]:


# Comparing billing characteristics among providers
# with similar service types

service_comparison = train_provider_analysis.groupby(
    ["ServiceMix", "PotentialFraud"]
).agg(
    Providers=("Provider", "count"),
    Median_Claims=("Total_Claims", "median"),
    Median_Total_Reimbursement=("Total_Reimbursement", "median"),
    Median_Average_Reimbursement=("Average_Reimbursement", "median")
)

print(service_comparison.round(2).to_string())


# In[63]:


# Creating a local healthcare analytics database

import sqlite3

conn = sqlite3.connect("Healthcare_Analytics.db")

print("Database created successfully")

print(os.path.abspath("Healthcare_Analytics.db"))


# In[64]:


# Selecting relevant attributes for SQL analytics

claim_columns = [
    "ClaimID", "BeneID", "Provider", "ClaimType",
    "ClaimStartDt", "ClaimEndDt",
    "InscClaimAmtReimbursed", "DeductibleAmtPaid",
    "DeductibleMissing", "ClaimDuration",
    "LengthOfStay", "YearMonth",
    "AgeGroup", "State"
]

staging_claims = train_claims_enriched[claim_columns].copy()

# Standardizing dates for SQL reporting

for column in ["ClaimStartDt", "ClaimEndDt"]:

    staging_claims[column] = (
        staging_claims[column].dt.strftime("%Y-%m-%d")
    )

# Loading prepared claim records into SQLite

staging_claims.to_sql(
    "stg_claims",
    conn,
    if_exists="replace",
    index=False,
    chunksize=10000
)


# In[65]:


# Loading provider-level billing information

train_provider_analysis.to_sql(
    "stg_providers",
    conn,
    if_exists="replace",
    index=False
)


# In[66]:


# Verifying database record counts using SQL

print(pd.read_sql_query(
    "SELECT COUNT(*) AS Total_Claims FROM stg_claims",
    conn
))

print(pd.read_sql_query(
    "SELECT COUNT(*) AS Total_Providers FROM stg_providers",
    conn
))


# In[67]:


# Creating a provider dimension with a unique primary key

conn.execute("""
CREATE TABLE IF NOT EXISTS dim_provider (
    Provider TEXT PRIMARY KEY NOT NULL,
    PotentialFraud TEXT,
    ServiceMix TEXT
)
""")

conn.execute("""
INSERT INTO dim_provider (
    Provider, PotentialFraud, ServiceMix
)
SELECT Provider, PotentialFraud, ServiceMix
FROM stg_providers
""")

conn.commit()


# In[68]:


print(pd.read_sql_query("""
SELECT
    COUNT(*) AS Total_Providers,
    COUNT(DISTINCT Provider) AS Unique_Providers
FROM dim_provider
""", conn))


# In[69]:


# Creating a calendar dimension for time-based analysis

conn.execute("""
CREATE TABLE IF NOT EXISTS dim_date (
    CalendarDate TEXT PRIMARY KEY NOT NULL,
    CalendarYear INTEGER,
    MonthNumber INTEGER,
    Quarter INTEGER,
    YearMonth TEXT
)
""")


# In[70]:


# Generating calendar dates using a recursive SQL query

conn.execute("""
WITH RECURSIVE calendar(d) AS (
    SELECT DATE(MIN(ClaimStartDt), 'start of year')
    FROM stg_claims

    UNION ALL

    SELECT DATE(d, '+1 day')
    FROM calendar
    WHERE d < (
        SELECT DATE(MAX(ClaimStartDt),
                    'start of year', '+1 year', '-1 day')
        FROM stg_claims
    )
)

INSERT INTO dim_date
SELECT
    d,
    CAST(STRFTIME('%Y', d) AS INTEGER),
    CAST(STRFTIME('%m', d) AS INTEGER),
    (CAST(STRFTIME('%m', d) AS INTEGER) - 1) / 3 + 1,
    STRFTIME('%Y-%m', d)
FROM calendar
""")

conn.commit()


# In[71]:


print(pd.read_sql_query("""
SELECT
    COUNT(*) AS Total_Dates,
    MIN(CalendarDate) AS First_Date,
    MAX(CalendarDate) AS Last_Date
FROM dim_date
""", conn))


# In[72]:


# Enabling relationship validation in SQLite

conn.execute("PRAGMA foreign_keys = ON")

# Creating the claims fact table

conn.execute("""
CREATE TABLE IF NOT EXISTS fact_claims (
    ClaimID TEXT PRIMARY KEY NOT NULL,
    BeneID TEXT NOT NULL,
    Provider TEXT NOT NULL,
    ClaimType TEXT NOT NULL,
    ClaimStartDt TEXT NOT NULL,
    ClaimEndDt TEXT NOT NULL,
    InscClaimAmtReimbursed INTEGER,
    DeductibleAmtPaid REAL,
    DeductibleMissing INTEGER,
    ClaimDuration INTEGER,
    LengthOfStay INTEGER,
    AgeGroup TEXT,
    State INTEGER,

    FOREIGN KEY (Provider)
        REFERENCES dim_provider(Provider),

    FOREIGN KEY (ClaimStartDt)
        REFERENCES dim_date(CalendarDate)
)
""")


# In[73]:


# Transferring validated claims from staging
# into the analytical fact table

conn.execute("""
INSERT INTO fact_claims
SELECT
    ClaimID,
    BeneID,
    Provider,
    ClaimType,
    ClaimStartDt,
    ClaimEndDt,
    InscClaimAmtReimbursed,
    DeductibleAmtPaid,
    DeductibleMissing,
    ClaimDuration,
    LengthOfStay,
    AgeGroup,
    State
FROM stg_claims
""")

conn.commit()


# In[74]:


print(pd.read_sql_query("""
SELECT
    COUNT(*) AS Total_Claims,
    COUNT(DISTINCT ClaimID) AS Unique_Claims,
    SUM(InscClaimAmtReimbursed) AS Total_Reimbursement
FROM fact_claims
""", conn))

print("\nForeign key violations:")
print(conn.execute("PRAGMA foreign_key_check").fetchall())


# In[75]:


# Analyzing healthcare expenditure using SQL

sql_claim_analysis = pd.read_sql_query("""
WITH claim_summary AS (
    SELECT
        ClaimType,
        COUNT(*) AS Total_Claims,
        SUM(InscClaimAmtReimbursed) AS Total_Reimbursement,
        AVG(InscClaimAmtReimbursed) AS Average_Reimbursement
    FROM fact_claims
    GROUP BY ClaimType
)

SELECT
    ClaimType,
    Total_Claims,
    Total_Reimbursement,
    ROUND(Average_Reimbursement, 2) AS Average_Reimbursement,

    ROUND(
        Total_Claims * 100.0 /
        SUM(Total_Claims) OVER (), 2
    ) AS Claim_Percentage,

    ROUND(
        Total_Reimbursement * 100.0 /
        SUM(Total_Reimbursement) OVER (), 2
    ) AS Reimbursement_Percentage

FROM claim_summary
ORDER BY Total_Reimbursement DESC
""", conn)

print(sql_claim_analysis.to_string(index=False))


# In[76]:


# Analyzing monthly reimbursement trends using SQL

monthly_analysis = pd.read_sql_query("""
WITH monthly_summary AS (
    SELECT
        d.YearMonth,
        COUNT(*) AS Total_Claims,
        SUM(f.InscClaimAmtReimbursed) AS Total_Reimbursement
    FROM fact_claims f
    INNER JOIN dim_date d
        ON f.ClaimStartDt = d.CalendarDate
    GROUP BY d.YearMonth
),

monthly_comparison AS (
    SELECT
        *,
        LAG(Total_Reimbursement) OVER (
            ORDER BY YearMonth
        ) AS Previous_Reimbursement
    FROM monthly_summary
)

SELECT
    YearMonth,
    Total_Claims,
    Total_Reimbursement,
    Previous_Reimbursement,

    ROUND(
        (Total_Reimbursement - Previous_Reimbursement)
        * 100.0 / NULLIF(Previous_Reimbursement, 0),
        2
    ) AS Reimbursement_Change_Percentage

FROM monthly_comparison
ORDER BY YearMonth
""", conn)

print(monthly_analysis.to_string(index=False))


# In[77]:


# Investigating the available claim dates within each month

reporting_period = pd.read_sql_query("""
SELECT
    d.YearMonth,
    MIN(f.ClaimStartDt) AS First_Claim_Date,
    MAX(f.ClaimStartDt) AS Last_Claim_Date,
    COUNT(DISTINCT f.ClaimStartDt) AS Observed_Days,
    COUNT(*) AS Total_Claims
FROM fact_claims f
INNER JOIN dim_date d
    ON f.ClaimStartDt = d.CalendarDate
GROUP BY d.YearMonth
ORDER BY d.YearMonth
""", conn)

print(reporting_period.to_string(index=False))


# In[78]:


# Comparing billing activity by provider service type
# and potential fraud designation

sql_provider_analysis = pd.read_sql_query("""
SELECT
    p.ServiceMix,
    p.PotentialFraud,
    COUNT(DISTINCT p.Provider) AS Total_Providers,
    COUNT(f.ClaimID) AS Total_Claims,
    SUM(f.InscClaimAmtReimbursed) AS Total_Reimbursement,

    ROUND(
        AVG(f.InscClaimAmtReimbursed), 2
    ) AS Average_Reimbursement_Per_Claim,

    ROUND(
        SUM(f.InscClaimAmtReimbursed) * 1.0 /
        COUNT(DISTINCT p.Provider), 2
    ) AS Average_Reimbursement_Per_Provider

FROM fact_claims f
INNER JOIN dim_provider p
    ON f.Provider = p.Provider

GROUP BY p.ServiceMix, p.PotentialFraud
ORDER BY p.ServiceMix, p.PotentialFraud
""", conn)

print(sql_provider_analysis.to_string(index=False))


# In[79]:


# Measuring provider-level potential fraud exposure

sql_fraud_exposure = pd.read_sql_query("""
WITH provider_totals AS (
    SELECT
        p.Provider,
        p.PotentialFraud,
        SUM(f.InscClaimAmtReimbursed) AS Reimbursement,
        COUNT(f.ClaimID) AS Claims

    FROM dim_provider p
    INNER JOIN fact_claims f
        ON p.Provider = f.Provider

    GROUP BY p.Provider, p.PotentialFraud
)

SELECT
    PotentialFraud,
    COUNT(*) AS Total_Providers,
    SUM(Claims) AS Total_Claims,
    SUM(Reimbursement) AS Total_Reimbursement,

    ROUND(
        SUM(Reimbursement) * 100.0 /
        SUM(SUM(Reimbursement)) OVER (),
        2
    ) AS Reimbursement_Percentage

FROM provider_totals
GROUP BY PotentialFraud
""", conn)

print(sql_fraud_exposure.to_string(index=False))


# In[80]:


# Selecting provider billing and service-related predictors

model_features = [
    "Total_Claims",
    "Unique_Beneficiaries",
    "Total_Reimbursement",
    "Average_Reimbursement",
    "Maximum_Reimbursement",
    "Average_Claim_Duration",
    "Missing_Deductibles",
    "Inpatient_Claim_Percentage",
    "Claims_Per_Beneficiary"
]

X = train_provider_analysis[model_features].copy()

y = train_provider_analysis["PotentialFraud"].map({
    "No": 0,
    "Yes": 1
})


# In[81]:


# Checking predictor completeness and target distribution

print("Predictor dimensions:", X.shape)

print("Missing predictor values:", X.isna().sum().sum())

print("Non-finite predictor values:",
      (~np.isfinite(X)).sum().sum())

print("\nTarget distribution:")
print(y.value_counts())


# In[82]:


# Creating stratified development and holdout datasets

from sklearn.model_selection import train_test_split

X_dev, X_holdout, y_dev, y_holdout = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# In[83]:


print("Development dimensions:", X_dev.shape)
print("Holdout dimensions:", X_holdout.shape)

print("\nDevelopment target distribution:")
print(y_dev.value_counts())

print("\nHoldout target distribution:")
print(y_holdout.value_counts())

print("\nDevelopment flagged percentage:",
      round(y_dev.mean() * 100, 2))

print("Holdout flagged percentage:",
      round(y_holdout.mean() * 100, 2))


# In[84]:


# Importing classification models and validation tools

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate


# In[85]:


# Defining models for consistent performance comparison

models = {
    "Baseline": DummyClassifier(strategy="prior"),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}


# In[86]:


# Comparing models using five-fold stratified cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model_results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring=["roc_auc", "average_precision"]
    )

    model_results.append({
        "Model": name,
        "Mean_ROC_AUC": scores["test_roc_auc"].mean(),
        "Mean_Average_Precision":
            scores["test_average_precision"].mean(),
        "AP_Std": scores["test_average_precision"].std()
    })

model_comparison = pd.DataFrame(model_results)

print(model_comparison.round(4).to_string(index=False))


# In[87]:


# Generating out-of-fold scores on development providers

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

selected_model = models["Logistic Regression"]

development_scores = cross_val_predict(
    selected_model,
    X_dev,
    y_dev,
    cv=cv,
    method="predict_proba"
)[:, 1]


# In[88]:


# Selecting a threshold that balances precision and recall

precision, recall, thresholds = precision_recall_curve(
    y_dev,
    development_scores
)

f1_scores = np.divide(
    2 * precision[:-1] * recall[:-1],
    precision[:-1] + recall[:-1],
    out=np.zeros_like(thresholds),
    where=(precision[:-1] + recall[:-1]) > 0
)

best_index = np.argmax(f1_scores)

selected_threshold = thresholds[best_index]

print("Selected threshold:", round(selected_threshold, 4))
print("Precision:", round(precision[best_index], 4))
print("Recall:", round(recall[best_index], 4))
print("F1 Score:", round(f1_scores[best_index], 4))


# In[89]:


# Fitting the selected logistic regression model

selected_model.fit(X_dev, y_dev)

# Generating scores for holdout providers

holdout_scores = selected_model.predict_proba(
    X_holdout
)[:, 1]

# Applying the previously selected threshold

holdout_predictions = (
    holdout_scores >= selected_threshold
).astype(int)


# In[90]:


# Evaluating final internal holdout performance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

holdout_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "Average Precision"
    ],
    "Value": [
        accuracy_score(y_holdout, holdout_predictions),
        precision_score(y_holdout, holdout_predictions),
        recall_score(y_holdout, holdout_predictions),
        f1_score(y_holdout, holdout_predictions),
        roc_auc_score(y_holdout, holdout_scores),
        average_precision_score(y_holdout, holdout_scores)
    ]
})

print(holdout_metrics.round(4).to_string(index=False))

print("\nConfusion Matrix:")

print(pd.DataFrame(
    confusion_matrix(y_holdout, holdout_predictions),
    index=["Actual Not Flagged", "Actual Flagged"],
    columns=["Predicted Not Flagged", "Predicted Flagged"]
))


# In[91]:


# Comparing review effectiveness against
# the overall holdout flag rate

overall_flag_rate = y_holdout.mean()

review_flag_rate = precision_score(
    y_holdout, holdout_predictions
)

review_lift = review_flag_rate / overall_flag_rate

review_percentage = holdout_predictions.mean() * 100

print("Overall flag rate:",
      round(overall_flag_rate * 100, 2))

print("Flag rate among selected providers:",
      round(review_flag_rate * 100, 2))

print("Review lift:", round(review_lift, 2))

print("Providers selected for review (%):",
      round(review_percentage, 2))


# In[92]:


# Preparing unseen provider billing information

X_kaggle_test = test_provider_summary[model_features].copy()

print("Testing dimensions:", X_kaggle_test.shape)
print("Missing values:", X_kaggle_test.isna().sum().sum())


# In[93]:


# Generating review-priority scores for unseen providers

test_provider_scores = selected_model.predict_proba(
    X_kaggle_test
)[:, 1]

test_provider_review = pd.DataFrame({
    "Provider": test_provider_summary["Provider"],
    "ReviewScore": test_provider_scores,
    "SelectedForReview": (
        test_provider_scores >= selected_threshold
    ).astype(int)
})


# In[94]:


print("Total providers scored:",
      len(test_provider_review))

print("Missing scores:",
      test_provider_review["ReviewScore"].isna().sum())

print("\nReview selection distribution:")
print(test_provider_review["SelectedForReview"].value_counts())

print("\nScore distribution:")
print(test_provider_review["ReviewScore"].describe())


# In[95]:


# Creating a folder for Power BI reporting files

os.makedirs("PowerBI", exist_ok=True)

# Preparing aggregated claim reporting data

claims_dashboard = pd.read_sql_query("""
SELECT
    d.YearMonth,
    f.ClaimType,
    f.AgeGroup,
    p.ServiceMix,
    p.PotentialFraud,
    COUNT(*) AS TotalClaims,
    SUM(f.InscClaimAmtReimbursed) AS TotalReimbursement

FROM fact_claims f

INNER JOIN dim_date d
    ON f.ClaimStartDt = d.CalendarDate

INNER JOIN dim_provider p
    ON f.Provider = p.Provider

GROUP BY
    d.YearMonth,
    f.ClaimType,
    f.AgeGroup,
    p.ServiceMix,
    p.PotentialFraud
""", conn)


# In[96]:


# Exporting aggregated analytical results to CSV

claims_dashboard.to_csv(
    "PowerBI/Claims_Analytics.csv", index=False
)

sql_provider_analysis.to_csv(
    "PowerBI/Provider_Analytics.csv", index=False
)

holdout_metrics.to_csv(
    "PowerBI/Model_Performance.csv", index=False
)

print("Dashboard files created successfully")

print(os.listdir("PowerBI"))


# In[97]:


print("Total claims:",
      claims_dashboard["TotalClaims"].sum())

print("Total reimbursement:",
      claims_dashboard["TotalReimbursement"].sum())

print("Total providers:",
      sql_provider_analysis["Total_Providers"].sum())


# In[ ]:





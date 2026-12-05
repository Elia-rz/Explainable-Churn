# Prepared customer-feature interface

Training inputs are CSV files with one row per user, a unique nonmissing `User_ID`, both `Churn` labels 0 and 1, and the 17 predictors below. Prediction needs only the predictor columns; `User_ID` is optional and is passed through for identification.

Historical spellings are preserved. The supplied synthetic data follow this interface, but all records and relationships are invented. Timing and aggregation provenance must be established separately for another dataset.

| Predictor | Type | Role |
| --- | --- | --- |
| Phone_Operator | Categorical | Prepared carrier category; demo uses invented Carrier_A/B/C |
| RFM_Level | Categorical | Prepared recency/frequency/monetary segment |
| Subscription_Lenght | Numeric | Historical subscription-duration field |
| Tenure | Numeric | Prepared customer-tenure measure |
| Num_Account | Numeric | Prepared account/bank-related count |
| Num_Transaction_Type | Numeric | Number of transaction categories |
| AVG_Days_F | Numeric | Historical failed-transaction timing feature |
| AVG_Days_S | Numeric | Historical successful-transaction timing feature |
| Recency_S | Numeric | Successful-transaction recency |
| Frequency_S | Numeric | Successful-transaction frequency |
| MonetaryValue_S | Numeric | Successful-transaction monetary measure |
| Failure_rate | Numeric | Prepared transaction-failure rate |
| Card_Transfer | Numeric | Prepared card-transfer behavior feature |
| BillPay | Numeric | Prepared bill-payment behavior feature |
| GetInfo | Numeric | Prepared information-query behavior feature |
| PhoneCharge | Numeric | Prepared phone-charge behavior feature |
| Other | Numeric | Other prepared transaction behavior |

The historical timing feature names do not independently establish their exact upstream aggregation. Currency, scaling, category encodings, cutoffs, and label rules for the original research data still require provenance checks.

The synthetic generator uses fixed illustrative rules for RFM levels and arbitrary monetary units. It does not estimate distributions or thresholds from private records. It inserts a small number of missing values so fitted imputers are exercised.

`Gender` is not required or used. Numeric fields may contain missing values but not infinite or nonnumeric values. A completely missing training feature is rejected. Completely missing values at prediction time can use the fitted training imputer.

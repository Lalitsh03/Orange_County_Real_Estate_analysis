# Impact of Environmental & Social Factors on Real Estate Prices
### Orange County, CA · Graduate Research Project

**Lalit Sharma** | M.S. Management Information Systems | Cal State Fullerton

## Overview

What really drives home prices in Orange County? Is it just location and square footage, or do factors like air quality, flood risk, and school ratings play a bigger role than most people think?

This project answers that question using real transaction data from Redfin combined with environmental risk scores, mortgage rates, school ratings, and census income data. The goal was to build a predictive model that explains what drives housing prices and uncover the factors that matter most.

### Tools & Technologies

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/Excel-217346?style=for-the-badge&logo=microsoftexcel&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/GeoPandas-139C5A?style=for-the-badge&logo=geopandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Statsmodels-4051B5?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/WebHarvy-FF6B35?style=for-the-badge"/>
</p>

## The Data

Property transaction records were collected from [Redfin](https://www.redfin.com/county/332/CA/Orange-County) covering sales across **37 cities** in Orange County over a 3-year period. Each record was enriched with additional data from multiple sources:

| Source | What Was Collected | How It Was Merged |
|--------|-------------------|-------------------|
| [Redfin](https://www.redfin.com/county/332/CA/Orange-County) | Sale prices, listing prices, beds, baths, sqft, lot size, year built, lat/long, pool info | Base dataset. Each row is one property transaction. |
| [RiskFactor.com](https://riskfactor.com/) | Flood, fire, wind, air quality, and heat risk scores (1-10 scale) | Manually matched to each listing by property address. |
| [Redfin Data Center](https://www.redfin.com/news/data-center/) | Median house prices by city, housing inventory levels | Joined using **VLOOKUP on zip code + sale month**. Inventory was matched for the month of sale and 1 to 4 months prior to capture supply dynamics. |
| [FRED](https://fred.stlouisfed.org) | 30-year fixed mortgage rates | Joined by **matching the month/year of each sale** to the corresponding average rate for that period. |
| [BLS](https://www.bls.gov/cpi/) | Inflation rates | Joined the same way, by matching sale month/year to the published CPI data. |
| [Census Bureau](https://data.census.gov/table) | Median household income by zip code | Joined using **VLOOKUP on zip code**, linking each property to the income level of its surrounding area. |
| School data | Elementary and high school ratings (1-10) | Matched by neighborhood/zip code for each listing. |

The merging process was done in Excel using VLOOKUP to bring all these different data points together into one unified row per property. Zip codes and sale dates served as the primary join keys. This ensured that each transaction included not just property-level details, but also the broader environmental, economic, and social context at the time of sale.

After merging and cleaning, the final dataset contained **68 features** per property. Additional feature engineering included log transformations on price, listed price, lot size, square footage, and insurance, plus one-hot encoding for months and quarters to capture seasonality.

## Analysis & Findings

### Which cities command the highest prices?

San Clemente and Dana Point lead the pack, both coastal cities with premium oceanside locations. Irvine dominates in transaction volume, making it the most well-represented city in the dataset.

![Average Price by City](images/01_price_by_city.png)

### Where do most homes fall in price?

The largest share of properties sold between $750K and $1M, making up about 31% of all transactions. The median sale price sits at **$925,000**, with a long tail stretching past $2M for premium coastal and hillside properties.

![Price Distribution](images/02_price_distribution.png)

### Does size actually predict price?

Yes, and strongly. Square footage has a **correlation of 0.81** with sale price. The scatter plot below also reveals that properties with more bedrooms (purple/pink dots) cluster in the upper right, confirming the relationship. The outliers above the trend line in the $2M+ range are primarily Newport Beach and Corona Del Mar properties where the location premium exceeds the size premium.

![Square Footage vs Price](images/03_sqft_vs_price.png)

### Which features matter most?

This is where it gets interesting. The correlation analysis reveals the full picture.

**Insurance (0.90)** is the strongest correlate because it scales directly with home value. Beyond that, **Square Feet (0.81)**, **Bathrooms (0.66)**, and **Bedrooms (0.65)** dominate as structural predictors.

On the negative side, **Common Pools (-0.24)** actually hurt prices. This makes sense because shared pool amenities signal condos and townhomes rather than single-family homes. All **environmental risks** show negative correlations, meaning buyers do factor in hazards when making purchasing decisions.

![Feature Correlations](images/04_correlations.png)

### When is the best time to sell?

February is the peak at **$1.37M average**, and prices steadily decline through fall. October is the lowest point at $934K. This represents a **36% seasonal swing**, a significant finding for anyone timing a listing or purchase.

![Monthly Prices](images/05_monthly_prices.png)

### How do environmental risks vary across cities?

**Yorba Linda** stands out with the highest fire risk (5.3) and air risk (5.5), reflecting its inland hillside location near wildfire-prone areas. **Huntington Beach** leads in flood risk (2.3) as expected for a coastal city, but enjoys better air quality. **Air quality risk** was the only environmental factor that showed a statistically significant negative impact on prices (p<0.01) across all 7 model configurations. This means buyers are actively paying less for homes in areas with poor air quality.

![Environmental Risk by City](images/06_risk_by_city.png)

### Do school ratings affect home prices?

Clearly. Homes near **top-rated high schools (9-10)** average **$1.15M**, compared to just **$771K** near rating-3 schools. That's a **52% premium** for school quality. This finding challenges the common assumption that luxury amenities matter more than neighborhood fundamentals like education.

![School Rating vs Price](images/07_school_vs_price.png)

### How does bedroom count affect value?

The progression is clear, from **$486K** for 1-bedroom homes up to **$1.8M** for 6-bedroom properties. The sweet spot in terms of volume is 3-bedroom homes, which make up the largest share of transactions in the dataset.

![Price by Bedrooms](images/08_beds_vs_price.png)

## Modeling Approach

### Feature Engineering

Before feeding the data into the models, several transformations were applied to make the features more suitable for regression:

**Log Transformations:** Sale price, listed price, lot size, square footage, and homeowners insurance were all log-transformed. This was done because these variables have skewed distributions and the relationship between them and price is multiplicative rather than additive. Log transformation makes these relationships more linear, which improves model accuracy. The `decimal.Decimal` module was used for precision to avoid floating-point errors.

**Ratio Calculations:** The ratio of sale price to listed price (`Ratio`) was calculated to capture how much homes sell above or below asking price. The log of this ratio (`Log_Ratio`) became the dependent variable in Case 7, allowing us to study the dynamics of negotiation and market demand.

**Temporal Encoding:** Months and quarters were one-hot encoded so the model could capture seasonal effects. For example, a sale in Q1 gets a `Quarter_Q1 = 1` while all other quarter columns are 0. This lets the model learn that Q1 has higher prices without assuming a linear relationship across quarters.

**Inventory Matching:** Housing inventory data was joined for the month of sale as well as 1, 2, 3, and 4 months prior. This captures the supply dynamics leading up to each sale. For instance, if inventory was rising in the months before a sale, the model can learn that increasing supply puts downward pressure on prices.

In total, **30+ engineered features** were created from the original data.

### Regression Models

Seven separate multiple linear regression models were built, each designed to answer a different question:

| Model | What It Predicts | Why |
|-------|-----------------|-----|
| **Case 1** | `Log_Price` (all features) | The primary model. Which features best predict what a home actually sells for? |
| **Case 2** | `Log_Price` (no listing price) | What drives prices when you remove the listed price? This isolates property and market characteristics. |
| **Case 3** | `Log_Price` (selected features) | A reduced model to test which subset of variables still maintains high accuracy. |
| **Case 4** | `Log_Listed_Price` | What influences how sellers price their homes? This captures listing strategy. |
| **Case 5** | `Log_Listed_Price` (reduced) | Same as Case 4 but with fewer features to test robustness. |
| **Case 6** | `Log_Price` (minimal features) | A minimal model using only environmental and temporal features to isolate their impact. |
| **Case 7** | `Log_Ratio` (sale/list) | Do homes sell above or below asking, and what drives the difference? This captures market temperature. |

### How the Models Were Built

Each model followed the same process:

1. **Split the data** 80/20 into training and testing sets using `train_test_split` from scikit-learn with `random_state=42` for reproducibility.

2. **Fit a Linear Regression** model on the training set using scikit-learn's `LinearRegression`. This estimates the coefficient for each feature, telling us exactly how much each variable contributes to the predicted price.

3. **Predict on the test set** and evaluate using Mean Squared Error (MSE) and R². MSE tells us the average prediction error, while R² tells us what percentage of price variation the model explains.

4. **Run OLS regression** using Statsmodels for deeper statistical analysis. This provides p-values for each feature (is this variable's effect statistically real or just noise?), t-values, F-statistics for overall model significance, and adjusted R² which penalizes for adding useless features.

5. **Compare in-sample vs out-of-sample** performance. If the model performs well on training data but poorly on test data, it's overfitting. Our models showed consistent performance across both, confirming they generalize well to unseen data.

### Results

| Metric | Case 1 (Primary) | Case 2 | Case 3 |
|--------|:-:|:-:|:-:|
| **In-Sample R²** | 0.9970 | 0.9947 | 0.9968 |
| **Out-of-Sample R²** | 0.9886 | 0.9789 | 0.9881 |
| **In-Sample MSE** | 9.62e-05 | 1.71e-04 | 1.03e-04 |
| **Out-of-Sample MSE** | 3.50e-04 | 6.46e-04 | 3.60e-04 |

The primary model explains **98.9% of the variance** in housing prices on unseen test data. Even Case 2, which removes the listed price entirely, still achieves 97.9% accuracy, confirming that property characteristics and market conditions alone are highly predictive.

### What the Coefficients Tell Us

From the OLS output, the most significant variables (p < 0.01, highlighted in the research paper) include:

**Log_Listed_Price (0.39):** The strongest single predictor. A 1% increase in listing price corresponds to a 0.39% increase in sale price.

**Square_Feet_log (0.54):** Square footage has the largest structural coefficient. Bigger homes sell for proportionally more.

**Air Risk (-0.004):** Negative and statistically significant. Higher air pollution risk measurably reduces sale prices.

**Bathrooms (0.003):** Positive and significant. Each additional bathroom adds value.

**Inflation Rate (0.002):** Positive, reflecting how inflationary periods coincided with rising home values.

The full coefficient table with p-values across all 7 models can be found in `reports/Analysis_reports.xlsx`.

## Key Takeaways

1. **Schools beat luxury.** High school ratings and walkability have a stronger impact on prices than amenities like swimming pools.

2. **Air quality is the only environmental risk that consistently and significantly hurts prices** (p<0.01 across all models). Flood, fire, and heat risks show negative correlations but don't reach statistical significance in every configuration.

3. **Timing matters.** A 36% seasonal price swing between February and October means listing season has real dollar implications.

4. **Size is still king.** Square footage and bathroom count remain the strongest structural predictors, confirming traditional valuation metrics.

5. **Inland cities face compounding risks.** Yorba Linda and similar inland areas have elevated fire, air, and heat risks compared to coastal cities, and prices reflect this gap.

6. **The model generalizes well.** With 98.9% R² on unseen data, the model isn't just memorizing training data. It captures real, repeatable patterns in how Orange County homes are priced.

## Repository Structure

```
├── data/
│   └── Data_set1.csv                  # Property transaction dataset (68 features)
├── notebooks/
│   └── Final_1.ipynb                  # Full analysis notebook (Python)
├── reports/
│   ├── Final_Research_Report.pdf      # Complete research paper
│   ├── Final_Research_Doc.pdf         # Research documentation
│   ├── Analysis_reports.xlsx          # Regression results (7 model cases)
│   └── Analysis_report_2.xlsx        # Additional analysis
├── images/                            # Generated visualizations
│   ├── 01_price_by_city.png
│   ├── 02_price_distribution.png
│   ├── 03_sqft_vs_price.png
│   ├── 04_correlations.png
│   ├── 05_monthly_prices.png
│   ├── 06_risk_by_city.png
│   ├── 07_school_vs_price.png
│   └── 08_beds_vs_price.png
└── README.md
```

## Author

**Lalit Sharma**  
📧 sh.lalit007@gmail.com · 📱 (858) 230-1074 · 🔗 [LinkedIn](https://linkedin.com/in/) · 🎓 Cal State Fullerton (M.S. MIS, 2025)

## License

MIT

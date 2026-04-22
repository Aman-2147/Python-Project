import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

# PART 1: EXPLORATORY DATA ANALYSIS (EDA)


# STEP 1: LOADING THE DATA
# Importing the dataset into the environment

df = pd.read_excel(
    "india_2000_2024_daily_weather.xlsx",
)

print("Original Data Frames Shape :-", '\n', df.shape)
print("\nFirst 5 rows of the data :-", '\n', df.head())



# STEP 2: INITIAL INSPECTION OF DATA
# Checking columns, data types and missing values

print("\nColoumns in the dataset :-", '\n', df.columns.tolist())
print("\nData types of each coloumn :-", '\n', df.dtypes)
print("\nChecking for missing values :-", '\n', df.isnull().sum())



# STEP 3: DATA CLEANING
# Dropping unnecessary empty coloumns and rows

df.drop(columns=["Unnamed: 15", "Unnamed: 16"], inplace=True, errors="ignore")
df.dropna(how="all", inplace=True)

print("\nShape after dropping empty rows/cols :-", '\n', df.shape)



# STEP 4: DATA TYPE CONVERSION
# Converting Date into DateTime index

df["DateTime"] = pd.to_datetime(df["date"])
df.set_index("DateTime", inplace=True)
df.drop(columns=["date"], inplace=True)

print("\nUpdated Data Types :-", '\n', df.dtypes)



# STEP 5: FEATURE CREATION
# Extracting Year and Month from the index

df["Year"]  = df.index.year
df["Month"] = df.index.month

print("\nNewly created features (Year/Month) :-", '\n', df[["Year", "Month"]].head(10))



# STEP 6: HANDLEING THE MISSING VALUES
# Missing values are filled using median for numerical data

print("\nMissing values before filling :-", '\n', df.isnull().sum())

numeric_cols = df.select_dtypes(include=np.number).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing values after filling :-", '\n', df.isnull().sum())



# STEP 7: RENAMING THE COLUMNS
# Making coloumn names more readable and short

df.rename(columns={
    "city"                        : "City",
    "temperature_2m_max"          : "Temp_Max",
    "temperature_2m_min"          : "Temp_Min",
    "apparent_temperature_max"    : "App_Temp_Max",
    "apparent_temperature_min"    : "App_Temp_Min",
    "precipitation_sum"           : "Precipitation",
    "rain_sum"                    : "Rain",
    "weather_code"                : "Weather_Code",
    "wind_speed_10m_max"          : "Wind_Speed",
    "wind_gusts_10m_max"          : "Wind_Gusts",
    "wind_direction_10m_dominant" : "Wind_Direction"
}, inplace=True)

print("\nNew coloumn names :-", '\n', df.columns.tolist())



# STEP 8: SUMMARY STATISTICS
# Statistical overview of the numerical data

print("\nSummary Statistics for variables :-", '\n', df.describe())



# STEP 9: CORRELATION MATRIX
# Checking the relationship between variables

corr = df.corr(numeric_only=True)
print("\nCorrelation Matrix :-", '\n', corr)
print(corr)
print("\nTop correlations with Temp_Max level :-", '\n', corr["Temp_Max"].sort_values(ascending=False))



# STEP 10: OUTLIER DETECTION
# IQR method - used to handle the outliers

key_cols = ["Temp_Max", "Temp_Min", "Precipitation", "Rain", "Wind_Speed", "Wind_Gusts"]

for col in key_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: IQR={IQR:.2f}, Outliers Detected={len(outliers)}")

print("\nEDA Completed. Transitioning to Objectives Analysis...\n")



# PART 2: ANALYSIS — 10 OBJECTIVES


month_names = {3:"Mar", 4:"Apr", 5:"May", 6:"Jun",
               7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct",
               11:"Nov", 12:"Dec", 1:"Jan", 2:"Feb"}



# OBJECTIVE 1: OVERALL TEMP_MAX LEVEL TREND
# Monitoring the average Temp_Max levels over time

yearly_temp = df["Temp_Max"].resample("YE").mean() # Using YE for year-end to avoid warnings, Y works too

print("\nOBJECTIVE 1: Temp_Max Level Trend Statistics :-", '\n', yearly_temp.describe())

plt.figure(figsize=(12, 4))
plt.plot(yearly_temp.index, yearly_temp.values, color="steelblue")
plt.title("Objective 1: Yearly Average Temp_Max Level Over Time")
plt.xlabel("Date")
plt.ylabel("Temp_Max (°C)")
plt.tight_layout()
plt.show()



# OBJECTIVE 2: METRIC CORRELATION INSIGHT
# Checking how different metrics are related to each other using Seaborn Heatmap

metric_cols = ["Temp_Max", "Temp_Min", "Rain", "Wind_Speed", "Wind_Gusts"]
metric_corr = df[metric_cols].corr()

print("\nOBJECTIVE 2: Metric Correlation Matrix :-", '\n', metric_corr)

plt.figure(figsize=(8, 6))
sns.heatmap(metric_corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Objective 2: Metric Correlation Heatmap (Seaborn)")
plt.tight_layout()
plt.show()



# OBJECTIVE 3: APPARENT TEMPERATURE (App_Temp_Max) BEHAVIOR
# Analyzing App_Temp_Max concentration and its relation with other metrics

print("\nOBJECTIVE 3: Apparent Temperature (App_Temp_Max) Statistical Summary :-", '\n', df["App_Temp_Max"].describe())

for col in ["Temp_Max", "Temp_Min", "Wind_Speed"]:
    print(f"Correlation: App_Temp_Max vs {col} :- {df['App_Temp_Max'].corr(df[col]):.4f}")

plt.figure(figsize=(8, 4))
sns.scatterplot(x="Temp_Max", y="App_Temp_Max", data=df, alpha=0.3, s=10, color="tomato")
plt.title("Objective 3: App_Temp_Max vs Temp_Max")
plt.xlabel("Temp_Max (°C)")
plt.ylabel("App_Temp_Max (°C)")
plt.tight_layout()
plt.show()



# OBJECTIVE 4: TEMP_MAX AND TEMP_MIN PATTERNS
# Comparing yearly trends of Temp_Max and Temp_Min

yearly_temp_max = df["Temp_Max"].resample("YE").mean()
yearly_temp_min = df["Temp_Min"].resample("YE").mean()

print("\nOBJECTIVE 4: Correlation Temp_Max vs Temp_Min :-", '\n', df['Temp_Max'].corr(df['Temp_Min']))

plt.figure(figsize=(12, 4))
sns.lineplot(data=yearly_temp_max, label="Temp_Max", color="purple")
sns.lineplot(data=yearly_temp_min, label="Temp_Min", color="green")
plt.title("Objective 4: Yearly Average Temp_Max and Temp_Min")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.tight_layout()
plt.show()



# OBJECTIVE 5: WIND SPEED AND RAIN INFLUENCE
# Investigating how environmental factors affect Temp_Max using Seaborn

print("\nOBJECTIVE 5: Environmental Influence on Temp_Max :-")
print(f"Correlation: Temp_Max vs Wind_Speed :- {df['Wind_Speed'].corr(df['Temp_Max']):.4f}")
print(f"Correlation: Temp_Max vs Rain    :- {df['Rain'].corr(df['Temp_Max']):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(x="Wind_Speed", y="Temp_Max", data=df, ax=axes[0], alpha=0.2, s=5, color="coral")
axes[0].set_title("Wind_Speed vs Temp_Max")

sns.scatterplot(x="Rain", y="Temp_Max", data=df, ax=axes[1], alpha=0.2, s=5, color="teal")
axes[1].set_title("Rain vs Temp_Max")

plt.suptitle("Objective 5: Wind Speed and Rain Influence")
plt.tight_layout()
plt.show()



# OBJECTIVE 6: CITY-BASED (LOCATION) TRENDS
# Analyzing weather trends across cities using Seaborn Barplot (Replacing Hourly Trends)

city_avg = df.groupby("City")[["Temp_Max", "Temp_Min", "Rain", "Wind_Speed"]].mean().reset_index()

print("\nOBJECTIVE 6: City Average Weather :-", '\n', city_avg)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
metrics = ["Temp_Max", "Temp_Min", "Rain", "Wind_Speed"]
palettes   = ["Blues", "Purples", "Greens", "Oranges"]

for i, (metric, pal) in enumerate(zip(metrics, palettes)):
    ax = axes[i // 2][i % 2]
    sns.barplot(x="City", y=metric, data=city_avg, ax=ax, palette=pal, hue="City", legend=False)
    ax.set_title(f"City Avg: {metric}")
    ax.tick_params(axis='x', rotation=45)

plt.suptitle("Objective 6: City Weather Trends")
plt.tight_layout()
plt.show()



# OBJECTIVE 7: SEASONAL / MONTHLY VARIATION
# Identifying monthly patterns in weather using Seaborn

monthly_avg = df.groupby("Month")[["Temp_Max", "Temp_Min", "Rain", "Wind_Speed"]].mean().reset_index()
monthly_avg["MonthName"] = monthly_avg["Month"].map(month_names)

print("\nOBJECTIVE 7: Monthly Average Trends :-", '\n', monthly_avg)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
metrics_seasonal = ["Temp_Max", "Temp_Min", "Rain", "Wind_Speed"]
palettes_seasonal   = ["coolwarm", "viridis", "magma", "YlOrRd"]

for i, (col, pal) in enumerate(zip(metrics_seasonal, palettes_seasonal)):
    ax = axes[i // 2][i % 2]
    sns.barplot(x="MonthName", y=col, data=monthly_avg, ax=ax, palette=pal, hue="MonthName", legend=False)
    ax.set_title(f"Monthly Avg: {col}")

plt.suptitle("Objective 7: Monthly / Seasonal Variation")
plt.tight_layout()
plt.show()



# OBJECTIVE 8: SIMPLE LINEAR REGRESSION (SLR)
# SLR method - used to predict a dependent variable based on an independent variable

# Independent Variable (X): Temp_Max, Dependent Variable (y): App_Temp_Max
X = df[["Temp_Max"]]
y = df["App_Temp_Max"]

# Splitting data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Initializing and training the model
slr_model = LinearRegression()
slr_model.fit(X_train, y_train)

# Making predictions on the test set
y_pred = slr_model.predict(X_test)

# Calculating evaluation metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nOBJECTIVE 8: Simple Linear Regression Results :-")
print(f"Mean Squared Error (MSE) :- {mse:.4f}")
print(f"R-squared Score (R2)      :- {r2:.4f}")
print(f"Model Intercept           :- {slr_model.intercept_:.4f}")
print(f"Coefficient (Slope)       :- {slr_model.coef_[0]:.4f}")



# OBJECTIVE 9: REGRESSION VISUALIZATION
# Plotting the training and testing data against the regression line

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, alpha=0.3, s=5, color="gray", label="Training Data")
plt.scatter(X_test, y_test, alpha=0.5, s=5, color="blue", label="Testing Data")
plt.plot(X_test, y_pred, color="red", linewidth=2, label="Regression Line")

plt.title("Objective 9: SLR - Predicting App_Temp_Max from Temp_Max (Train vs Test)")
plt.xlabel("Temp_Max (°C)")
plt.ylabel("App_Temp_Max (°C)")
plt.legend()
plt.tight_layout()
plt.show()



# OBJECTIVE 10: HYPOTHESIS TESTING
# T-Test method - used to compare the means of two groups

# Null Hypothesis (H0): Mean Temp_Max in May is same as January
# Alternative Hypothesis (H1): Mean Temp_Max levels are significantly different

group_may = df[df["Month"] == 5]["Temp_Max"]
group_january = df[df["Month"] == 1]["Temp_Max"]

t_stat, p_val = stats.ttest_ind(group_may, group_january)

print("\nOBJECTIVE 10: Hypothesis Testing (T-Test) Results :-")
print(f"May Mean Temp_Max :- {group_may.mean():.4f}")
print(f"January Mean Temp_Max :- {group_january.mean():.4f}")
print(f"T-statistic value :- {t_stat:.4f}")
print(f"P-value obtained  :- {p_val:.4f}")

alpha = 0.05
if p_val < alpha:
    print("\nConclusion :- Reject Null Hypothesis (H0). Significant difference detected between May and January.")
else:
    print("\nConclusion :- Fail to Reject Null Hypothesis (H0). No significant difference detected.")

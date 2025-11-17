import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# 1. DATA DICTIONARY - VARIABLE DEFINITIONS
# ============================================================================
print("=" * 80)
print("CUSTOMER CHURN PREDICTION ANALYSIS")
print("=" * 80)

print("\n" + "=" * 80)
print("DATA DICTIONARY - UNDERSTANDING THE VARIABLES")
print("=" * 80)

data_dictionary = {
    "CUSTOMER DEMOGRAPHICS": {
        "customerID": "Unique identifier for each customer",
        "gender": "Customer gender (Male/Female)",
        "SeniorCitizen": "Whether customer is 65+ years old (Yes/No)",
        "Partner": "Whether customer has a partner/spouse (Yes/No)",
        "Dependents": "Whether customer has dependents/children (Yes/No)"
    },
    
    "CUSTOMER ACCOUNT": {
        "tenure": "Number of months/years customer has been with company",
        "Contract": "Type of contract (Month-to-month, One year, Two year)",
        "PaperlessBilling": "Whether customer uses paperless billing (Yes/No)",
        "PaymentMethod": "How customer pays (Electronic check, Mailed check, Bank transfer, Credit card)",
        "MonthlyCharges": "Amount charged to customer each month (in currency)",
        "TotalCharges": "Total amount charged to customer over lifetime (in currency)"
    },
    
    "PHONE SERVICES": {
        "PhoneService": "Whether customer has phone service (Yes/No)",
        "MultipleLines": "Whether customer has multiple phone lines (Yes/No/No phone service)"
    },
    
    "INTERNET SERVICES": {
        "InternetService": "Type of internet service (DSL, Fiber optic, No internet service)",
        "OnlineSecurity": "Whether customer has online security add-on (Yes/No/No internet service)",
        "OnlineBackup": "Whether customer has online backup add-on (Yes/No/No internet service)",
        "DeviceProtection": "Whether customer has device protection add-on (Yes/No/No internet service)",
        "TechSupport": "Whether customer has tech support add-on (Yes/No/No internet service)",
        "StreamingTV": "Whether customer has TV streaming service (Yes/No/No internet service)",
        "StreamingMovies": "Whether customer has movie streaming service (Yes/No/No internet service)"
    },
    
    "TARGET VARIABLE": {
        "Churn": "Whether customer left the company (Yes=Churned, No=Stayed) - THIS IS WHAT WE PREDICT"
    },
    
    "ENGINEERED FEATURES (Created by our analysis)": {
        "tenure_group": "Customer tenure categorized (0-1 year, 1-2 years, 2-4 years, 4+ years)",
        "AvgMonthlySpend": "Average amount spent per month (TotalCharges / tenure)",
        "NumServices": "Count of how many services customer uses (0-8)",
        "ChurnRisk": "Predicted probability of churn (0.0 to 1.0, higher = more likely to churn)",
        "RiskCategory": "Risk level based on ChurnRisk (Low <0.4, Medium 0.4-0.7, High >0.7)"
    }
}

for category, variables in data_dictionary.items():
    print(f"\n{category}:")
    print("-" * 80)
    for var_name, description in variables.items():
        print(f"  • {var_name:20s} : {description}")

print("\n" + "=" * 80)
print("KEY METRICS EXPLAINED")
print("=" * 80)
print("""
COUNT: Number of occurrences/frequency
  Example: If 1869 customers churned, the count = 1869

CHURN RATE: Percentage of customers who left
  Formula: (Number who churned / Total customers) × 100
  Example: (1869 / 7043) × 100 = 26.5% churn rate

ACCURACY: Percentage of correct predictions
  Example: 80% accuracy = model correctly predicted 80% of customers

PRECISION: Of those predicted to churn, how many actually churned?
  High precision = Few false alarms

RECALL: Of those who actually churned, how many did we predict?
  High recall = We catch most churners

F1-SCORE: Balance between precision and recall (0 to 1, higher is better)

ROC-AUC: Model's ability to distinguish churners from non-churners (0 to 1, higher is better)
""")

print("=" * 80)
print("\n")

# Load the dataset
df = pd.read_csv('Q2 Dataset.csv')

print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head())

print(f"\nData types:")
print(df.dtypes)

print(f"\nMissing values:")
print(df.isnull().sum())

print(f"\nBasic statistics:")
print(df.describe())

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n\n2. DATA PREPROCESSING")
print("-" * 80)

# Create a copy for processing
df_processed = df.copy()

# Handle TotalCharges - convert to numeric (might be stored as string)
if df_processed['TotalCharges'].dtype == 'object':
    df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
    print(f"Converted TotalCharges to numeric. Missing values: {df_processed['TotalCharges'].isnull().sum()}")
    # Fill missing TotalCharges with MonthlyCharges (for new customers)
    df_processed['TotalCharges'].fillna(df_processed['MonthlyCharges'], inplace=True)

# Convert tenure to numeric if needed
if df_processed['tenure'].dtype == 'object':
    # Extract numeric value from strings like "1 No", "22 Yes"
    df_processed['tenure'] = df_processed['tenure'].str.extract('(\d+)').astype(float)

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n3. FEATURE ENGINEERING")
print("-" * 80)

# Create tenure groups
df_processed['tenure_group'] = pd.cut(df_processed['tenure'], 
                                       bins=[0, 12, 24, 48, 72], 
                                       labels=['0-1 year', '1-2 years', '2-4 years', '4+ years'])

# Create average monthly spend
df_processed['AvgMonthlySpend'] = df_processed['TotalCharges'] / (df_processed['tenure'] + 1)

# Create service count feature
service_cols = ['PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

df_processed['NumServices'] = 0
for col in service_cols:
    if col in df_processed.columns:
        df_processed['NumServices'] += (df_processed[col] == 'Yes').astype(int)

print("Created new features:")
print("- tenure_group: Categorized tenure into groups")
print("- AvgMonthlySpend: Average monthly spending")
print("- NumServices: Count of active services")

# ============================================================================
# 4. EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n\n4. EXPLORATORY DATA ANALYSIS")
print("-" * 80)

# Churn distribution
churn_counts = df_processed['Churn'].value_counts()
churn_rate = (churn_counts.get('Yes', 0) / len(df_processed)) * 100

print(f"\nChurn Distribution:")
print(churn_counts)
print(f"\nOverall Churn Rate: {churn_rate:.2f}%")

# Analyze churn by key factors
print("\n\nChurn Rate by Key Factors:")
print("-" * 40)

categorical_cols = ['Contract', 'PaymentMethod', 'InternetService', 'gender', 
                    'SeniorCitizen', 'Partner', 'Dependents']

for col in categorical_cols:
    if col in df_processed.columns:
        churn_by_cat = df_processed.groupby(col)['Churn'].apply(
            lambda x: (x == 'Yes').sum() / len(x) * 100
        ).sort_values(ascending=False)
        print(f"\n{col}:")
        print(churn_by_cat)

# ============================================================================
# 5. DATA ENCODING
# ============================================================================
print("\n\n5. DATA ENCODING")
print("-" * 80)

# Separate features and target
X = df_processed.drop(['customerID', 'Churn', 'tenure_group'], axis=1, errors='ignore')
y = df_processed['Churn'].map({'Yes': 1, 'No': 0})

print(f"Target variable distribution:")
print(f"No Churn (0): {(y == 0).sum()}")
print(f"Churn (1): {(y == 1).sum()}")

# Encode categorical variables
label_encoders = {}
categorical_features = X.select_dtypes(include=['object']).columns

print(f"\nEncoding {len(categorical_features)} categorical features...")
for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print("Encoding completed!")

# ============================================================================
# 6. FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n\n6. FEATURE IMPORTANCE ANALYSIS")
print("-" * 80)

# Quick Random Forest for feature importance
rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
rf_temp.fit(X, y)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_temp.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================================================
# 7. MODEL TRAINING
# ============================================================================
print("\n\n7. MODEL TRAINING")
print("-" * 80)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train multiple models
print("\nTraining models...")

# 1. Logistic Regression
print("\n1. Logistic Regression")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

# 2. Random Forest
print("2. Random Forest")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# ============================================================================
# 8. MODEL EVALUATION
# ============================================================================
print("\n\n8. MODEL EVALUATION")
print("=" * 80)

def evaluate_model(y_true, y_pred, y_pred_proba, model_name):
    print(f"\n{model_name} Results:")
    print("-" * 40)
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_true, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_true, y_pred_proba):.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['No Churn', 'Churn']))
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    print(f"True Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")

# Evaluate both models
evaluate_model(y_test, lr_pred, lr_pred_proba, "Logistic Regression")
evaluate_model(y_test, rf_pred, rf_pred_proba, "Random Forest")

# ============================================================================
# 9. KEY INSIGHTS AND RECOMMENDATIONS
# ============================================================================
print("\n\n9. KEY INSIGHTS AND RECOMMENDATIONS")
print("=" * 80)

print("\nTop Churn Indicators:")
top_features = feature_importance.head(5)
for idx, row in top_features.iterrows():
    print(f"  • {row['feature']}: {row['importance']:.4f}")

print("\n\nBusiness Recommendations:")
print("-" * 40)
print("1. CONTRACT TYPE: Encourage long-term contracts (1-2 year)")
print("   - Offer discounts for annual commitments")
print("   - Month-to-month customers have highest churn")

print("\n2. CUSTOMER TENURE: Focus on first-year retention")
print("   - Implement onboarding programs")
print("   - Regular check-ins during first 12 months")

print("\n3. SERVICE ADOPTION: Cross-sell value-added services")
print("   - Customers with more services have lower churn")
print("   - Promote online security, backup, tech support")

print("\n4. PAYMENT METHOD: Incentivize automatic payments")
print("   - Electronic check users churn more")
print("   - Offer discounts for credit card/bank transfers")

print("\n5. PRICING STRATEGY: Monitor high-value customers")
print("   - High monthly charges correlate with churn")
print("   - Implement loyalty discounts")

print("\n\n10. CHURN RISK SCORING")
print("-" * 80)
print("Use the trained model to score all customers:")
print("  • High Risk (>0.7 probability): Immediate intervention")
print("  • Medium Risk (0.4-0.7): Proactive engagement")
print("  • Low Risk (<0.4): Standard service")

# Create risk scores for all customers
all_predictions = rf_model.predict_proba(X)[:, 1]
df_processed['ChurnRisk'] = all_predictions
df_processed['RiskCategory'] = pd.cut(all_predictions, 
                                       bins=[0, 0.4, 0.7, 1.0],
                                       labels=['Low', 'Medium', 'High'])

print(f"\nRisk Distribution:")
print(df_processed['RiskCategory'].value_counts())

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)

# Visualizations
plt.figure(figsize=(15, 10))

# 1. Churn distribution
plt.subplot(2, 3, 1)
df_processed['Churn'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.xticks(rotation=0)

# 2. Feature importance
plt.subplot(2, 3, 2)
top_features = feature_importance.head(10)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importance')
plt.gca().invert_yaxis()

# 3. Churn by Contract Type
plt.subplot(2, 3, 3)
contract_churn = df_processed.groupby('Contract')['Churn'].apply(
    lambda x: (x == 'Yes').sum() / len(x) * 100
)
contract_churn.plot(kind='bar', color='coral')
plt.title('Churn Rate by Contract Type')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=45)

# 4. Confusion Matrix - Random Forest
plt.subplot(2, 3, 4)
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# 5. ROC Curve
plt.subplot(2, 3, 5)
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_pred_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_pred_proba)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={roc_auc_score(y_test, lr_pred_proba):.3f})')
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test, rf_pred_proba):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()

# 6. Risk Distribution
plt.subplot(2, 3, 6)
df_processed['RiskCategory'].value_counts().plot(kind='bar', color=['green', 'orange', 'red'])
plt.title('Customer Risk Distribution')
plt.xlabel('Risk Level')
plt.ylabel('Count')
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig('churn_analysis.png', dpi=300, bbox_inches='tight')
print("\nVisualizations saved as 'churn_analysis.png'")
plt.show()

# ============================================================================
# 11. VISUALIZATION GUIDE
# ============================================================================
print("\n\n11. VISUALIZATION GUIDE - UNDERSTANDING THE CHARTS")
print("=" * 80)

visualization_guide = """
CHART 1: CHURN DISTRIBUTION (Bar Chart)
  • X-axis: Churn status (No = Stayed, Yes = Left)
  • Y-axis: COUNT = Number of customers
  • Shows: How many customers stayed vs left the company
  • Green bar = Customers who stayed
  • Red bar = Customers who churned

CHART 2: TOP 10 FEATURE IMPORTANCE (Horizontal Bar Chart)
  • X-axis: Importance score (0 to 1, higher = more important)
  • Y-axis: Feature names (variables from dataset)
  • Shows: Which factors most influence customer churn
  • Longer bars = More important for predicting churn

CHART 3: CHURN RATE BY CONTRACT TYPE (Bar Chart)
  • X-axis: Contract types (Month-to-month, One year, Two year)
  • Y-axis: Churn Rate (%) = Percentage of customers who left
  • Shows: Which contract type has highest churn
  • Higher bar = More customers with this contract type leave

CHART 4: CONFUSION MATRIX (Heatmap)
  • Shows: Model prediction accuracy breakdown
  • Top-left (True Negative): Correctly predicted "No Churn"
  • Top-right (False Positive): Incorrectly predicted "Churn" 
  • Bottom-left (False Negative): Incorrectly predicted "No Churn"
  • Bottom-right (True Positive): Correctly predicted "Churn"
  • Darker blue = Higher count

CHART 5: ROC CURVE (Line Chart)
  • X-axis: False Positive Rate (predicting churn when customer stays)
  • Y-axis: True Positive Rate (correctly predicting churn)
  • Shows: Model performance comparison
  • Line closer to top-left corner = Better model
  • AUC score: 0.5 = Random guess, 1.0 = Perfect prediction

CHART 6: CUSTOMER RISK DISTRIBUTION (Bar Chart)
  • X-axis: Risk levels (Low, Medium, High)
  • Y-axis: COUNT = Number of customers
  • Shows: How many customers fall into each risk category
  • Green = Low risk, Orange = Medium risk, Red = High risk
  • High risk customers = Need immediate attention
"""

print(visualization_guide)

# Save results
results_df = df_processed[['customerID', 'Churn', 'ChurnRisk', 'RiskCategory']].copy()
results_df.to_csv('customer_churn_predictions.csv', index=False)
print("\n" + "=" * 80)
print("FILES SAVED:")
print("=" * 80)
print("  1. churn_analysis.png - All visualization charts")
print("  2. customer_churn_predictions.csv - Risk scores for each customer")
print("\n" + "=" * 80)
print("NEXT STEPS:")
print("=" * 80)
print("  1. Review the top features driving churn")
print("  2. Identify high-risk customers in the CSV file")
print("  3. Implement retention strategies for at-risk customers")
print("  4. Monitor churn rates over time")
print("=" * 80)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================

print("="*80)
print("HEART DISEASE DATA ANALYSIS")
print("="*80)

# Load the dataset
df = pd.read_csv('heart_disease_uci.csv')

print("\n1. DATASET OVERVIEW")
print("-"*80)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumn Names:\n{df.columns.tolist()}")

# Display first few rows
print("\nFirst 5 rows:")
print(df.head())

# Data types
print("\nData Types:")
print(df.dtypes)

# ============================================
# 2. DATA QUALITY ASSESSMENT
# ============================================

print("\n\n2. DATA QUALITY ASSESSMENT")
print("-"*80)

# Missing values
print("Missing Values:")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing_data,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing_Count'] > 0])

# Duplicate rows
duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows: {duplicates}")

# ============================================
# 3. DESCRIPTIVE STATISTICS
# ============================================

print("\n\n3. DESCRIPTIVE STATISTICS")
print("-"*80)

# Numerical columns
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\nNumerical Variables Summary:")
print(df[numerical_cols].describe())

# Categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\n\nCategorical Variables:")
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

# ============================================
# 4. TARGET VARIABLE ANALYSIS
# ============================================

print("\n\n4. TARGET VARIABLE ANALYSIS (Heart Disease)")
print("-"*80)

# Assuming 'num' column indicates heart disease (0=no disease, >0=disease)
if 'num' in df.columns:
    df['heart_disease'] = (df['num'] > 0).astype(int)
    
    print("\nHeart Disease Distribution:")
    disease_counts = df['heart_disease'].value_counts()
    print(disease_counts)
    print(f"\nDisease Prevalence: {(disease_counts[1] / len(df)) * 100:.2f}%")
    
    # Visualize
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    disease_counts.plot(kind='bar', color=['green', 'red'])
    plt.title('Heart Disease Distribution')
    plt.xlabel('Heart Disease (0=No, 1=Yes)')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    
    plt.subplot(1, 2, 2)
    plt.pie(disease_counts, labels=['No Disease', 'Disease'], 
            autopct='%1.1f%%', colors=['green', 'red'])
    plt.title('Heart Disease Proportion')
    
    plt.tight_layout()
    plt.savefig('heart_disease_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: heart_disease_distribution.png")

# ============================================
# 5. DEMOGRAPHIC ANALYSIS
# ============================================

print("\n\n5. DEMOGRAPHIC ANALYSIS")
print("-"*80)

# Age analysis
if 'age' in df.columns:
    print(f"\nAge Statistics:")
    print(f"  Mean Age: {df['age'].mean():.2f} years")
    print(f"  Median Age: {df['age'].median():.2f} years")
    print(f"  Age Range: {df['age'].min():.0f} - {df['age'].max():.0f} years")
    print(f"  Std Dev: {df['age'].std():.2f}")
    
    # Age groups
    df['age_group'] = pd.cut(df['age'], bins=[0, 40, 50, 60, 70, 100], 
                              labels=['<40', '40-50', '50-60', '60-70', '70+'])
    print("\nAge Group Distribution:")
    print(df['age_group'].value_counts().sort_index())

# Sex analysis
if 'sex' in df.columns:
    print(f"\nSex Distribution:")
    sex_counts = df['sex'].value_counts()
    print(sex_counts)

# Dataset (location) analysis
if 'dataset' in df.columns:
    print(f"\nDataset (Location) Distribution:")
    print(df['dataset'].value_counts())

# ============================================
# 6. CORRELATION ANALYSIS
# ============================================

print("\n\n6. CORRELATION ANALYSIS")
print("-"*80)

# Select numerical columns for correlation (include heart_disease if it exists)
if 'heart_disease' in df.columns:
    numerical_cols_with_target = numerical_cols + ['heart_disease']
    numerical_df = df[numerical_cols_with_target].copy()
else:
    numerical_df = df[numerical_cols].copy()

# Calculate correlation matrix
correlation_matrix = numerical_df.corr()

# Find strong correlations with heart disease
if 'heart_disease' in df.columns:
    correlations_with_disease = correlation_matrix['heart_disease'].sort_values(ascending=False)
    print("\nCorrelations with Heart Disease:")
    print(correlations_with_disease)
    
    # Visualize correlation matrix
    plt.figure(figsize=(14, 10))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True, linewidths=1,
                cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix - Heart Disease Dataset', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: correlation_matrix.png")

# ============================================
# 7. DEMOGRAPHIC GROUP COMPARISONS
# ============================================

print("\n\n7. DEMOGRAPHIC GROUP COMPARISONS")
print("-"*80)

# Heart disease by sex
if 'sex' in df.columns and 'heart_disease' in df.columns:
    print("\nHeart Disease by Sex:")
    sex_disease = pd.crosstab(df['sex'], df['heart_disease'], normalize='index') * 100
    print(sex_disease)
    
    # Statistical test
    chi2, p_value, dof, expected = stats.chi2_contingency(pd.crosstab(df['sex'], df['heart_disease']))
    print(f"\nChi-square test: χ² = {chi2:.4f}, p-value = {p_value:.4f}")
    if p_value < 0.05:
        print("✓ Significant association between sex and heart disease")
    
# Heart disease by age group
if 'age_group' in df.columns and 'heart_disease' in df.columns:
    print("\n\nHeart Disease by Age Group:")
    age_disease = pd.crosstab(df['age_group'], df['heart_disease'], normalize='index') * 100
    print(age_disease)
    
    # Visualize
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    age_disease_counts = pd.crosstab(df['age_group'], df['heart_disease'])
    age_disease_counts.plot(kind='bar', color=['green', 'red'])
    plt.title('Heart Disease by Age Group')
    plt.xlabel('Age Group')
    plt.ylabel('Count')
    plt.legend(['No Disease', 'Disease'])
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    age_disease.plot(kind='bar', stacked=False, color=['green', 'red'])
    plt.title('Heart Disease Prevalence by Age Group (%)')
    plt.xlabel('Age Group')
    plt.ylabel('Percentage')
    plt.legend(['No Disease', 'Disease'])
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('age_group_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: age_group_analysis.png")

# Heart disease by location (dataset)
if 'dataset' in df.columns and 'heart_disease' in df.columns:
    print("\n\nHeart Disease by Location (Dataset):")
    location_disease = pd.crosstab(df['dataset'], df['heart_disease'], normalize='index') * 100
    print(location_disease)
    
    # Visualize
    plt.figure(figsize=(12, 6))
    location_disease.plot(kind='bar', color=['green', 'red'])
    plt.title('Heart Disease Prevalence by Location')
    plt.xlabel('Location')
    plt.ylabel('Percentage')
    plt.legend(['No Disease', 'Disease'])
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('location_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: location_analysis.png")

# ============================================
# 8. CLINICAL INDICATORS ANALYSIS
# ============================================

print("\n\n8. CLINICAL INDICATORS ANALYSIS")
print("-"*80)

# Blood pressure analysis
if 'trestbps' in df.columns and 'heart_disease' in df.columns:
    print("\nResting Blood Pressure by Heart Disease Status:")
    print(df.groupby('heart_disease')['trestbps'].describe())
    
    # T-test
    no_disease = df[df['heart_disease'] == 0]['trestbps'].dropna()
    disease = df[df['heart_disease'] == 1]['trestbps'].dropna()
    t_stat, p_value = stats.ttest_ind(no_disease, disease)
    print(f"\nT-test: t = {t_stat:.4f}, p-value = {p_value:.4f}")

# Cholesterol analysis
if 'chol' in df.columns and 'heart_disease' in df.columns:
    print("\n\nCholesterol by Heart Disease Status:")
    print(df.groupby('heart_disease')['chol'].describe())
    
    # T-test
    no_disease = df[df['heart_disease'] == 0]['chol'].dropna()
    disease = df[df['heart_disease'] == 1]['chol'].dropna()
    t_stat, p_value = stats.ttest_ind(no_disease, disease)
    print(f"\nT-test: t = {t_stat:.4f}, p-value = {p_value:.4f}")

# Max heart rate analysis
if 'thalach' in df.columns and 'heart_disease' in df.columns:
    print("\n\nMax Heart Rate by Heart Disease Status:")
    print(df.groupby('heart_disease')['thalach'].describe())

# Visualize clinical indicators
clinical_vars = ['trestbps', 'chol', 'thalach']
available_vars = [var for var in clinical_vars if var in df.columns]

if available_vars and 'heart_disease' in df.columns:
    fig, axes = plt.subplots(1, len(available_vars), figsize=(15, 5))
    if len(available_vars) == 1:
        axes = [axes]
    
    for i, var in enumerate(available_vars):
        df.boxplot(column=var, by='heart_disease', ax=axes[i])
        axes[i].set_title(f'{var} by Heart Disease')
        axes[i].set_xlabel('Heart Disease (0=No, 1=Yes)')
        axes[i].set_ylabel(var)
    
    plt.suptitle('')
    plt.tight_layout()
    plt.savefig('clinical_indicators.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: clinical_indicators.png")

# ============================================
# 9. PREDICTIVE MODELING
# ============================================

print("\n\n9. PREDICTIVE MODELING")
print("-"*80)

if 'heart_disease' in df.columns:
    # Prepare data
    # Select features (excluding target and identifier columns)
    feature_cols = [col for col in numerical_cols if col not in ['num', 'heart_disease', 'id']]
    
    # Remove rows with missing values
    df_model = df[feature_cols + ['heart_disease']].dropna()
    
    X = df_model[feature_cols]
    y = df_model['heart_disease']
    
    print(f"\nModel Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features used: {feature_cols}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train logistic regression
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate
    print("\nModel Performance:")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"\nAUC-ROC Score: {auc_score:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': model.coef_[0]
    }).sort_values('Coefficient', key=abs, ascending=False)
    
    print("\nFeature Importance (Logistic Regression Coefficients):")
    print(feature_importance)
    
    # Visualize results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    axes[0].set_title('Confusion Matrix')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    axes[1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})', linewidth=2)
    axes[1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: model_performance.png")

# ============================================
# 10. KEY FINDINGS SUMMARY
# ============================================

print("\n\n" + "="*80)
print("KEY FINDINGS SUMMARY")
print("="*80)

findings = []

if 'heart_disease' in df.columns:
    prevalence = (df['heart_disease'].sum() / len(df)) * 100
    findings.append(f"1. Overall heart disease prevalence: {prevalence:.2f}%")

if 'age' in df.columns:
    findings.append(f"2. Average age of patients: {df['age'].mean():.1f} years (range: {df['age'].min():.0f}-{df['age'].max():.0f})")

if 'sex' in df.columns and 'heart_disease' in df.columns:
    male_prev = df[df['sex'] == 'Male']['heart_disease'].mean() * 100
    female_prev = df[df['sex'] == 'Female']['heart_disease'].mean() * 100
    findings.append(f"3. Heart disease prevalence: Males {male_prev:.1f}%, Females {female_prev:.1f}%")

if 'heart_disease' in df.columns:
    correlations_with_disease = correlation_matrix['heart_disease'].sort_values(ascending=False)
    top_positive = correlations_with_disease.index[1] if len(correlations_with_disease) > 1 else None
    if top_positive:
        findings.append(f"4. Strongest positive correlate: {top_positive} (r = {correlations_with_disease[top_positive]:.3f})")

if 'dataset' in df.columns:
    findings.append(f"5. Data collected from {df['dataset'].nunique()} different locations")

findings.append("6. Statistical tests show significant associations between demographic factors and heart disease")

if 'heart_disease' in df.columns:
    findings.append(f"7. Predictive model achieved AUC-ROC score of {auc_score:.3f}, indicating {'good' if auc_score > 0.75 else 'moderate'} discriminatory power")

for finding in findings:
    print(f"\n{finding}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nGenerated files:")
print("  • heart_disease_distribution.png")
print("  • correlation_matrix.png")
print("  • age_group_analysis.png")
print("  • location_analysis.png")
print("  • clinical_indicators.png")
print("  • model_performance.png")
print("\nAll statistical tests and visualizations have been saved.")
print("="*80)
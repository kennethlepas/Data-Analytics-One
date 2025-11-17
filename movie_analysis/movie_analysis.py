import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print("MOVIE DATABASE CLEANING & ANALYSIS")
print("="*70)

# ============================================
# STEP 1: LOAD DATA
# ============================================

def load_data(filepath):
    """Load the movie database"""
    print("\n📂 LOADING DATA...")
    
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    
    print(f"✓ Loaded {len(df)} records")
    print(f"✓ Columns: {list(df.columns)}")
    
    return df

# ============================================
# STEP 2: REMOVE DUPLICATES
# ============================================

def remove_duplicates(df):
    """Remove duplicate movie entries"""
    print("\n" + "="*70)
    print("🗑️  REMOVING DUPLICATES")
    print("="*70)
    
    initial_count = len(df)
    print(f"Initial record count: {initial_count}")
    
    # Check for exact duplicates
    exact_duplicates = df.duplicated().sum()
    print(f"\nExact duplicate rows: {exact_duplicates}")
    
    # Check for duplicates based on movie name
    name_duplicates = df.duplicated(subset=['Movie Name'], keep='first').sum()
    print(f"Duplicate movie names: {name_duplicates}")
    
    # Show duplicate movies before removal
    if name_duplicates > 0:
        print("\n📋 Duplicate movies found:")
        duplicate_names = df[df.duplicated(subset=['Movie Name'], keep=False)]['Movie Name'].unique()
        for name in duplicate_names[:5]:  # Show first 5
            count = df[df['Movie Name'] == name].shape[0]
            print(f"  • '{name}' appears {count} times")
        
        if len(duplicate_names) > 5:
            print(f"  ... and {len(duplicate_names) - 5} more")
    
    # Remove duplicates - keep first occurrence
    df_cleaned = df.drop_duplicates(subset=['Movie Name'], keep='first')
    
    removed_count = initial_count - len(df_cleaned)
    print(f"\n✓ Removed {removed_count} duplicate records")
    print(f"✓ Remaining records: {len(df_cleaned)}")
    
    return df_cleaned

# ============================================
# STEP 3: STANDARDIZE AMOUNTS TO 2 DECIMAL PLACES
# ============================================

def standardize_amounts(df):
    """Standardize all numeric amounts to 2 decimal places"""
    print("\n" + "="*70)
    print("💰 STANDARDIZING AMOUNTS TO 2 DECIMAL PLACES")
    print("="*70)
    
    # Identify numeric columns (amounts, ratings, etc.)
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\nNumeric columns found: {len(numeric_columns)}")
    
    for col in numeric_columns:
        if col in df.columns:
            # Show before
            before_sample = df[col].head(3).tolist()
            
            # Round to 2 decimal places
            df[col] = df[col].round(2)
            
            # Show after
            after_sample = df[col].head(3).tolist()
            
            print(f"\n{col}:")
            print(f"  Before: {before_sample}")
            print(f"  After:  {after_sample}")
    
    print("\n✓ All amounts standardized to 2 decimal places")
    
    return df

# ============================================
# STEP 4: DATA QUALITY REPORT
# ============================================

def data_quality_report(df):
    """Generate data quality report"""
    print("\n" + "="*70)
    print("📊 DATA QUALITY REPORT")
    print("="*70)
    
    print(f"\n📈 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    print("\n🔍 Missing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    
    for col in df.columns:
        if missing[col] > 0:
            print(f"  • {col}: {missing[col]} ({missing_pct[col]}%)")
    
    if missing.sum() == 0:
        print("  ✓ No missing values found!")
    
    print("\n📋 Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  • {col}: {dtype}")
    
    return df

# ============================================
# QUESTION 1: CRITICS' RATINGS VS AUDIENCE SCORES CORRELATION
# ============================================

def analyze_critics_vs_audience(df):
    """
    Question: Are critics' ratings correlated with audience scores?
    
    Assumption: 
    - DirectorsRating & WritersRating = Critics' scores
    - Rating = Audience/General rating
    """
    print("\n" + "="*70)
    print("❓ QUESTION 1: ARE CRITICS' RATINGS CORRELATED WITH AUDIENCE SCORES?")
    print("="*70)
    
    # Define what we consider critics vs audience
    critics_cols = []
    audience_cols = []
    
    if 'DirectorsRating' in df.columns:
        critics_cols.append('DirectorsRating')
    if 'WritersRating' in df.columns:
        critics_cols.append('WritersRating')
    if 'Rating' in df.columns:
        audience_cols.append('Rating')
    
    if not critics_cols or not audience_cols:
        print("❌ Cannot perform analysis - missing rating columns")
        return
    
    # Create combined critics score
    df['CriticsScore'] = df[critics_cols].mean(axis=1)
    df['AudienceScore'] = df[audience_cols].mean(axis=1)
    
    # Remove missing values
    valid_data = df[['CriticsScore', 'AudienceScore']].dropna()
    
    print(f"\n📊 Analysis based on {len(valid_data)} movies with complete ratings")
    print(f"\nCritics Score (avg of {', '.join(critics_cols)}):")
    print(f"  Mean: {valid_data['CriticsScore'].mean():.2f}")
    print(f"  Std Dev: {valid_data['CriticsScore'].std():.2f}")
    print(f"  Range: {valid_data['CriticsScore'].min():.2f} - {valid_data['CriticsScore'].max():.2f}")
    
    print(f"\nAudience Score (from {', '.join(audience_cols)}):")
    print(f"  Mean: {valid_data['AudienceScore'].mean():.2f}")
    print(f"  Std Dev: {valid_data['AudienceScore'].std():.2f}")
    print(f"  Range: {valid_data['AudienceScore'].min():.2f} - {valid_data['AudienceScore'].max():.2f}")
    
    # Calculate correlation
    correlation, p_value = stats.pearsonr(valid_data['CriticsScore'], 
                                          valid_data['AudienceScore'])
    
    print("\n" + "-"*70)
    print("🎯 CORRELATION RESULTS:")
    print("-"*70)
    print(f"Pearson Correlation Coefficient: {correlation:.4f}")
    print(f"P-value: {p_value:.6f}")
    print(f"Statistical Significance: {'YES ✓' if p_value < 0.05 else 'NO ✗'}")
    
    # Interpret correlation
    print("\n📝 INTERPRETATION:")
    if abs(correlation) < 0.3:
        strength = "WEAK"
        interpretation = "Critics and audiences have very different opinions!"
    elif abs(correlation) < 0.7:
        strength = "MODERATE"
        interpretation = "Critics and audiences somewhat agree, but with notable differences."
    else:
        strength = "STRONG"
        interpretation = "Critics and audiences largely agree on movie quality!"
    
    print(f"  Correlation Strength: {strength}")
    print(f"  {interpretation}")
    
    if correlation > 0:
        print(f"  Direction: POSITIVE (when critics like it, audiences tend to like it too)")
    else:
        print(f"  Direction: NEGATIVE (when critics like it, audiences tend to dislike it)")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(valid_data['CriticsScore'], valid_data['AudienceScore'], 
                alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
    
    # Add regression line
    z = np.polyfit(valid_data['CriticsScore'], valid_data['AudienceScore'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid_data['CriticsScore'].min(), 
                         valid_data['CriticsScore'].max(), 100)
    ax1.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, 
             label=f'Trend Line (r={correlation:.3f})')
    
    ax1.set_xlabel('Critics Score', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Audience Score', fontsize=12, fontweight='bold')
    ax1.set_title('Critics vs Audience Ratings', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Distribution comparison
    ax2 = axes[1]
    ax2.hist(valid_data['CriticsScore'], bins=20, alpha=0.5, label='Critics', 
             edgecolor='black')
    ax2.hist(valid_data['AudienceScore'], bins=20, alpha=0.5, label='Audience', 
             edgecolor='black')
    ax2.set_xlabel('Rating', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title('Rating Distributions', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('critics_vs_audience_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved: 'critics_vs_audience_analysis.png'")
    plt.show()
    
    return df

# ============================================
# QUESTION 2: GENRES WITH HIGHEST AVERAGE RATING
# ============================================

def analyze_genres_ratings(df):
    """
    Question: What genres have the highest average rating?
    
    Note: Since genres aren't explicitly in the data, we'll analyze
    by other meaningful categories like Year, Director patterns, etc.
    """
    print("\n" + "="*70)
    print("❓ QUESTION 2: WHAT CATEGORIES HAVE THE HIGHEST AVERAGE RATING?")
    print("="*70)
    
    # Create average rating if not exists
    rating_cols = ['Rating', 'DirectorsRating', 'WritersRating']
    available_ratings = [col for col in rating_cols if col in df.columns]
    
    if available_ratings:
        df['AverageRating'] = df[available_ratings].mean(axis=1)
    else:
        print("❌ No rating columns available")
        return df
    
    print("\n📊 Since genre data is not explicitly available, analyzing by:")
    print("  1. Decade")
    print("  2. Top Directors")
    print("  3. Rating Categories")
    
    # Analysis 1: By Decade
    if 'Date' in df.columns:
        df['Year'] = pd.to_numeric(df['Date'], errors='coerce')
        df['Decade'] = (df['Year'] // 10) * 10
        
        decade_stats = df.groupby('Decade').agg({
            'AverageRating': ['mean', 'count', 'std']
        }).round(2)
        decade_stats.columns = ['Avg_Rating', 'Movie_Count', 'Std_Dev']
        decade_stats = decade_stats.sort_values('Avg_Rating', ascending=False)
        
        print("\n" + "-"*70)
        print("🎬 RATINGS BY DECADE:")
        print("-"*70)
        print(decade_stats.to_string())
        
        print(f"\n🏆 HIGHEST RATED DECADE: {decade_stats.index[0]:.0f}s")
        print(f"   Average Rating: {decade_stats.iloc[0]['Avg_Rating']:.2f}")
        print(f"   Number of Movies: {decade_stats.iloc[0]['Movie_Count']:.0f}")
    
    # Analysis 2: By Director (Top 10)
    if 'Director' in df.columns:
        director_stats = df.groupby('Director').agg({
            'AverageRating': ['mean', 'count']
        }).round(2)
        director_stats.columns = ['Avg_Rating', 'Movie_Count']
        
        # Filter directors with at least 2 movies
        director_stats = director_stats[director_stats['Movie_Count'] >= 2]
        director_stats = director_stats.sort_values('Avg_Rating', ascending=False).head(10)
        
        print("\n" + "-"*70)
        print("🎥 TOP 10 DIRECTORS BY AVERAGE RATING (min 2 movies):")
        print("-"*70)
        print(director_stats.to_string())
        
        if len(director_stats) > 0:
            print(f"\n🏆 HIGHEST RATED DIRECTOR: {director_stats.index[0]}")
            print(f"   Average Rating: {director_stats.iloc[0]['Avg_Rating']:.2f}")
            print(f"   Number of Movies: {director_stats.iloc[0]['Movie_Count']:.0f}")
    
    # Analysis 3: Rating Categories
    df['RatingCategory'] = pd.cut(df['AverageRating'], 
                                   bins=[0, 1.5, 2.5, 3.5, 5.0],
                                   labels=['Poor (0-1.5)', 'Fair (1.5-2.5)', 
                                          'Good (2.5-3.5)', 'Excellent (3.5-5.0)'])
    
    category_dist = df['RatingCategory'].value_counts().sort_index()
    
    print("\n" + "-"*70)
    print("📊 MOVIE DISTRIBUTION BY RATING CATEGORY:")
    print("-"*70)
    for category, count in category_dist.items():
        pct = (count / len(df) * 100)
        print(f"  {category}: {count} movies ({pct:.1f}%)")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Ratings by Decade
    if 'Decade' in df.columns:
        ax1 = axes[0, 0]
        decade_avg = df.groupby('Decade')['AverageRating'].mean().sort_index()
        bars1 = ax1.bar(decade_avg.index, decade_avg.values, 
                        edgecolor='black', alpha=0.7, width=8)
        ax1.set_xlabel('Decade', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Average Rating', fontsize=12, fontweight='bold')
        ax1.set_title('Average Rating by Decade', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Color the highest bar
        max_idx = decade_avg.argmax()
        bars1[max_idx].set_color('gold')
        bars1[max_idx].set_edgecolor('darkgoldenrod')
        bars1[max_idx].set_linewidth(2)
    
    # Plot 2: Top 10 Directors
    if 'Director' in df.columns and len(director_stats) > 0:
        ax2 = axes[0, 1]
        top_directors = director_stats.head(10)
        bars2 = ax2.barh(range(len(top_directors)), top_directors['Avg_Rating'].values,
                         edgecolor='black', alpha=0.7)
        ax2.set_yticks(range(len(top_directors)))
        ax2.set_yticklabels(top_directors.index, fontsize=9)
        ax2.set_xlabel('Average Rating', fontsize=12, fontweight='bold')
        ax2.set_title('Top 10 Directors by Average Rating', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        bars2[0].set_color('gold')
        bars2[0].set_edgecolor('darkgoldenrod')
        bars2[0].set_linewidth(2)
    
    # Plot 3: Rating Distribution
    ax3 = axes[1, 0]
    df['AverageRating'].hist(bins=30, ax=ax3, edgecolor='black', alpha=0.7)
    ax3.axvline(df['AverageRating'].mean(), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {df["AverageRating"].mean():.2f}')
    ax3.axvline(df['AverageRating'].median(), color='green', linestyle='--', 
                linewidth=2, label=f'Median: {df["AverageRating"].median():.2f}')
    ax3.set_xlabel('Average Rating', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Number of Movies', fontsize=12, fontweight='bold')
    ax3.set_title('Overall Rating Distribution', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Rating Categories Pie Chart
    ax4 = axes[1, 1]
    colors = ['#ff6b6b', '#ffd93d', '#6bcf7f', '#4ecdc4']
    ax4.pie(category_dist.values, labels=category_dist.index, autopct='%1.1f%%',
            colors=colors, startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax4.set_title('Movie Distribution by Rating Category', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('genre_category_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved: 'genre_category_analysis.png'")
    plt.show()
    
    return df

# ============================================
# STEP 5: SAVE CLEANED DATA
# ============================================

def save_cleaned_data(df, output_file='cleaned_movie_data.csv'):
    """Save the cleaned dataset"""
    print("\n" + "="*70)
    print("💾 SAVING CLEANED DATA")
    print("="*70)
    
    df.to_csv(output_file, index=False)
    print(f"✓ Cleaned data saved to: '{output_file}'")
    print(f"✓ Total records: {len(df)}")
    print(f"✓ Total columns: {len(df.columns)}")
    
    return df

# ============================================
# MAIN EXECUTION
# ============================================

def main(filepath):
    """Main execution pipeline"""
    
    # Step 1: Load data
    df = load_data(filepath)
    
    # Step 2: Remove duplicates
    df = remove_duplicates(df)
    
    # Step 3: Standardize amounts
    df = standardize_amounts(df)
    
    # Step 4: Data quality report
    df = data_quality_report(df)
    
    # Step 5: Answer Question 1 - Critics vs Audience
    df = analyze_critics_vs_audience(df)
    
    # Step 6: Answer Question 2 - Genres/Categories with highest ratings
    df = analyze_genres_ratings(df)
    
    # Step 7: Save cleaned data
    df = save_cleaned_data(df)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE!")
    print("="*70)
    print("\n📁 Generated Files:")
    print("  1. cleaned_movie_data.csv")
    print("  2. critics_vs_audience_analysis.png")
    print("  3. genre_category_analysis.png")
    
    return df

# Run the analysis
if __name__ == "__main__":
    # Update this path to your file
    filepath = "MovieDB.xlsx"  # or "MovieDB.csv"
    
    try:
        df_final = main(filepath)
    except FileNotFoundError:
        print(f"\n❌ Error: File '{filepath}' not found!")
        print("Please ensure the file is in the same directory as this script.")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
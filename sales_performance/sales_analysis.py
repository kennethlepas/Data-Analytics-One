import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================
# CONFIGURATION - Set to True to save charts
# ============================================
SAVE_VISUALIZATIONS = True  # Change to False to disable chart generation

# Test if matplotlib backend is working
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for file saving
    print("✅ Matplotlib backend configured successfully")
except Exception as e:
    print(f"⚠️ Warning: Matplotlib configuration issue: {e}")

# ============================================
# STEP 1: LOAD AND EXPLORE DATA
# ============================================

print("="*70)
print(" FREQUENCY-BASED PERFORMANCE ANALYSIS ".center(70, "="))
print("="*70)

# Load the dataset
df = pd.read_csv('Q1 Dataset.csv', encoding='latin1')

print("\n📊 INITIAL DATA EXPLORATION")
print("-" * 70)
print(f"Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumns: {', '.join(df.columns.tolist())}")
print("\nFirst 5 rows:")
print(df.head())

# ============================================
# STEP 2: DATA CLEANING
# ============================================

print("\n" + "="*70)
print(" DATA CLEANING PROCESS ".center(70, "="))
print("="*70)

# Check for missing values
print("\n🔍 Missing Values Analysis:")
missing_summary = df.isnull().sum()
if missing_summary.sum() > 0:
    print(missing_summary[missing_summary > 0])
else:
    print("✅ No missing values found!")

# Check for duplicates
duplicate_count = df.duplicated().sum()
print(f"\n🔍 Duplicate Rows: {duplicate_count}")
if duplicate_count > 0:
    df = df.drop_duplicates()
    print(f"✅ Removed {duplicate_count} duplicate rows")

# Convert dates
print("\n📅 Converting Date Columns...")
df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y', errors='coerce')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y', errors='coerce')

missing_dates = df['Order Date'].isnull().sum()
if missing_dates > 0:
    print(f"⚠️  {missing_dates} rows with invalid dates will be removed")
    df = df.dropna(subset=['Order Date'])
    
if len(df) == 0:
    print("\n❌ ERROR: No valid data remaining after date conversion!")
    exit()
    
print(f"✅ Date conversion successful!")
print(f"   Date range: {df['Order Date'].min().strftime('%Y-%m-%d')} to {df['Order Date'].max().strftime('%Y-%m-%d')}")

# Convert Sales to numeric (still needed for some metrics)
if df['Sales'].dtype == 'object':
    print("\n💰 Converting Sales Column to Numeric...")
    df['Sales'] = df['Sales'].astype(str).str.strip().str.replace(',', '').str.replace(' ', '')
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce')
    
    invalid_sales = df['Sales'].isnull().sum()
    if invalid_sales > 0:
        print(f"⚠️  Removing {invalid_sales} rows with invalid Sales values")
        df = df.dropna(subset=['Sales'])
    print("✅ Sales column converted successfully")

# Standardize text columns
text_columns = ['Ship Mode', 'Segment', 'Country', 'City', 'State', 
                'Region', 'Category', 'Sub-Category', 'Product Name']

for col in text_columns:
    if col in df.columns:
        df[col] = df[col].str.strip().str.title()

# Create time-based features
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Month_Name'] = df['Order Date'].dt.month_name()
df['Quarter'] = df['Order Date'].dt.quarter
df['Day_of_Week'] = df['Order Date'].dt.day_name()
df['Week'] = df['Order Date'].dt.isocalendar().week

print(f"\n✅ Cleaned Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nSample of cleaned data:")
print(df[['Order Date', 'Year', 'Month_Name', 'Category', 'Order ID']].head())

# ============================================
# STEP 3: ANSWER KEY QUESTION 1
# Which products should be promoted? (FREQUENCY-BASED)
# ============================================

print("\n" + "="*70)
print(" KEY QUESTION 1: WHICH PRODUCTS SHOULD BE PROMOTED? ".center(70, "="))
print(" (BASED ON ORDER FREQUENCY) ".center(70, " "))
print("="*70)

# Top products by order frequency
print("\n🔥 TOP 10 MOST FREQUENTLY ORDERED PRODUCTS")
print("-" * 70)
top_products_frequency = df.groupby('Product Name').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Times_Ordered=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique()),
    Total_Sales=('Sales', 'sum') 
).round(2).sort_values('Unique_Orders', ascending=False).head(10)

for idx, (product, row) in enumerate(top_products_frequency.iterrows(), 1):
    product_display = product[:60] + '...' if len(product) > 60 else product
    print(f"\n{idx}. {product_display}")
    print(f"   📦 Unique Orders: {row['Unique_Orders']:.0f}")
    print(f"   🔄 Times Ordered: {row['Times_Ordered']:.0f}")
    print(f"   📊 Avg Items/Order: {row['Avg_Items_Per_Order']:.2f}")
    print(f"   💵 Total Sales (ref): ${row['Total_Sales']:,.2f}")

# Products that appear in multiple orders (high repeat rate)
print("\n\n⭐ PRODUCTS WITH HIGHEST REPEAT ORDER RATE")
print("-" * 70)
repeat_products = df.groupby('Product Name').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Appearances=('Product ID', 'count')
).round(2)
repeat_products['Repeat_Rate'] = (repeat_products['Total_Appearances'] / repeat_products['Unique_Orders']).round(2)
repeat_products = repeat_products.query('Unique_Orders >= 5').sort_values('Repeat_Rate', ascending=False).head(10)

for idx, (product, row) in enumerate(repeat_products.iterrows(), 1):
    product_display = product[:60] + '...' if len(product) > 60 else product
    print(f"\n{idx}. {product_display}")
    print(f"   📦 Unique Orders: {row['Unique_Orders']:.0f}")
    print(f"   🔄 Total Appearances: {row['Total_Appearances']:.0f}")
    print(f"   ⭐ Repeat Rate: {row['Repeat_Rate']:.2f}x per order")

# UNDERPERFORMING PRODUCTS THAT NEED PROMOTION
print("\n\n🎯 UNDERPERFORMING PRODUCTS TO PROMOTE (Low Frequency, Need Boost)")
print("-" * 70)
print("Products with potential but low order frequency - prime candidates for promotion")

underperforming_products = df.groupby('Product Name').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Appearances=('Product ID', 'count'),
    Total_Sales=('Sales', 'sum')
).round(2)

# Filter: Products that have been sold but not frequently (between 1-10 orders)
# These have potential but need a push
underperforming_products = underperforming_products.query('Unique_Orders >= 1 & Unique_Orders <= 10').sort_values('Unique_Orders', ascending=True).head(15)

for idx, (product, row) in enumerate(underperforming_products.iterrows(), 1):
    product_display = product[:60] + '...' if len(product) > 60 else product
    print(f"\n{idx}. {product_display}")
    print(f"   📦 Only {row['Unique_Orders']:.0f} orders - NEEDS PROMOTION!")
    print(f"   🔄 Total Items Sold: {row['Total_Appearances']:.0f}")
    print(f"   💵 Revenue Potential: ${row['Total_Sales']:,.2f}")
    print(f"   💡 Action: Feature in campaigns, offer discounts, bundle with popular items")

# Low-performing categories that need attention
print("\n\n📉 CATEGORIES NEEDING PROMOTION (Low Order Frequency)")
print("-" * 70)

category_order_freq = df.groupby('Category').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count')
).sort_values('Unique_Orders', ascending=True)

print("Categories with lowest customer engagement:")
for idx, (category, row) in enumerate(category_order_freq.iterrows(), 1):
    print(f"\n{idx}. {category}")
    print(f"   📦 Only {row['Unique_Orders']:.0f} orders")
    print(f"   📊 Total Items: {row['Total_Items']:.0f}")
    print(f"   💡 Recommendation: Run targeted promotions, create awareness campaigns")

# Low-performing sub-categories
print("\n\n🎯 SUB-CATEGORIES TO PROMOTE (Bottom 10 by Frequency)")
print("-" * 70)

subcategory_low = df.groupby('Sub-Category').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count')
).sort_values('Unique_Orders', ascending=True).head(10)

for idx, (subcat, row) in enumerate(subcategory_low.iterrows(), 1):
    print(f"{idx:2d}. {subcat:20s} | Only {row['Unique_Orders']:>4.0f} orders | {row['Total_Items']:>4.0f} items | 🎯 PROMOTE THIS!")

# Regions with low order frequency (need marketing push)
print("\n\n🌍 REGIONS NEEDING MARKETING BOOST (Low Order Frequency)")
print("-" * 70)

region_low = df.groupby('Region').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count')
).sort_values('Unique_Orders', ascending=True)

for idx, (region, row) in enumerate(region_low.iterrows(), 1):
    print(f"\n{idx}. {region}")
    print(f"   📦 Only {row['Unique_Orders']:.0f} orders - NEEDS ATTENTION!")
    print(f"   📊 Total Items: {row['Total_Items']:.0f}")
    print(f"   💡 Action: Increase regional advertising, local partnerships, targeted campaigns")

# ============================================
# CATEGORY PERFORMANCE (FREQUENCY-BASED)
# ============================================

print("\n\n📂 CATEGORY PERFORMANCE (BASED ON ORDER FREQUENCY)")
print("-" * 70)

# For each order, count how many times each category appears
category_performance = df.groupby('Category').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Unique_Products=('Product Name', 'nunique'),
    Total_Sales=('Sales', 'sum')  # For reference
).round(2).sort_values('Unique_Orders', ascending=False)

for idx, (category, row) in enumerate(category_performance.iterrows(), 1):
    print(f"\n{idx}. {category}")
    print(f"   📦 Appears in {row['Unique_Orders']:.0f} unique orders")
    print(f"   📊 Total Items Sold: {row['Total_Items']:.0f}")
    print(f"   🎯 Product Variety: {row['Unique_Products']:.0f} different products")
    print(f"   📈 Avg Items per Order: {(row['Total_Items']/row['Unique_Orders']):.2f}")
    print(f"   💵 Total Sales (ref): ${row['Total_Sales']:,.2f}")

print("\n\n🎯 TOP 15 SUB-CATEGORIES BY ORDER FREQUENCY")
print("-" * 70)
subcategory_performance = df.groupby('Sub-Category').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2).sort_values('Unique_Orders', ascending=False).head(15)

for idx, (subcat, row) in enumerate(subcategory_performance.iterrows(), 1):
    print(f"{idx:2d}. {subcat:20s} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg/Order: {row['Avg_Items_Per_Order']:>5.2f}")

# ============================================
# CO-PURCHASE ANALYSIS
# ============================================

print("\n\n🤝 CO-PURCHASE ANALYSIS (Categories bought together)")
print("-" * 70)

# For each order, find which categories appear together
order_categories = df.groupby('Order ID')['Category'].apply(lambda x: list(x.unique())).reset_index()
order_categories['Category_Count'] = order_categories['Category'].apply(len)

# Orders with multiple categories
multi_cat_orders = order_categories[order_categories['Category_Count'] > 1]
print(f"\n📊 Orders with multiple categories: {len(multi_cat_orders)} ({len(multi_cat_orders)/len(order_categories)*100:.1f}%)")

# Find most common category combinations
from collections import Counter
category_pairs = []
for cats in multi_cat_orders['Category']:
    if len(cats) >= 2:
        cats_sorted = sorted(cats)
        for i in range(len(cats_sorted)):
            for j in range(i+1, len(cats_sorted)):
                category_pairs.append((cats_sorted[i], cats_sorted[j]))

pair_counts = Counter(category_pairs).most_common(10)
print("\n🔗 Top Category Co-Purchases:")
for idx, (pair, count) in enumerate(pair_counts, 1):
    print(f"{idx:2d}. {pair[0]} + {pair[1]}: {count} orders")

# ============================================
# STEP 4: ANSWER KEY QUESTION 2
# When are orders typically highest/lowest? (FREQUENCY-BASED)
# ============================================

print("\n\n" + "="*70)
print(" KEY QUESTION 2: WHEN ARE ORDERS TYPICALLY HIGHEST/LOWEST? ".center(70, "="))
print(" (BASED ON ORDER FREQUENCY) ".center(70, " "))
print("="*70)

# Monthly analysis by order count
print("\n📅 MONTHLY ORDER FREQUENCY ANALYSIS")
print("-" * 70)
monthly_orders = df.groupby('Month_Name').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2)

month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
monthly_orders = monthly_orders.reindex(month_order)

print("\nMonthly Order Frequency:")
for month, row in monthly_orders.iterrows():
    print(f"{month:12s} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg Items/Order: {row['Avg_Items_Per_Order']:>5.2f}")

# Find peak and low months
best_month = monthly_orders['Unique_Orders'].idxmax()
worst_month = monthly_orders['Unique_Orders'].idxmin()
best_month_orders = monthly_orders.loc[best_month, 'Unique_Orders']
worst_month_orders = monthly_orders.loc[worst_month, 'Unique_Orders']

print(f"\n🔥 HIGHEST ORDER MONTH: {best_month}")
print(f"   📦 Total Orders: {best_month_orders:.0f}")
print(f"   📊 Items Ordered: {monthly_orders.loc[best_month, 'Total_Items']:.0f}")

print(f"\n❄️  LOWEST ORDER MONTH: {worst_month}")
print(f"   📦 Total Orders: {worst_month_orders:.0f}")
print(f"   📊 Items Ordered: {monthly_orders.loc[worst_month, 'Total_Items']:.0f}")

order_variance = ((best_month_orders - worst_month_orders) / worst_month_orders * 100)
print(f"\n📊 Order Variance: {best_month} has {order_variance:.1f}% more orders than {worst_month}")

# Quarterly analysis by orders
print("\n\n📊 QUARTERLY ORDER TRENDS")
print("-" * 70)
quarterly_orders = df.groupby('Quarter').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2)

for quarter, row in quarterly_orders.iterrows():
    print(f"Q{quarter} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg Items/Order: {row['Avg_Items_Per_Order']:>5.2f}")

best_quarter = quarterly_orders['Unique_Orders'].idxmax()
worst_quarter = quarterly_orders['Unique_Orders'].idxmin()
print(f"\n🏆 Most Active Quarter: Q{best_quarter} ({quarterly_orders.loc[best_quarter, 'Unique_Orders']:.0f} orders)")
print(f"📉 Slowest Quarter: Q{worst_quarter} ({quarterly_orders.loc[worst_quarter, 'Unique_Orders']:.0f} orders)")

# Day of week analysis by orders
print("\n\n📆 DAY OF WEEK ORDER FREQUENCY")
print("-" * 70)
dow_orders = df.groupby('Day_of_Week').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2)

dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_orders = dow_orders.reindex(dow_order)

for day, row in dow_orders.iterrows():
    print(f"{day:12s} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg Items/Order: {row['Avg_Items_Per_Order']:>5.2f}")

best_day = dow_orders['Unique_Orders'].idxmax()
worst_day = dow_orders['Unique_Orders'].idxmin()
print(f"\n🔥 Busiest Day: {best_day} ({dow_orders.loc[best_day, 'Unique_Orders']:.0f} orders)")
print(f"📉 Slowest Day: {worst_day} ({dow_orders.loc[worst_day, 'Unique_Orders']:.0f} orders)")

# Year-over-year trend by orders
print("\n\n📈 YEAR-OVER-YEAR ORDER TRENDS")
print("-" * 70)
yearly_orders = df.groupby('Year').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2).sort_values('Year')

for year, row in yearly_orders.iterrows():
    print(f"{year} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg Items/Order: {row['Avg_Items_Per_Order']:>5.2f}")

if len(yearly_orders) > 1:
    years = yearly_orders.index.tolist()
    growth = ((yearly_orders.loc[years[-1], 'Unique_Orders'] - yearly_orders.loc[years[0], 'Unique_Orders']) / 
              yearly_orders.loc[years[0], 'Unique_Orders'] * 100)
    print(f"\n📊 Order Growth: {growth:+.1f}% from {years[0]} to {years[-1]}")

# ============================================
# STEP 5: REGIONAL & SEGMENT ANALYSIS (FREQUENCY-BASED)
# ============================================

print("\n\n" + "="*70)
print(" REGIONAL PERFORMANCE (BASED ON ORDER FREQUENCY) ".center(70, "="))
print("="*70)

region_performance = df.groupby('Region').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique()),
    Unique_Customers=('Customer ID', 'nunique')
).round(2).sort_values('Unique_Orders', ascending=False)

for idx, (region, row) in enumerate(region_performance.iterrows(), 1):
    print(f"\n{idx}. {region}")
    print(f"   📦 Unique Orders: {row['Unique_Orders']:.0f}")
    print(f"   📊 Total Items: {row['Total_Items']:.0f}")
    print(f"   📈 Avg Items/Order: {row['Avg_Items_Per_Order']:.2f}")
    print(f"   👥 Unique Customers: {row['Unique_Customers']:.0f}")

print("\n\n🏙️  TOP 10 CITIES BY ORDER FREQUENCY")
print("-" * 70)
city_performance = df.groupby('City').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique())
).round(2).sort_values('Unique_Orders', ascending=False).head(10)

for idx, (city, row) in enumerate(city_performance.iterrows(), 1):
    print(f"{idx:2d}. {city:25s} | Orders: {row['Unique_Orders']:>6.0f} | Items: {row['Total_Items']:>6.0f} | Avg/Order: {row['Avg_Items_Per_Order']:>5.2f}")

print("\n\n👥 CUSTOMER SEGMENT ANALYSIS (BASED ON ORDER FREQUENCY)")
print("-" * 70)
segment_performance = df.groupby('Segment').agg(
    Unique_Orders=('Order ID', 'nunique'),
    Total_Items=('Product ID', 'count'),
    Avg_Items_Per_Order=('Product ID', lambda x: len(x) / df.loc[x.index, 'Order ID'].nunique()),
    Unique_Customers=('Customer ID', 'nunique')
).round(2).sort_values('Unique_Orders', ascending=False)

for idx, (segment, row) in enumerate(segment_performance.iterrows(), 1):
    print(f"\n{idx}. {segment}")
    print(f"   📦 Unique Orders: {row['Unique_Orders']:.0f}")
    print(f"   📊 Total Items: {row['Total_Items']:.0f}")
    print(f"   📈 Avg Items/Order: {row['Avg_Items_Per_Order']:.2f}")
    print(f"   👥 Unique Customers: {row['Unique_Customers']:.0f}")

# ============================================
# STEP 6: OVERALL SUMMARY
# ============================================

print("\n\n" + "="*70)
print(" OVERALL SUMMARY ".center(70, "="))
print("="*70)

total_unique_orders = df['Order ID'].nunique()
total_items_sold = len(df)
avg_items_per_order = total_items_sold / total_unique_orders
total_revenue = df['Sales'].sum()

print(f"\n📊 KEY METRICS:")
print(f"   • Total Unique Orders: {total_unique_orders:,}")
print(f"   • Total Items Sold: {total_items_sold:,}")
print(f"   • Average Items per Order: {avg_items_per_order:.2f}")
print(f"   • Total Revenue (ref): ${total_revenue:,.2f}")
print(f"   • Date Range: {df['Order Date'].min().strftime('%Y-%m-%d')} to {df['Order Date'].max().strftime('%Y-%m-%d')}")
print(f"   • Unique Products: {df['Product ID'].nunique():,}")
print(f"   • Unique Customers: {df['Customer ID'].nunique():,}")
print(f"   • Avg Orders per Customer: {total_unique_orders / df['Customer ID'].nunique():.2f}")

# ============================================
# VISUALIZATIONS (FREQUENCY-BASED)
# ============================================

if SAVE_VISUALIZATIONS:
    print("\n\n" + "="*70)
    print(" GENERATING FREQUENCY-BASED VISUALIZATIONS ".center(70, "="))
    print("="*70)
    
    try:
        # 1. Top Products by Order Frequency
        print("\n📊 Creating chart 1/8: Top Products by Order Frequency...")
        plt.figure(figsize=(12, 6))
        plt.barh(range(len(top_products_frequency)), top_products_frequency['Unique_Orders'], color='steelblue')
        plt.yticks(range(len(top_products_frequency)), [name[:40] + '...' if len(name) > 40 else name 
                                               for name in top_products_frequency.index])
        plt.xlabel('Unique Orders', fontsize=12)
        plt.title('Top 10 Products by Order Frequency', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('freq_01_top_products_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_01_top_products_orders.png")
        
        # 2. Category Performance by Orders
        print("📊 Creating chart 2/8: Category Performance by Orders...")
        plt.figure(figsize=(10, 6))
        category_performance['Unique_Orders'].plot(kind='bar', color='teal')
        plt.title('Category Performance by Order Frequency', fontsize=14, fontweight='bold')
        plt.xlabel('Category', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('freq_02_category_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_02_category_orders.png")
        
        # 3. Monthly Order Trend
        print("📊 Creating chart 3/8: Monthly Order Trend...")
        monthly_trend = df.groupby(df['Order Date'].dt.to_period('M'))['Order ID'].nunique()
        plt.figure(figsize=(14, 6))
        monthly_trend.plot(kind='line', marker='o', color='green', linewidth=2, markersize=6)
        plt.title('Monthly Order Frequency Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('freq_03_monthly_orders_trend.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_03_monthly_orders_trend.png")
        
        # 4. Seasonal Order Pattern
        print("📊 Creating chart 4/8: Seasonal Order Pattern...")
        plt.figure(figsize=(12, 6))
        monthly_orders['Unique_Orders'].plot(kind='bar', color='purple', alpha=0.7)
        plt.title('Seasonal Order Pattern (by Month)', fontsize=14, fontweight='bold')
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('freq_04_seasonal_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_04_seasonal_orders.png")
        
        # 5. Regional Performance by Orders
        print("📊 Creating chart 5/8: Regional Performance by Orders...")
        plt.figure(figsize=(10, 6))
        region_performance['Unique_Orders'].plot(kind='bar', color='orange')
        plt.title('Regional Performance by Order Frequency', fontsize=14, fontweight='bold')
        plt.xlabel('Region', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('freq_05_regional_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_05_regional_orders.png")
        
        # 6. Customer Segment Performance by Orders
        print("📊 Creating chart 6/8: Customer Segment Performance...")
        plt.figure(figsize=(10, 6))
        segment_performance['Unique_Orders'].plot(kind='bar', color='crimson')
        plt.title('Customer Segment Performance by Order Frequency', fontsize=14, fontweight='bold')
        plt.xlabel('Customer Segment', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('freq_06_segment_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_06_segment_orders.png")
        
        # 7. Day of Week Order Pattern
        print("📊 Creating chart 7/8: Day of Week Order Pattern...")
        plt.figure(figsize=(12, 6))
        dow_orders['Unique_Orders'].plot(kind='bar', color='darkblue', alpha=0.7)
        plt.title('Order Frequency by Day of Week', fontsize=14, fontweight='bold')
        plt.xlabel('Day', fontsize=12)
        plt.ylabel('Unique Orders', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('freq_07_day_of_week_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_07_day_of_week_orders.png")
        
        # 8. Sub-Category Performance
        print("📊 Creating chart 8/8: Sub-Category Performance...")
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(subcategory_performance)), subcategory_performance['Unique_Orders'], color='darkcyan')
        plt.yticks(range(len(subcategory_performance)), subcategory_performance.index)
        plt.xlabel('Unique Orders', fontsize=12)
        plt.title('Top 15 Sub-Categories by Order Frequency', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('freq_08_subcategory_orders.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Saved: freq_08_subcategory_orders.png")
        
        print("\n✅ ALL FREQUENCY-BASED VISUALIZATIONS SAVED!")
        print("\n📁 Generated files:")
        for i in range(1, 9):
            filename = f"freq_0{i}_*.png"
            print(f"  {i}. {filename}")
        
        # Verify files
        import os
        print("\n🔍 Verifying files...")
        files = [
            "freq_01_top_products_orders.png",
            "freq_02_category_orders.png",
            "freq_03_monthly_orders_trend.png",
            "freq_04_seasonal_orders.png",
            "freq_05_regional_orders.png",
            "freq_06_segment_orders.png",
            "freq_07_day_of_week_orders.png",
            "freq_08_subcategory_orders.png"
        ]
        
        for filename in files:
            if os.path.exists(filename):
                file_size = os.path.getsize(filename) / 1024
                print(f"   ✅ {filename} ({file_size:.1f} KB)")
            else:
                print(f"   ❌ {filename} NOT FOUND")
        
        print(f"\n💡 Files saved in: {os.getcwd()}")
        
    except Exception as e:
        print(f"\n❌ ERROR generating visualizations: {e}")
        import traceback
        print(f"   Details: {traceback.format_exc()}")
        
else:
    print("\n\n" + "="*70)
    print(" VISUALIZATION STATUS ".center(70, "="))
    print("="*70)
    print("\n📊 Visualization generation is currently DISABLED")
    print("\n💡 To generate charts, set SAVE_VISUALIZATIONS = True at the top")

# ============================================
# FINAL RECOMMENDATIONS (FREQUENCY-BASED)
# ============================================

print("\n\n" + "="*70)
print(" STRATEGIC RECOMMENDATIONS (FREQUENCY-BASED) ".center(70, "="))
print("="*70)

print("\n📋 EXECUTIVE SUMMARY - KEY FINDINGS:")

print("\n1️⃣  PRODUCT PROMOTION STRATEGY (Based on Order Frequency):")
print(f"   ✓ Most Ordered Product: {top_products_frequency.index[0][:50]}")
print(f"     ({top_products_frequency.iloc[0]['Unique_Orders']:.0f} unique orders)")
print(f"   ✓ Best Category: {category_performance.index[0]}")
print(f"     (Appears in {category_performance.iloc[0]['Unique_Orders']:.0f} orders)")
print(f"   ✓ Top Sub-Category: {subcategory_performance.index[0]}")
print(f"     ({subcategory_performance.iloc[0]['Unique_Orders']:.0f} orders)")
print(f"   💡 Recommendation: These products have proven popularity - focus marketing here")

print(f"\n2️⃣  SEASONAL TIMING STRATEGY (Based on Order Volume):")
print(f"   ✓ Peak Order Month: {best_month}")
print(f"     ({best_month_orders:.0f} orders - {(best_month_orders/monthly_orders['Unique_Orders'].mean()-1)*100:.1f}% above average)")
print(f"   ✓ Low Order Month: {worst_month}")
print(f"     ({worst_month_orders:.0f} orders - {(1-worst_month_orders/monthly_orders['Unique_Orders'].mean())*100:.1f}% below average)")
print(f"   ✓ Most Active Quarter: Q{best_quarter}")
print(f"   ✓ Busiest Day: {best_day}")
print(f"   💡 Recommendation: Maximize inventory in {best_month}, run promotions in {worst_month}")

print(f"\n3️⃣  REGIONAL FOCUS (Based on Order Frequency):")
print(f"   ✓ Most Active Region: {region_performance.index[0]}")
print(f"     ({region_performance.iloc[0]['Unique_Orders']:.0f} orders)")
print(f"   ✓ Most Active City: {city_performance.index[0]}")
print(f"     ({city_performance.iloc[0]['Unique_Orders']:.0f} orders)")
print(f"   💡 Recommendation: These regions show highest customer engagement")

print(f"\n4️⃣  CUSTOMER SEGMENT INSIGHTS (Based on Order Frequency):")
print(f"   ✓ Most Active Segment: {segment_performance.index[0]}")
print(f"     ({segment_performance.iloc[0]['Unique_Orders']:.0f} orders)")
print(f"   ✓ Avg Items per Order: {segment_performance.iloc[0]['Avg_Items_Per_Order']:.2f}")
print(f"   💡 Recommendation: This segment orders most frequently - prioritize retention")

print("\n\n" + "="*70)
print(" ACTION PLAN (FREQUENCY-BASED INSIGHTS) ".center(70, "="))
print("="*70)

print("\n🎯 IMMEDIATE ACTIONS:")

print("\n   📌 PRODUCTS TO PROMOTE (Most Frequently Ordered):")
for i, (product, row) in enumerate(top_products_frequency.head(5).iterrows(), 1):
    print(f"      {i}. {product[:55]} ({row['Unique_Orders']:.0f} orders)")

print("\n   📌 CATEGORIES TO EMPHASIZE (Highest Order Frequency):")
for i, (category, row) in enumerate(category_performance.iterrows(), 1):
    avg_items = row['Total_Items'] / row['Unique_Orders']
    print(f"      {i}. {category} - appears in {row['Unique_Orders']:.0f} orders ({avg_items:.2f} items/order)")

print("\n   📌 TIMING OPTIMIZATION:")
print(f"      • Stock up before {best_month} (peak order month)")
print(f"      • Run clearance/promotions in {worst_month} (slow month)")
print(f"      • Focus flash sales on {best_day}s")
print(f"      • Prepare inventory for Q{best_quarter}")

print("\n   📌 REGIONAL PRIORITIES:")
for i, (region, row) in enumerate(region_performance.iterrows(), 1):
    print(f"      {i}. {region}: {row['Unique_Orders']:.0f} orders | {row['Avg_Items_Per_Order']:.2f} items/order")

print("\n   📌 SEGMENT TARGETING:")
for i, (segment, row) in enumerate(segment_performance.iterrows(), 1):
    print(f"      {i}. {segment}: {row['Unique_Orders']:.0f} orders | {row['Unique_Customers']:.0f} customers")

print("\n   📌 CO-PURCHASE OPPORTUNITIES:")
if len(pair_counts) > 0:
    print("      Bundle these categories together:")
    for i, (pair, count) in enumerate(pair_counts[:5], 1):
        print(f"      {i}. {pair[0]} + {pair[1]} ({count} times)")

print("\n\n" + "="*70)
print(" FREQUENCY VS SALES INSIGHTS ".center(70, "="))
print("="*70)

print("\n💡 WHY FREQUENCY MATTERS:")
print("   • Shows actual customer demand independent of price")
print("   • Identifies products that drive repeat purchases")
print("   • Reveals true popularity across all price points")
print("   • Helps optimize inventory based on order volume")
print("   • Better indicator for promotions and bundles")

print("\n📊 KEY FREQUENCY METRICS DISCOVERED:")
print(f"   • Average items per order: {avg_items_per_order:.2f}")
print(f"   • Orders per customer: {total_unique_orders / df['Customer ID'].nunique():.2f}")
print(f"   • Most ordered product appears in: {top_products_frequency.iloc[0]['Unique_Orders']:.0f} orders")
print(f"   • Peak month has: {best_month_orders:.0f} orders")
print(f"   • {len(multi_cat_orders)} orders ({len(multi_cat_orders)/len(order_categories)*100:.1f}%) contain multiple categories")

print("\n\n" + "="*70)
print(" DATA QUALITY METRICS ".center(70, "="))
print("="*70)

print(f"\n✅ Analysis Summary:")
print(f"   • Total records analyzed: {df.shape[0]:,}")
print(f"   • Unique orders: {total_unique_orders:,}")
print(f"   • Unique customers: {df['Customer ID'].nunique():,}")
print(f"   • Unique products: {df['Product ID'].nunique():,}")
print(f"   • Date range: {(df['Order Date'].max() - df['Order Date'].min()).days} days")
print(f"   • Data completeness: {(1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100:.1f}%")

print("\n\n" + "="*70)
print(" ANALYSIS COMPLETE ".center(70, "="))
print("="*70)

print("\n✅ All key questions answered using FREQUENCY-BASED ANALYSIS:")
print("   1. ✓ Which products to promote? → Based on order frequency")
print("   2. ✓ When are orders highest/lowest? → Based on order counts")
print("   3. ✓ Regional performance → Based on unique orders")
print("   4. ✓ Segment analysis → Based on order frequency")
print("   5. ✓ Category performance → Based on order appearances")
print("   6. ✓ Co-purchase patterns → Identified category combinations")

print(f"\n💡 Visualizations: {'ENABLED - Check generated PNG files' if SAVE_VISUALIZATIONS else 'DISABLED - Set SAVE_VISUALIZATIONS = True to enable'}")

print("\n🎯 METHODOLOGY USED:")
print("   • Regional Performance: Unique Order ID count per region")
print("   • Segment Performance: Unique Order ID count per segment")
print("   • Category Performance: Unique Order ID appearances per category")
print("   • Monthly/Seasonal Trends: Order frequency, not sales amounts")
print("   • Day of Week: Order frequency patterns")
print("   • Product Recommendations: Based on order frequency & repeat rates")

print("\n" + "="*70 + "\n")
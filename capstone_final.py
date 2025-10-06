import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')

# Safe fallback for style, avoids error on some older matplotlib setups
try:
    plt.style.use('seaborn-v0_8')
except Exception:
    plt.style.use('seaborn')

sns.set_palette("husl")

class EnhancedWeatherAnalyzer:
    def __init__(self, location, optimization_level='balanced', create_charts=True):
        self.location = location
        self.optimization_level = optimization_level
        self.create_charts = create_charts
        self.results = {}
        self.weather_data = None
        self.models = {}
        self.config = {
            'fast': {
                'years': 1,
                'models': ['LinearRegression'],
                'rf_trees': 20,
                'features': ['DayOfYear', 'Humidity']
            },
            'balanced': {
                'years': 2,
                'models': ['LinearRegression', 'RandomForest'],
                'rf_trees': 50,
                'features': ['DayOfYear', 'Humidity', 'Month']
            },
            'comprehensive': {
                'years': 3,
                'models': ['LinearRegression', 'RandomForest'],
                'rf_trees': 100,
                'features': ['DayOfYear', 'Humidity', 'Month', 'Season_encoded']
            }
        }

    def generate_data(self):
        print(f"🌦️  Generating synthetic weather data for {self.location} up to today...")
        start_time = time.time()
        
        # Set the date range from 2022 up to the current date
        start_date = '2022-01-01'
        end_date = pd.to_datetime('today').strftime('%Y-%m-%d')
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        np.random.seed(42)
        n_days = len(dates)
        
        # Create synthetic data based on a sinusoidal pattern for temperature
        day_of_year = dates.dayofyear
        seasonal_temp = 20 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
        noise = np.random.normal(0, 3, n_days)
        humidity_seasonal = 60 - 25 * np.cos(2 * np.pi * (day_of_year - 172) / 365.25)
        
        self.weather_data = pd.DataFrame({
            'Date': dates,
            'Temperature': seasonal_temp + noise,
            'Humidity': np.clip(humidity_seasonal + np.random.normal(0, 10, n_days), 0, 100),
            'Precipitation': (np.random.rand(n_days) < 0.15).astype(int),
            'Weather_Condition': np.random.choice(
                ['Clear', 'Partly Cloudy', 'Cloudy', 'Rain'],
                size=n_days, p=[0.3, 0.4, 0.2, 0.1]
            )
        })
        print(f"   ✓ Generated {n_days:,} days of data from {start_date} to {end_date} in {time.time() - start_time:.3f}s")
        return self

    def preprocess_data(self):
        print("🔧 Preprocessing data...")
        start_time = time.time()
        self.weather_data['Month'] = self.weather_data['Date'].dt.month
        self.weather_data['DayOfYear'] = self.weather_data['Date'].dt.dayofyear
        self.weather_data['Year'] = self.weather_data['Date'].dt.year

        # apply the years filter based on optimization_level
        years_to_use = self.config[self.optimization_level]['years']
        latest_year = self.weather_data['Year'].max()
        start_year_for_analysis = latest_year - years_to_use + 1
        self.weather_data = self.weather_data[self.weather_data['Year'] >= start_year_for_analysis]

        if 'Season_encoded' in self.config[self.optimization_level]['features']:
            season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                          6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
            self.weather_data['Season_encoded'] = self.weather_data['Month'].map(season_map)
            season_names = {0: 'Winter', 1: 'Spring', 2: 'Summer', 3: 'Fall'}
            self.weather_data['Season'] = self.weather_data['Season_encoded'].map(season_names)
            
        print(f"   ✓ Preprocessing completed in {time.time() - start_time:.3f}s")
        return self

    def analyze_statistics(self):
        print("📊 Performing statistical analysis...")
        start_time = time.time()
        temp_stats = self.weather_data['Temperature'].describe()
        
        # **FIXED**: The temperature_range is now a formatted string to avoid TypeErrors during Excel export.
        self.results['statistics'] = {
            'temperature_range': f"{temp_stats['min']:.2f} to {temp_stats['max']:.2f}",
            'temperature_mean': temp_stats['mean'],
            'temperature_std': temp_stats['std'],
            'rainy_days': self.weather_data['Precipitation'].sum(),
            'total_days': len(self.weather_data),
            'rain_percentage': (self.weather_data['Precipitation'].sum() / len(self.weather_data)) * 100,
            'temp_humidity_correlation': self.weather_data['Temperature'].corr(self.weather_data['Humidity'])
        }
        
        self.results['monthly_trends'] = self.weather_data.groupby('Month')['Temperature'].agg(['mean', 'std', 'min', 'max']).round(2)
        self.results['weather_distribution'] = self.weather_data['Weather_Condition'].value_counts(normalize=True).round(3)
        if 'Season' in self.weather_data.columns:
            self.results['seasonal_trends'] = self.weather_data.groupby('Season')['Temperature'].agg(['mean', 'std', 'min', 'max']).round(2)
        
        print(f"   ✓ Statistical analysis completed in {time.time() - start_time:.3f}s")
        return self

    def train_models(self):
        print("🤖 Training predictive models...")
        start_time = time.time()
        features = self.config[self.optimization_level]['features']
        X = self.weather_data[features]
        y = self.weather_data['Temperature']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
        self.results['model_performance'] = {}
        for model_name in self.config[self.optimization_level]['models']:
            if model_name == 'LinearRegression':
                model = LinearRegression()
            elif model_name == 'RandomForest':
                model = RandomForestRegressor(n_estimators=self.config[self.optimization_level]['rf_trees'], random_state=42)
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            self.models[model_name] = {'model': model, 'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred}
            self.results['model_performance'][model_name] = {
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'R²': r2_score(y_test, y_pred),
                'MAE': mean_absolute_error(y_test, y_pred)
            }
            if model_name == 'RandomForest':
                self.results['feature_importance'] = dict(zip(features, model.feature_importances_))

        print(f"   ✓ Model training completed in {time.time() - start_time:.3f}s")
        return self

    def create_visualizations(self):
        if not self.create_charts:
            return self
        print("📈 Creating comprehensive visualizations...")
        start_time = time.time()
        
        # Chart 1: Temperature Over Time
        plt.figure(figsize=(15, 7))
        plt.plot(self.weather_data['Date'], self.weather_data['Temperature'], label='Daily Temperature', color='dodgerblue', linewidth=1)
        plt.plot(self.weather_data['Date'], self.weather_data['Temperature'].rolling(window=30).mean(), label='30-Day Rolling Mean', color='orangered', linewidth=2)
        plt.title(f'Temperature Trend for {self.location}', fontsize=16, fontweight='bold')
        plt.ylabel('Temperature (°C)')
        plt.xlabel('Date')
        plt.legend()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(f'{self.location}_temperature_timeseries.png', dpi=300)
        plt.close()

        # Chart 2: Monthly Temperature Analysis
        monthly_stats = self.results['monthly_trends']
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        plt.figure(figsize=(12, 7))
        plt.plot(monthly_stats.index, monthly_stats['mean'], 'o-', label='Average Temp', color='red')
        plt.fill_between(monthly_stats.index, monthly_stats['min'], monthly_stats['max'], color='coral', alpha=0.3, label='Min-Max Range')
        plt.title(f'Monthly Temperature Analysis for {self.location}', fontweight='bold')
        plt.xticks(ticks=range(1, 13), labels=months)
        plt.ylabel('Temperature (°C)')
        plt.legend()
        plt.grid(axis='y')
        plt.tight_layout()
        plt.savefig(f'{self.location}_monthly_analysis.png', dpi=300)
        plt.close()

        print(f"   ✓ Visualization creation completed in {time.time() - start_time:.3f}s")
        return self

    def export_results(self):
        print("💾 Exporting results to Excel...")
        start_time = time.time()
        file_name = f'weather_analysis_{self.location}.xlsx'
        
        with pd.ExcelWriter(file_name, engine='openpyxl') as writer:
            # Main Data Sheet
            self.weather_data.to_excel(writer, sheet_name='Complete_Data', index=False)
            
            # Statistics Sheet
            stats_df = pd.DataFrame.from_dict(self.results['statistics'], orient='index', columns=['Value'])
            stats_df.to_excel(writer, sheet_name='Key_Statistics')
            
            # Monthly Trends Sheet
            self.results['monthly_trends'].to_excel(writer, sheet_name='Monthly_Trends')

            # Model Performance Sheet
            if self.results.get('model_performance'):
                pd.DataFrame(self.results['model_performance']).T.to_excel(writer, sheet_name='Model_Performance')

            # Feature Importance Sheet
            if self.results.get('feature_importance'):
                pd.DataFrame(list(self.results['feature_importance'].items()), columns=['Feature', 'Importance']).to_excel(writer, sheet_name='Feature_Importance', index=False)

        print(f"   ✓ Results exported to '{file_name}' in {time.time() - start_time:.3f}s")
        return self
        
    def run_complete_analysis(self):
        print(f"🚀 Starting Enhanced Weather Analysis for {self.location.upper()}...")
        print("="*80)
        total_start_time = time.time()
        
        (self.generate_data()
             .preprocess_data()
             .analyze_statistics()
             .train_models()
             .create_visualizations()
             .export_results())
             
        total_time = time.time() - total_start_time
        print("="*80)
        print(f"✅ ANALYSIS COMPLETE in {total_time:.2f} seconds.")
        print(f"📂 Outputs for '{self.location}' are ready:")
        print(f"   - Excel Report: weather_analysis_{self.location}.xlsx")
        print(f"   - Chart Images: {self.location}_*.png")

def main():
    """
    Main function to run the weather analyzer.
    """
    try:
        location = input("Enter a location (e.g., a district or country): ").strip()
        if not location:
            print("Location cannot be empty. Exiting.")
            return
            
        # Sanitize location string for use in filenames
        safe_location = "".join(c for c in location if c.isalnum() or c in (' ', '_')).rstrip()
        safe_location = safe_location.replace(' ', '_')

        analyzer = EnhancedWeatherAnalyzer(location=safe_location, optimization_level='comprehensive')
        analyzer.run_complete_analysis()

    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()

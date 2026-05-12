import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

def generate_synthetic_data(file_path="supermarket_sales.csv", num_records=1000):
    """
    Generates a synthetic supermarket sales dataset and saves it to a CSV file.
    
    Args:
        file_path (str): The path to save the CSV file.
        num_records (int): Number of transaction records to generate.
    """
    print(f"Generatring synthetic data with {num_records} records...")
    
    branches = ['A', 'B', 'C']
    cities = {'A': 'Yangon', 'B': 'Mandalay', 'C': 'Naypyitaw'}
    customer_types = ['Member', 'Normal']
    genders = ['Male', 'Female']
    product_lines = ['Health and beauty', 'Electronic accessories', 'Home and lifestyle', 
                     'Sports and travel', 'Food and beverages', 'Fashion accessories']
    
    # Products mapping to simulate realistic prices and costs
    # Format: ProductLine -> (min_price, max_price, cost_margin_pct)
    product_pricing = {
        'Health and beauty': (10, 50, 0.4),
        'Electronic accessories': (50, 200, 0.3),
        'Home and lifestyle': (20, 100, 0.5),
        'Sports and travel': (30, 150, 0.4),
        'Food and beverages': (5, 30, 0.2),
        'Fashion accessories': (15, 80, 0.6)
    }
    
    payment_methods = ['Ewallet', 'Cash', 'Credit card']
    
    data = []
    
    start_date = datetime(2023, 1, 1)
    
    for i in range(num_records):
        invoice_id = f"{random.randint(1000, 9999)}-{random.randint(1000, 9999)}"
        branch = random.choice(branches)
        city = cities[branch]
        customer_type = random.choice(customer_types)
        gender = random.choice(genders)
        product_line = random.choice(product_lines)
        
        # Generate Price and Quantity
        min_p, max_p, margin = product_pricing[product_line]
        unit_price = round(random.uniform(min_p, max_p), 2)
        quantity = random.randint(1, 10)
        
        # Calculate CostPrice based on margin (Cost = Price * (1 - Margin))
        # Adding some noise to margin
        actual_margin = margin + random.uniform(-0.05, 0.05)
        cost_price = round(unit_price * (1 - actual_margin), 2)
        
        tax_pct = 0.05
        total_price = round(unit_price * quantity * (1 + tax_pct), 2) # Including tax
        
        date = start_date + timedelta(days=random.randint(0, 90))
        time_str = f"{random.randint(9, 20)}:{random.randint(0, 59):02d}"
        
        payment = random.choice(payment_methods)
        rating = round(random.uniform(4.0, 10.0), 1)
        
        data.append({
            'InvoiceNo': invoice_id,
            'Branch': branch,
            'City': city,
            'Customer type': customer_type,
            'Gender': gender,
            'Product line': product_line,
            'UnitPrice': unit_price,
            'Quantity': quantity,
            'Tax 5%': round(unit_price * quantity * 0.05, 4),
            'Total': total_price,
            'Date': date.strftime("%m/%d/%Y"),
            'Time': time_str,
            'Payment': payment,
            'cogs': round(cost_price * quantity, 2), # cost of goods sold
            'gross margin percentage': round(actual_margin * 100, 2),
            'gross income': round((unit_price * quantity) - (cost_price * quantity), 2),
            'Rating': rating,
            # We purposely do not include 'Profit' or 'CostPrice' columns directly to test the simulation logic,
            # but 'cogs' implies cost. Let's assume standard columns.
            # However, prompt says "Compute profit per item (assume or use a CostPrice or Margin column; if missing, simulate reasonable cost values)"
            # So I will include a 'CostPrice' column to make it easier, or I can omit it to test the "simulation logic".
            # The prompt says "if missing, simulate". I will include it to ensure ground truth matches "simulation" if used, 
            # but I can also just rely on the logic in preprocessing to generate it if needed.
            # Let's add 'CostPrice' to be explicit and helpful for validation, but maybe rename it to 'UnitCost'
            'UnitCost': cost_price
        })
        
    df = pd.DataFrame(data)
    
    # Introduce some noise/outliers
    # Outlier in UnitPrice
    if num_records > 10:
        df.loc[0, 'UnitPrice'] = 5000 
    
    # Missing values
    if num_records > 20:
        df.loc[5, 'Product line'] = np.nan
        df.loc[10, 'Quantity'] = np.nan

    print(f"Saving data to {file_path}")
    df.to_csv(file_path, index=False)
    print("Data generation complete.")

if __name__ == "__main__":
    generate_synthetic_data()

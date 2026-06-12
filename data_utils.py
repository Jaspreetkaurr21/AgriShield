import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

def check_stage1_balance(csv_path):
    """
    Checks the total number of rows for 'No Pest' (0) vs 'Pest Attack' (1).
    """
    print(f"\n📊 Checking Stage 1 Balance (Pest vs No Pest)...")
    df = pd.read_csv(csv_path)
    
    # Count the occurrences of 0 and 1 in the pest_attack column
    attack_counts = df["pest_attack"].value_counts()
    
    no_pest_total = attack_counts.get(0, 0)
    pest_total = attack_counts.get(1, 0)
    
    print("=" * 45)
    print(f"✅ No Pest (0):      {no_pest_total} objects")
    print(f"🚨 Pest Attack (1):  {pest_total} objects")
    print("=" * 45)
    
    # Calculate the percentage
    total_rows = no_pest_total + pest_total
    print(f"No Pest makes up {round((no_pest_total/total_rows)*100, 1)}% of the dataset.")
    print(f"Pests make up {round((pest_total/total_rows)*100, 1)}% of the dataset.\n")


def check_pest_classes(csv_path):
    """
    Loads the dataset and prints the number of unique pest classes 
    and the number of objects (rows) per class.
    """
    print(f"📂 Loading major pest classes from: {csv_path}...\n")
    df = pd.read_csv(csv_path)
    
    # Filter only the rows where an actual pest attack happened
    df_attack = df[df["pest_attack"] == 1]
    
    # Calculate the number of classes and objects per class
    class_counts = df_attack["major_pest"].value_counts()
    total_classes = len(class_counts)
    
    # Display the results
    print(f"🎯 Total Unique Major Pest Classes: {total_classes}")
    print("=" * 45)
    print(f"{'Pest Name'.ljust(25)} | {'Number of Objects'}")
    print("-" * 45)
    
    for pest, count in class_counts.items():
        print(f"{str(pest).ljust(25)} | {count}")
        
    print("=" * 45)
    
    return df_attack, class_counts


def calculate_class_weights(df_attack):
    """
    Calculates the balanced weights for each pest class to fix data imbalance.
    """
    # 1. Encode the text names (Aphids, etc.) into numbers (0, 1, 2...)
    le = LabelEncoder()
    y_encoded = le.fit_transform(df_attack["major_pest"])
    classes = np.unique(y_encoded)
    
    # 2. Calculate the 'balanced' mathematical weights
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_encoded)
    
    # 3. Create a dictionary to show us the text name and its weight
    display_weights = dict(zip(le.classes_, weights))
    
    print("\n⚖️ Calculated Class Weights (Multiplier for the ML Model):")
    print("-" * 55)
    for pest, weight in display_weights.items():
        print(f"{pest.ljust(25)} | Penalty Weight: {weight:.2f}x")
    print("-" * 55)
    
    # Return the dictionary the actual ML model needs (using the number codes)
    model_weights = dict(zip(classes, weights))
    return model_weights, le, y_encoded


# ==========================================
# --- TESTING BLOCK ---
# ==========================================
if __name__ == "__main__":
    csv_file = "pest_dataset.csv"
    
    # 1. Check overall Attack vs No Attack balance
    check_stage1_balance(csv_file)
    
    # 2. Check specific bug counts
    df_attack_only, counts = check_pest_classes(csv_file)
    
    # 3. Calculate the weights for Stage 2
    calculate_class_weights(df_attack_only)
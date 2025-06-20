import pandas as pd

def csv_shape(file_path):
    try:
        df = pd.read_csv(file_path)
        return df.shape
    except Exception as e:
        print(f"Error reading the CSV file: {e}")
        return None
    
if __name__ == "__main__":
    file_path = input("Path: ")
    shape = csv_shape(file_path)
    if shape:
        print(f"Shape: {shape}")
    else:
        print("Failed to read CSV.")
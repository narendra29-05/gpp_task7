import pandas as pd
from datasets import load_dataset
import os
import re

def clean_text(text):
    # Remove HTML tags (common in IMDB data)
    text = re.sub(r'<[^>]*>', '', text)
    # Remove special characters and lowercase
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text).lower()
    return text.strip()

def preprocess_data():
    print("Step 1: Downloading IMDB dataset from Hugging Face...")
    dataset = load_dataset("imdb")
    
    # Convert to Pandas DataFrames
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    
    print("Step 2: Cleaning text data...")
    train_df['text'] = train_df['text'].apply(clean_text)
    test_df['text'] = test_df['text'].apply(clean_text)
    
    # Create the directory if it doesn't exist
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Step 3: Saving processed data to {output_dir}...")
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    print("✅ Preprocessing Complete!")

if __name__ == "__main__":
    preprocess_data()
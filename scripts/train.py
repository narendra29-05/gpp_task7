import pandas as pd
import torch
import json
import os
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train():
    # 1. Load your local CSVs
    print("Loading processed data...")
    train_df = pd.read_csv("data/processed/train.csv").sample(2000) # Small sample for speed
    test_df = pd.read_csv("data/processed/test.csv").sample(500)
    
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)

    # 2. Setup Tokenizer and Model (DistilBERT)
    model_name = "distilbert-base-uncased"
    print(f"Initializing {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 3. Tokenize Data
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        num_train_epochs=1, # 1 epoch for a quick run
        weight_decay=0.01,
        save_strategy="no"
    )

    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )

    print("Starting training (this may take a few minutes)...")
    trainer.train()

    # 6. Save Artifacts
    print("Saving model and metrics...")
    model.save_pretrained("model_output")
    tokenizer.save_pretrained("model_output")

    # Save metrics to JSON
    metrics = trainer.evaluate()
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f)

    # Save Run Summary (Experiment Tracking)
    summary = {
        "hyperparameters": {
            "model_name": model_name,
            "learning_rate": 2e-5,
            "batch_size": 8,
            "num_epochs": 1
        },
        "final_metrics": {
            "accuracy": metrics["eval_accuracy"],
            "f1_score": metrics["eval_f1"]
        }
    }
    with open("results/run_summary.json", "w") as f:
        json.dump(summary, f)

    print("✅ Training complete! Artifacts saved in model_output/")

if __name__ == "__main__":
    train()
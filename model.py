# ==========================================
# BERT-Based Phishing Email Detection Model
# FINAL GPU VERSION (RTX 3050 Ti Ready)
# ==========================================

import pandas as pd
import os
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments

# ------------------------------
# CHECK CUDA
# ------------------------------
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

# ------------------------------
# LOAD DATASET
# ------------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "phishing_email.csv")

data = pd.read_csv(csv_path)

TEXT_COLUMN = "text_combined"
LABEL_COLUMN = "label"

texts = data[TEXT_COLUMN].astype(str).tolist()
labels = data[LABEL_COLUMN].tolist()

train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

# ------------------------------
# TOKENIZATION
# ------------------------------
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=256)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=256)

# ------------------------------
# DATASET CLASS
# ------------------------------
class EmailDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = EmailDataset(train_encodings, train_labels)
val_dataset = EmailDataset(val_encodings, val_labels)

# ------------------------------
# LOAD BERT MODEL
# ------------------------------
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

# MOVE MODEL TO GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Model running on:", device)

# ------------------------------
# TRAINING SETTINGS (GPU ENABLED)
# ------------------------------
training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs",
    logging_steps=50,
    do_eval=True,
    save_total_limit=1,
    fp16=True   # 🚀 Mixed precision on GPU
)

# ------------------------------
# TRAINER
# ------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

# ------------------------------
# TRAIN MODEL
# ------------------------------
trainer.train()

# ------------------------------
# SAVE TRAINED MODEL
# ------------------------------
save_path = os.path.join(base_dir, "bert_phishing_model")
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("BERT model saved successfully!")

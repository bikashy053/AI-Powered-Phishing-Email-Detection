from flask import Flask, render_template, request
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import os

app = Flask(__name__, template_folder="templete")

# ---------------- LOAD TRAINED BERT MODEL ----------------
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "bert_phishing_model")

tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("Model running on:", device)


# ---------------- HOME PAGE ----------------
@app.route("/")
def home():
    return render_template("index.html", email="")


# ---------------- PREDICTION ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():
    email = request.form["email"]
    email_lower = email.lower()

    # -------- BERT PREDICTION --------
    inputs = tokenizer(
        email,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)

    score = probs[0][1].item()  # phishing probability

    # -------- SECURITY CONTEXT LOGIC --------
    trusted_brands = ["apple", "google", "microsoft", "amazon", "netflix", "paypal"]
    credential_words = ["password", "otp", "verify account", "login now", "ssn", "bank"]
    threat_words = ["suspended", "locked", "urgent action", "immediately", "last warning"]

    is_known_brand = any(brand in email_lower for brand in trusted_brands)
    is_asking_credentials = any(word in email_lower for word in credential_words)
    is_threatening = any(word in email_lower for word in threat_words)

    # Reduce suspicion ONLY if brand present AND no credential harvesting behavior
    if is_known_brand and not is_asking_credentials and not is_threatening:
        score *= 0.6  # lower phishing probability safely

    # -------- FINAL DECISION --------
    prediction = "Phishing Email Detected" if score > 0.5 else "Legitimate Email"

    # -------- EXPLANATION LOGIC --------
    reasons = []

    if "http" in email_lower:
        reasons.append("Contains external links")

    if is_asking_credentials:
        reasons.append("Requests sensitive information")

    if is_threatening:
        reasons.append("Uses urgent or threatening language")

    if is_known_brand and not is_asking_credentials:
        reasons.append("Mentions known brand but no credential harvesting detected")

    if score > 0.8:
        reasons.append("Model confidence is very high")

    return render_template(
        "index.html",
        prediction=prediction,
        score=score,
        reasons=reasons,
        email=email
    )


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)

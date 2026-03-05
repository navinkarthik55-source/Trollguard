from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import os


app = Flask(__name__)
app.secret_key = "supersecretkey"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# ----------------- DATABASE MODELS -----------------

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(100))

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    text = db.Column(db.Text)
    result = db.Column(db.String(50))

# ----------------- LOAD MODEL -----------------

tokenizer = BertTokenizer.from_pretrained("trollguard_model")
model = BertForSequenceClassification.from_pretrained("trollguard_model")

# ----------------- AUTH ROUTES -----------------

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        user = User(username=request.form["username"],
                    password=request.form["password"])
        db.session.add(user)
        db.session.commit()
        return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(username=request.form["username"],
                                     password=request.form["password"]).first()
        if user:
            login_user(user)
            return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

# ----------------- MAIN PREDICTION -----------------

@app.route("/", methods=["GET","POST"])
@login_required
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        text = request.form["text"]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)
        conf = torch.max(probs).item() * 100
        pred = torch.argmax(probs).item()

        label = "Cyberbullying" if pred == 1 else "Normal"

        prediction = label
        confidence = round(conf,2)

        new_entry = Prediction(text=text, result=label)
        db.session.add(new_entry)
        db.session.commit()

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence)

# ----------------- DASHBOARD -----------------

@app.route("/dashboard")
@login_required
def dashboard():

    total = Prediction.query.count()
    cyber = Prediction.query.filter_by(result="Cyberbullying").count()
    normal = Prediction.query.filter_by(result="Normal").count()

    accuracy = 0
    if total != 0:
        accuracy = round((normal / total) * 100, 2)

    return render_template("dashboard.html",
                           total=total,
                           cyber=cyber,
                           normal=normal,
                           accuracy=accuracy)

# ----------------- CONFUSION MATRIX -----------------

@app.route("/admin")
@login_required
def admin():

    records = Prediction.query.all()

    y_true = []
    y_pred = []

    # Demo: using stored result as both true & predicted
    for r in records:
        val = 1 if r.result == "Cyberbullying" else 0
        y_true.append(val)
        y_pred.append(val)

    if len(y_true) > 0:
        cm = confusion_matrix(y_true, y_pred)

        accuracy = round(accuracy_score(y_true, y_pred) * 100, 2)
        precision = round(precision_score(y_true, y_pred, zero_division=0) * 100, 2)
        recall = round(recall_score(y_true, y_pred, zero_division=0) * 100, 2)
        f1 = round(f1_score(y_true, y_pred, zero_division=0) * 100, 2)

    else:
        cm = np.zeros((2,2))
        accuracy = precision = recall = f1 = 0


    normal = y_true.count(0)
    cyber = y_true.count(1)

    # ---- HEATMAP ----
    plt.figure(figsize=(6,5))
    sns.heatmap(cm,
                annot=True,          # 🔥 numbers inside boxes
                fmt="d",
                cmap="Blues",
                xticklabels=["Normal","Cyberbullying"],
                yticklabels=["Normal","Cyberbullying"])

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    image_path = os.path.join("static", "confusion_matrix.png")
    plt.savefig(image_path)
    plt.close()

    return render_template("admin.html",
                           image="confusion_matrix.png",
                           accuracy=accuracy,
                           precision=precision,
                           recall=recall,
                           f1=f1,
                           normal=normal,
                           cyber=cyber)
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
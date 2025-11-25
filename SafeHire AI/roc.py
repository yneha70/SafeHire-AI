import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
import seaborn as sns

# Global variables
data = None
model = None
feature_importances = None

def load_data():
    file_path = filedialog.askopenfilename()
    if file_path:
        global data
        data = pd.read_csv(file_path)
        data.columns = data.columns.astype(str)
        messagebox.showinfo("Info", "Dataset loaded successfully!")

def train_model():
    global model, feature_importances

    if data is None:
        messagebox.showerror("Error", "Please load the dataset first!")
        return

    if 'fraudulent' not in data.columns:
        messagebox.showerror("Error", "Dataset must have 'fraudulent' column.")
        return

    X = data.drop('fraudulent', axis=1)
    y = data['fraudulent']

    X = pd.get_dummies(X, drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)

    feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

    messagebox.showinfo("Model Trained", f"Model trained successfully!\nAccuracy: {acc:.2f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real (0)', 'Fake (1)'], yticklabels=['Real (0)', 'Fake (1)'])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def predict_job():
    if model is None:
        messagebox.showerror("Error", "Please train the model first!")
        return

    inputs = {
        'title': job_title_entry.get(),
        'company_profile': company_entry.get(),
        'location': location_entry.get(),
        'description': description_entry.get(),
        'salary_range': salary_entry.get(),
        'employment_type': employment_entry.get(),
        'required_experience': experience_entry.get(),
        'skills': skills_entry.get(),
        'date_posted': posted_date_entry.get(),
    }

    input_df = pd.DataFrame([inputs])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    result = "Fake Job" if prediction == 1 else "Real Job"
    conf = proba[prediction] * 100

    contrib = input_df.loc[0] * feature_importances
    top_features = contrib.sort_values(ascending=False).head(3).index.tolist()

    reason = f"{result} (Confidence: {conf:.2f}%)\nTop Indicators:\n- " + "\n- ".join(top_features)
    result_text.set(reason)

def show_statewise_graph():
    if data is None:
        messagebox.showerror("Error", "Please load the dataset first!")
        return

    if 'location' not in data.columns or 'fraudulent' not in data.columns:
        messagebox.showerror("Error", "Dataset must have 'location' and 'fraudulent' columns.")
        return

    data['state'] = data['location'].astype(str).apply(lambda x: x.split(',')[0].strip() if ',' in x else x.strip())

    plt.figure(figsize=(12, 6))
    sns.countplot(data=data, x='state', hue='fraudulent', order=data['state'].value_counts().index[:10])
    plt.title("City-wise Fake Job Distribution (Top 10 States)")
    plt.xlabel("City")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.legend(title='fraudulent', labels=['Real (0)', 'Fake (1)'])
    plt.tight_layout()
    plt.show()

def show_employmenttype_graph():
    if data is None:
        messagebox.showerror("Error", "Please load the dataset first!")
        return

    if 'employment_type' not in data.columns or 'fraudulent' not in data.columns:
        messagebox.showerror("Error", "Dataset must have 'employment_type' and 'fraudulent' columns.")
        return

    plt.figure(figsize=(10, 6))
    sns.countplot(data=data, x='employment_type', hue='fraudulent')
    plt.title("Employment Type Fake Job Count")
    plt.xlabel("Employment Type")
    plt.ylabel("Count")
    plt.legend(title='fraudulent', labels=['Real (0)', 'Fake (1)'])
    plt.tight_layout()
    plt.show()

def show_experience_graph():
    if data is None:
        messagebox.showerror("Error", "Please load the dataset first!")
        return

    if 'required_experience' not in data.columns or 'fraudulent' not in data.columns:
        messagebox.showerror("Error", "Dataset must have 'required_experience' and 'fraudulent' columns.")
        return

    preferred_order = ['Internship', 'Entry level', 'Associate', 'Mid-Senior level', 'Director', 'Executive', 'Not Applicable']

    actual_levels = data['required_experience'].dropna().unique().tolist()

    final_order = [level for level in preferred_order if level in actual_levels] + \
                  [level for level in actual_levels if level not in preferred_order]

    plt.figure(figsize=(12, 6))
    sns.countplot(data=data, x='required_experience', hue='fraudulent',
                  order=final_order)
    plt.title("Required Experience Fake Job Count")
    plt.xlabel("Required Experience")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.legend(title='fraudulent', labels=['Real (0)', 'Fake (1)'])
    plt.tight_layout()
    plt.show()

def create_gui():
    root = tk.Tk()
    root.title("Fake Job Detection System")

    labels = ["Job Title", "Company Profile", "Location", "Job Description", "Salary Range",
              "Employment Type", "Required Experience", "Skills", "Date Posted"]

    global job_title_entry, company_entry, location_entry, description_entry
    global salary_entry, employment_entry, experience_entry, skills_entry
    global posted_date_entry, result_text

    entries = []

    for i, label in enumerate(labels):
        tk.Label(root, text=f"{label}:").grid(row=i, column=0)
        entry = tk.Entry(root, width=50)
        entry.grid(row=i, column=1)
        entries.append(entry)

    job_title_entry, company_entry, location_entry, description_entry, salary_entry, \
    employment_entry, experience_entry, skills_entry, posted_date_entry = entries

    job_title_entry.insert(0, "Software Engineer")
    company_entry.insert(0, "ABC Corp")
    location_entry.insert(0, "New York, NY")
    description_entry.insert(0, "Develop software applications")
    salary_entry.insert(0, "60000-80000")
    employment_entry.insert(0, "Full-time")
    experience_entry.insert(0, "Mid-Senior level")
    skills_entry.insert(0, "Python;SQL;Django")
    posted_date_entry.insert(0, "2024-08-01")

    tk.Button(root, text="Load Dataset", command=load_data).grid(row=9, column=0, pady=10)
    tk.Button(root, text="Train Model", command=train_model).grid(row=9, column=1, pady=10)
    tk.Button(root, text="Predict Job", command=predict_job).grid(row=10, column=0, pady=10)
    tk.Button(root, text="City-wise Graph", command=show_statewise_graph).grid(row=10, column=1, pady=10)
    tk.Button(root, text="Employment Type Graph", command=show_employmenttype_graph).grid(row=11, column=0, pady=10)
    tk.Button(root, text="Experience Graph", command=show_experience_graph).grid(row=11, column=1, pady=10)

    result_text = tk.StringVar()
    tk.Entry(root, textvariable=result_text, width=60, state='readonly').grid(row=13, column=0, columnspan=2)

    root.mainloop()

if __name__ == "__main__":
    create_gui()

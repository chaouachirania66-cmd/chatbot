import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report, confusion_matrix

# ===============================
# Télécharger ressources NLTK
# ===============================

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# ===============================
# 1️⃣ Charger dataset
# ===============================

df = pd.read_csv("ecommerce_intent.csv")
df.columns = df.columns.str.strip()

df["intent"] = df["response"].str.extract(r'intent:\s*([a-zA-Z_]+)')

print("\nIntents trouvés dans le dataset :")
print(df["intent"].unique())

# ===============================
# 2️⃣ Nettoyage texte
# ===============================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    words = word_tokenize(text)

    words = [lemmatizer.lemmatize(word) for word in words]

    words = [word for word in words if word not in stop_words]

    text = " ".join(words)

    return text

df["clean_context"] = df["context"].apply(clean_text)

# ===============================
# 3️⃣ Diagramme Distribution Intents
# ===============================

plt.figure(figsize=(12,6))
df["intent"].value_counts().plot(kind="bar")
plt.title("Intent Distribution")
plt.xlabel("Intent")
plt.ylabel("Count")
plt.xticks(rotation=90)
plt.show()

# ===============================
# 4️⃣ Encodage labels
# ===============================

le = LabelEncoder()
y = le.fit_transform(df["intent"])

# ===============================
# 5️⃣ TF-IDF Vectorization
# ===============================

vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df["clean_context"])

# ===============================
# 6️⃣ Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 7️⃣ Naive Bayes Model
# ===============================

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("\n===== NAIVE BAYES RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("MSE:", mean_squared_error(y_test, y_pred_nb))
print("R2:", r2_score(y_test, y_pred_nb))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_nb))

# ===============================
# 8️⃣ Confusion Matrix
# ===============================

cm = confusion_matrix(y_test, y_pred_nb)

plt.figure(figsize=(10,7))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix - Naive Bayes")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ===============================
# 9️⃣ Decision Tree Model
# ===============================

dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)

print("\n===== DECISION TREE RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("MSE:", mean_squared_error(y_test, y_pred_dt))
print("R2:", r2_score(y_test, y_pred_dt))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_dt))

# ===============================
# 🔟 Comparaison modèles
# ===============================

models = ["Naive Bayes", "Decision Tree"]
scores = [
    accuracy_score(y_test, y_pred_nb),
    accuracy_score(y_test, y_pred_dt)
]

plt.figure(figsize=(6,4))
plt.bar(models, scores)
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.show()

# ===============================
# 1️⃣1️⃣ Chatbot Function
# ===============================

responses = {
    "cancel_order": "Je peux vous aider à annuler votre commande.",
    "track_order": "Je vais vérifier le statut de votre livraison.",
    "get_refund": "Je peux vous aider avec votre remboursement.",
    "delivery_period": "La livraison prend généralement 3 à 5 jours.",
    "place_order": "Je peux vous aider à passer une commande.",
    "contact_customer_service": "Je vais vous mettre en contact avec le service client."
}

def get_response(message):

    message = clean_text(message)

    vect = vectorizer.transform([message])

    pred = nb_model.predict(vect)

    intent = le.inverse_transform(pred)[0]

    print("Intent détecté :", intent)  # DEBUG

    if intent in responses:
        return responses[intent]
    else:
        return "Je comprends votre demande mais je n'ai pas encore de réponse pour cet intent."

# ===============================
# 1️⃣2️⃣ Chatbot interactif
# ===============================
if __name__ == "__main__":

    print("\nChatbot prêt ! (écrire 'quit' pour quitter)\n")

    while True:

        user_input = input("Vous : ")

        if user_input.lower() == "quit":
            print("Bot : Au revoir !")
            break

        response = get_response(user_input)

        print("Bot :", response)
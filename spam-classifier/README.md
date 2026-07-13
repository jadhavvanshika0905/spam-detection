# 🛡️ Spam Message Detector

A ready-to-run classical ML project that classifies any SMS/email text as **Spam** or **Ham (safe)**.

Trained on the real **SMS Spam Collection dataset** (5,574 real messages: 747 spam, 4,827 ham).

**This project is already trained** — `model.pkl`, `vectorizer.pkl`, and `metrics.pkl` are included, so you can run the app immediately without retraining anything.

---

## Actual results on the held-out test set (20% of data, unseen during training)

| Metric | Score |
|---|---|
| Accuracy | 97.8% |
| Precision | 98.4% |
| Recall | 84.6% |
| F1 Score | 91.0% |

**Confusion Matrix:**

|  | Predicted Ham | Predicted Spam |
|---|---|---|
| Actual Ham | 964 | 2 |
| Actual Spam | 23 | 126 |

---

## Project Structure

```
spam-classifier/
├── data/
│   └── spam.csv          # the dataset (label, message)
├── utils.py               # shared text-cleaning function
├── train_model.py         # trains the model (already run for you)
├── app.py                 # the Streamlit web app (what you actually run)
├── model.pkl              # the trained Naive Bayes model
├── vectorizer.pkl         # the trained TF-IDF vectorizer
├── metrics.pkl            # saved accuracy/precision/recall/F1/confusion matrix
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Install Python (3.9–3.11 recommended)
```bash
python --version
```

### 2. Unzip the project and move into the folder
```bash
cd spam-classifier
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app — that's it, no training needed
```bash
streamlit run app.py
```
It opens automatically at `http://localhost:8501`. On first run it downloads NLTK's stopwords list (~1MB, one-time).

### (Optional) Retrain the model yourself
If you want to see the training process happen (good to practice explaining!):
```bash
python train_model.py
```
This regenerates `model.pkl`, `vectorizer.pkl`, `metrics.pkl` from scratch — takes a few seconds.

### (Optional) Deploy for free — get a live URL for your resume
1. Push the folder to a GitHub repo.
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) → sign in with GitHub.
3. "New app" → select repo → entry file `app.py` → Deploy.
4. You get a link like `yourapp.streamlit.app` to put on your resume.

---

# 📖 Line-by-Line Explanation (for interview prep)

## `utils.py` — the text cleaning function

```python
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
```
- `re` — Python's regex library, used to strip out unwanted characters.
- `nltk` (Natural Language Toolkit) — gives us a list of English **stopwords** and a **stemmer**.

```python
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)
```
- Checks if the stopwords list is already downloaded; if not, downloads it once. Prevents re-downloading every run.

```python
stemmer = PorterStemmer()
STOP_WORDS = set(stopwords.words('english'))
```
- `PorterStemmer` reduces words to their root form: "running" → "run", "winning" → "win".
- `STOP_WORDS` is a set (fast lookup) of common words like "the", "is", "a" that carry little meaning for classification.

```python
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)
```
Step by step, on the message `"Congratulations! You WON $1000!!"`:
1. `.lower()` → `"congratulations! you won $1000!!"`
2. `re.sub(r'[^a-z\s]', ' ', text)` → removes anything that isn't a lowercase letter or space (numbers, punctuation, currency symbols) → `"congratulations  you won     "`
3. `.split()` → `['congratulations', 'you', 'won']`
4. Stem each word + drop stopwords (`you` is a stopword, gets removed) → `['congratul', 'won']`
5. Join back → `"congratul won"`

**Why do this?** The model only understands *patterns of words*, not full grammar. Cleaning reduces noise so the model focuses on words that actually signal spam vs ham.

---

## `train_model.py` — building the model

```python
df = pd.read_csv("data/spam.csv")
df = df.dropna(subset=["label", "message"])
```
- Loads the CSV into a **Pandas DataFrame** (a table with rows/columns) and drops any rows with missing data.

```python
df["clean_message"] = df["message"].apply(clean_text)
```
- Applies our cleaning function to every single message, creating a new column.

```python
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)
```
- Splits data into **80% training / 20% testing**. The model learns only from the training set; the test set is used afterward to check how well it generalizes to messages it's never seen.
- `stratify=df["label"]` ensures both the train and test sets keep the same spam/ham ratio (~13%/87%) — important since the dataset is imbalanced.
- `random_state=42` makes the split reproducible (same split every time you run it).

```python
vectorizer = TfidfVectorizer(max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
```
- **TF-IDF (Term Frequency–Inverse Document Frequency)** converts text into numbers. For each word, it scores:
  - **high** if the word appears often in *this* message but rarely across *all* messages (a strong, distinctive signal word, e.g. "winner", "claim")
  - **low** if it's a common word that appears everywhere (little distinguishing power)
- `fit_transform` on training data: learns the vocabulary AND converts it to vectors.
- `transform` (no `fit`) on test data: reuses the *same* vocabulary learned from training — the model must never "see" test data during learning.

```python
model = MultinomialNB()
model.fit(X_train_vec, y_train)
```
- **Multinomial Naive Bayes** — a probability-based classifier that works especially well for text. It calculates: "given these words appeared, what's the probability this message is spam vs ham?" using Bayes' theorem, assuming words are independent of each other (the "naive" assumption).
- `.fit()` is where actual learning happens — the model calculates word-probability statistics from the training data.

```python
y_pred = model.predict(X_test_vec)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, pos_label="spam"),
    "recall": recall_score(y_test, y_pred, pos_label="spam"),
    "f1": f1_score(y_test, y_pred, pos_label="spam"),
    ...
}
```
- Runs the trained model on the **unseen** test set and compares predictions to actual labels.
- **Accuracy**: overall % correct — but misleading here since only ~13% of messages are spam (a model that always predicts "ham" would still get ~87% accuracy while being useless).
- **Precision** (98.4%): of all messages the model *flagged* as spam, how many were actually spam? High precision = very few false alarms (real messages wrongly blocked).
- **Recall** (84.6%): of all *actual* spam messages, how many did the model catch? Lower recall here means some spam slips through undetected.
- **F1 Score**: the harmonic mean of precision and recall — a single number balancing both.

```python
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
```
- `pickle` saves Python objects to disk as binary files. This means we train **once** and can load the trained model instantly afterward, instead of retraining every time the app starts.

---

## `app.py` — the Streamlit web app

```python
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl", "rb"))
    ...
```
- `@st.cache_resource` tells Streamlit to load these files only once and keep them in memory, not reload on every click — keeps the app fast.

```python
if st.button("🔍 Check Message", type="primary", use_container_width=True):
```
- Creates the clickable button. Everything indented below only runs when it's clicked.

```python
cleaned = clean_text(message)
vector = vectorizer.transform([cleaned])
```
- The user's typed message goes through the **exact same cleaning** used during training, then gets converted into a TF-IDF vector using the **same vectorizer** that was fit on the training data (critical — a new vectorizer would produce incompatible numbers).

```python
prediction = model.predict(vector)[0]
probabilities = model.predict_proba(vector)[0]
confidence = max(probabilities) * 100
```
- `.predict()` gives the final label ("spam" or "ham").
- `.predict_proba()` gives the actual probability for each class (e.g. `[0.02, 0.98]` → 98% confident it's spam) — this is what powers the confidence percentage and bar chart shown in the UI.

```python
if prediction == "spam":
    st.markdown(f'<div class="result-spam">🚨 SPAM DETECTED...</div>', unsafe_allow_html=True)
```
- Displays a red or green styled box depending on the prediction, using custom CSS defined earlier in the file for a cleaner look than plain Streamlit text.

```python
with st.expander("🔬 See what the model actually processed"):
    st.code(cleaned)
```
- Shows the *cleaned* version of the text the model actually used to decide — great for explaining transparently in an interview: "here's exactly what the model saw."

---

## Questions to prep for this project

**Q: Why Naive Bayes and not something more advanced?**
> It's fast, works very well on text with limited data, and is the standard baseline for spam detection. It's also easy to explain — a big plus in an interview, since I can walk through exactly how it reasons about word probabilities.

**Q: Why is recall lower than precision here?**
> Naive Bayes with TF-IDF tends to be conservative — it only flags a message as spam when the evidence is strong, minimizing false alarms (high precision) at the cost of missing some subtler spam (lower recall). For a spam filter, that trade-off is usually acceptable — it's worse to block a real message than to let one spam through.

**Q: How would you improve recall without hurting precision much?**
> Try Logistic Regression or an ensemble like Random Forest, add more features (message length, number of capital letters, presence of links/phone numbers), or adjust the classification threshold instead of relying on the default 0.5 cutoff.

**Q: How would you handle the class imbalance (87% ham vs 13% spam)?**
> Options: `stratify` during train/test split (already done), oversampling the minority class with SMOTE, or using class weights during training so the model penalizes missing spam more heavily.

**Q: What's the difference between TF-IDF and just counting word frequency?**
> Plain word counts would give high scores to common words like "the" or "to" that appear everywhere and don't help distinguish spam from ham. TF-IDF down-weights words that appear across many messages and up-weights words that are frequent in one message but rare overall — so distinctive spam words like "prize" or "urgent" get more weight.

**Q: What would you change for production use?**
> Add automatic retraining as new labeled data comes in, log false positives/negatives to keep improving the model, and consider a more advanced model (e.g. a small transformer) if higher recall becomes critical.

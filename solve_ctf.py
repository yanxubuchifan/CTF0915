import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import re
import warnings
warnings.filterwarnings('ignore')

print("=== Loading Data ===")
normal = pd.read_excel('normal_examples.xlsx', header=None)
normal.columns = ['data']
normal['label'] = 0
print(f"Normal samples: {len(normal)}")

sql = pd.read_excel('sql.xlsx', header=None)
sql.columns = ['data']
sql['label'] = 1
print(f"SQL malicious samples: {len(sql)}")

unlabeled = pd.read_excel('unlabeled_data.xlsx')
print(f"Unlabeled samples: {len(unlabeled)}")

print("\n=== Preparing Training Data ===")
train_df = pd.concat([normal, sql], ignore_index=True)
train_df = train_df.dropna(subset=['data'])
train_df['data'] = train_df['data'].astype(str)
print(f"Total training samples: {len(train_df)}")

X_train_full = train_df['data']
y_train_full = train_df['label']

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)
print(f"Training set: {len(X_train)}, Validation set: {len(X_val)}")

print("\n=== Feature Engineering for SQL Injection Detection ===")

def extract_sql_features(text):
    sql_keywords = [
        'select', 'union', 'from', 'where', 'insert', 'update', 'delete', 'drop',
        'create', 'alter', 'exec', 'execute', 'script', 'javascript', 'onerror',
        'or 1=1', 'or 1=2', 'admin', '\' or \'', '\" or \"', '1\' or \'1',
        'having', 'group by', 'order by', 'concat', 'substring', 'char(',
        'union select', 'union all', 'information_schema', 'load_file',
        'into outfile', 'into dumpfile', 'sleep(', 'benchmark(', 'waitfor',
        'exec(', 'eval(', 'system(', 'passthru(', 'shell_exec(',
        'chr(', 'hex(', 'ascii(', '0x', 'cast(', 'convert(',
        'select@', '@@', 'version()', 'database()', 'user()',
        '--', '/*', '*/', 'or--', 'and--', '#', '-- -', '/*!', '/*!50000',
        'if(', 'case when', 'end', 'then', 'else',
        'join', 'inner join', 'left join', 'right join', 'cross join',
        'limit', 'offset', 'having', 'exists', 'not exists',
        'between', 'in(', 'not in(',
    ]

    text_lower = text.lower()
    features = []

    for keyword in sql_keywords:
        features.append(1 if keyword in text_lower else 0)

    features.append(len(re.findall(r'[\'\"]', text)))
    features.append(len(re.findall(r'\b(or|and)\b', text_lower)))
    features.append(len(re.findall(r'\d+=', text)))
    features.append(len(re.findall(r'\(\s*select\s*', text_lower)))
    features.append(len(re.findall(r'union\s+(all\s+)?select', text_lower)))
    features.append(len(re.findall(r'--|\#|\/\*', text)))
    features.append(len(re.findall(r'0x[0-9a-f]+', text_lower)))
    features.append(text.count('('))
    features.append(text.count(')'))

    return features

print("Extracting SQL-specific features...")
sql_features_train = np.array([extract_sql_features(x) for x in X_train])
sql_features_val = np.array([extract_sql_features(x) for x in X_val])

print(f"SQL features shape: {sql_features_train.shape}")

print("\n=== Building TF-IDF + SQL Features Model ===")
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
print(f"TF-IDF features shape: {X_train_tfidf.shape}")

from scipy.sparse import hstack
X_train_combined = hstack([X_train_tfidf, sql_features_train])
X_val_combined = hstack([X_val_tfidf, sql_features_val])
print(f"Combined features shape: {X_train_combined.shape}")

print("\n=== Training Model ===")
model = LogisticRegression(max_iter=1000, C=1.0, solver='liblinear', random_state=42)
model.fit(X_train_combined, y_train)

print("\n=== Evaluating Model ===")
y_pred_val = model.predict(X_val_combined)
accuracy = accuracy_score(y_val, y_pred_val)
print(f"Validation Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_pred_val, target_names=['Normal', 'SQL Injection']))

print("\n=== Predicting Unlabeled Data ===")
unlabeled_data_clean = []
hashes_clean = []
for i, row in unlabeled.iterrows():
    if pd.isna(row['data']):
        unlabeled_data_clean.append('')
    else:
        unlabeled_data_clean.append(str(row['data']))
    hashes_clean.append(row['hash'])

unlabeled_data = unlabeled_data_clean
hashes = hashes_clean

sql_features_unlabeled = np.array([extract_sql_features(x) for x in unlabeled_data])
X_unlabeled_tfidf = tfidf.transform(unlabeled_data)
X_unlabeled_combined = hstack([X_unlabeled_tfidf, sql_features_unlabeled])

predictions = model.predict(X_unlabeled_combined)
print(f"Predictions distribution:")
print(f"  Normal (0): {sum(predictions == 0)}")
print(f"  SQL Injection (1): {sum(predictions == 1)}")

print("\n=== Saving Results ===")
result_df = pd.DataFrame({
    'hash': hashes,
    'prediction': predictions
})
result_df.to_csv('predictions.csv', index=False)
print("Results saved to predictions.csv")

print("\n=== Sample Predictions ===")
print(result_df.head(20))

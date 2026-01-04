"""
Case Study: Medisyn Labs - ML Solution
======================================================

This script provides solutions for:
1. Sentiment Classification (Positive/Negative)
2. Effectiveness Rating Prediction
3. Customer Cohort Identification
4. Medicine Recommendation System

Author: Manisha Singla
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

# ML Libraries Importing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import cohen_kappa_score

# NLP Libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


class DataPreprocessor:
    """It includes loading .tsv files and doing some preprocesssing """
    
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path
        self.train_df = None
        self.test_df = None
        
    def load_data(self):
        """Load .tsv files"""
        print("Loading data...")
        #naming columns
        columns = [
            'customer_id', 'medicine_name', 'rating', 'effectiveness', 
            'side_effects', 'condition', 'benefits_review', 
            'side_effects_review', 'overall_review'
        ]
        
        self.train_df = pd.read_csv(self.train_path, sep='\t', 
                                    names=columns, skiprows=1, 
                                    encoding='utf-8', on_bad_lines='skip')
        self.test_df = pd.read_csv(self.test_path, sep='\t', 
                                  names=columns, skiprows=1, 
                                  encoding='utf-8', on_bad_lines='skip')
        
        print(f"Train set: {len(self.train_df)} samples")
        print(f"Test set: {len(self.test_df)} samples")
        return self.train_df, self.test_df
    
    def clean_text(self, text):
        """Basic cleaning and preprocessing of training data"""
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_text(self, text):
        """text preprocessing with lemmatization"""
        if pd.isna(text) or text == '':
            return ''
        
        text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [lemmatizer.lemmatize(token) for token in tokens 
                 if token not in stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def combine_reviews(self, df):
        """Combine all review columns into a single text and perform cleaning"""
        df = df.copy()
        df['combined_review'] = (
            df['benefits_review'].fillna('') + ' ' +
            df['side_effects_review'].fillna('') + ' ' +
            df['overall_review'].fillna('')
        )
        df['combined_review'] = df['combined_review'].apply(self.clean_text)
        return df
    
    def create_sentiment_labels(self, df):
        """Create binary sentiment labels based on rating"""
        df = df.copy()
        # Assisning 1 to those having rating>7 and 0 to ratig<5, rest are ignored as those were causing ambiguity
        df['sentiment'] = np.where(df['rating'] >= 8, 1, 
                                   np.where(df['rating'] <= 4, 0, np.nan)
            )
        df = df.dropna(subset=["sentiment"]).copy()
        df["sentiment"] = df["sentiment"].astype(int)
        return df

    def create_sentiment_text(self, df):
        # for first problem, only using overall text and benefits_review as side_effects_review were adding skeweness twards negative class
        df['sentiment_text'] = (df["overall_review"] + " " + df["benefits_review"])
        df['sentiment_text'] = df['sentiment_text'].apply(self.clean_text)
        return df


class SentimentClassifier:
    """Solution 1: Classify customer reviews as positive or negative"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, max_df=0.9, stop_words="english")
        self.model = None
        self.best_model = None
        
    def train(self, X_train, y_train):
        """Train sentiment classification model"""
        print("\n" + "="*60)
        print("SOLUTION 1: SENTIMENT CLASSIFICATION")
        print("="*60)
        
        # Vectorize text
        print("Vectorizing text data...")
        X_train_vec = self.vectorizer.fit_transform(X_train)
        
        # Trying multiple models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        best_score = 0
        best_name = None
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            scores = cross_val_score(model, X_train_vec, y_train, cv=5, scoring='accuracy')
            avg_score = scores.mean()
            print(f"{name} - CV Accuracy: {avg_score:.4f} (+/- {scores.std()*2:.4f})")
            
            if avg_score > best_score:
                best_score = avg_score
                best_name = name
                self.best_model = model
        
        # Train best model on full data
        print(f"\nTraining best model ({best_name}) on full training data...")
        self.model = self.best_model
        self.model.fit(X_train_vec, y_train)
        
        return self.model
    
    def predict(self, X_test):
        """Predict sentiment"""
        X_test_vec = self.vectorizer.transform(X_test)
        return self.model.predict(X_test_vec)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print("\nClassification Report (PS1):")
        print(classification_report(y_test, predictions, 
                                   target_names=['Negative', 'Positive']))
        
        return accuracy, predictions




class EffectivenessPredictor:
    """Solution 2: Predicting effectiveness rating of a medicine"""
    
    def __init__(self):
        self.text_vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        self.model = None
        self.label_encoder = LabelEncoder()
        self.medicine_encoder = LabelEncoder()
        self.condition_encoder = LabelEncoder()
        self.side_effects_encoder = LabelEncoder()
        
    def prepare_features(self, df, fit=True):
        """Prepare features for effectiveness prediction"""
        # Text features
        combined_text = df['combined_review']
        if fit:
            text_features = self.text_vectorizer.fit_transform(combined_text)
        else:
            text_features = self.text_vectorizer.transform(combined_text)
        
        # Numerical features
        numerical_features = df[['rating']].values
        
        # Categorical features (label encoded to avoid column mismatch)
        if fit:
            medicine_encoded = self.medicine_encoder.fit_transform(df['medicine_name']).reshape(-1, 1)
            condition_encoded = self.condition_encoder.fit_transform(df['condition']).reshape(-1, 1)
            side_effects_encoded = self.side_effects_encoder.fit_transform(df['side_effects']).reshape(-1, 1)
        else:
            # Handle unseen labels
            medicine_encoded = np.array([
                self.medicine_encoder.transform([m])[0] if m in self.medicine_encoder.classes_ 
                else 0 for m in df['medicine_name']
            ]).reshape(-1, 1)
            condition_encoded = np.array([
                self.condition_encoder.transform([c])[0] if c in self.condition_encoder.classes_ 
                else 0 for c in df['condition']
            ]).reshape(-1, 1)
            side_effects_encoded = np.array([
                self.side_effects_encoder.transform([s])[0] if s in self.side_effects_encoder.classes_ 
                else 0 for s in df['side_effects']
            ]).reshape(-1, 1)
        
        # Combine features
        from scipy.sparse import hstack
        X = hstack([text_features, numerical_features, 
                   medicine_encoded, condition_encoded, side_effects_encoded])
        
        # Encode effectiveness labels
        if fit:
            y = self.label_encoder.fit_transform(df['effectiveness'])
        else:
            # Handle unseen effectiveness labels
            y = np.array([
                self.label_encoder.transform([e])[0] if e in self.label_encoder.classes_ 
                else 0 for e in df['effectiveness']
            ])
        
        return X, y
    
    def train(self, X_train, y_train):
        """Train effectiveness prediction model"""
        print("\n" + "="*60)
        print("SOLUTION 2: EFFECTIVENESS RATING PREDICTION")
        print("="*60)
        
        # Try multiple models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42)
        }
        
        best_score = 0
        best_name = None
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            avg_score = scores.mean()
            print(f"{name} - CV Accuracy: {avg_score:.4f} (+/- {scores.std()*2:.4f})")
            
            if avg_score > best_score:
                best_score = avg_score
                best_name = name
                self.model = model
        
        # Train best model
        print(f"\nTraining best model ({best_name}) on full training data...")
        self.model.fit(X_train, y_train)
        
        return self.model
    
    def predict(self, X_test):
        """Predict effectiveness rating"""
        predictions = self.model.predict(X_test)
        return self.label_encoder.inverse_transform(predictions)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        y_test_labels = self.label_encoder.inverse_transform(y_test)
        
        accuracy = accuracy_score(y_test_labels, predictions)

        qwk = cohen_kappa_score(
            y_test_labels,
            predictions,
            weights="quadratic"
        )
        
        print("Quadratic Weighted Kappa:", qwk)
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print("\nClassification Report (PS2):")
        print(classification_report(y_test_labels, predictions))
        
        return accuracy, predictions, qwk


class CustomerCohortIdentifier:
    """Solution 3: Identify cohorts of customers with similar reviews and ratings.."""
    
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.vectorizer = TfidfVectorizer(max_features=2000)
        self.scaler = StandardScaler()
        self.kmeans = None
        self.pca = None
        
    def prepare_features(self, df, fit=True):
        """Prepare features for clustering"""
        # Text features from reviews
        if fit:
            text_features = self.vectorizer.fit_transform(df['combined_review'])
        else:
            text_features = self.vectorizer.transform(df['combined_review'])
        
        # Numerical features
        numerical_features = df[['rating']].values
        
        # Encode categorical features
        le_effectiveness = LabelEncoder()
        le_side_effects = LabelEncoder()
        
        if fit:
            effectiveness_encoded = le_effectiveness.fit_transform(df['effectiveness']).reshape(-1, 1)
            side_effects_encoded = le_side_effects.fit_transform(df['side_effects']).reshape(-1, 1)
        else:
            effectiveness_encoded = le_effectiveness.transform(df['effectiveness']).reshape(-1, 1)
            side_effects_encoded = le_side_effects.transform(df['side_effects']).reshape(-1, 1)
        
        # Combine all features
        from scipy.sparse import hstack
        features = hstack([text_features, numerical_features, 
                          effectiveness_encoded, side_effects_encoded])
        
        # Convert to dense array for clustering
        features_dense = features.toarray()
        
        # Scale features
        if fit:
            features_scaled = self.scaler.fit_transform(features_dense)
        else:
            features_scaled = self.scaler.transform(features_dense)
        
        # Apply PCA for dimensionality reduction
        if fit:
            self.pca = PCA(n_components=50, random_state=42)
            features_pca = self.pca.fit_transform(features_scaled)
        else:
            features_pca = self.pca.transform(features_scaled)
        
        return features_pca
    
    def identify_cohorts(self, X):
        """Identify customer cohorts using K-Means clustering"""
        print("\n" + "="*60)
        print("SOLUTION 3: CUSTOMER COHORT IDENTIFICATION")
        print("="*60)
        
        # Find optimal number of clusters using elbow method
        print("Finding optimal number of clusters...")
        inertias = []
        K_range = range(3, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        
        # Use elbow method to select optimal k 
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(X)
        
        print(f"\nIdentified {self.n_clusters} customer cohorts")
        print(f"Cluster sizes: {np.bincount(clusters)}")
        
        return clusters
    
    def analyze_cohorts(self, df, clusters):
        """Analyze and describe each cohort"""
        df_with_clusters = df.copy()
        df_with_clusters['cohort'] = clusters
        
        print("\nCohort Analysis:")
        print("-" * 60)
        
        for i in range(self.n_clusters):
            cohort_data = df_with_clusters[df_with_clusters['cohort'] == i]
            print(f"\nCohort {i} (Size: {len(cohort_data)}):")
            print(f" Average Rating: {cohort_data['rating'].mean():.2f}")
            print(f"  Most Common Effectiveness: {cohort_data['effectiveness'].mode()[0]}")
            print(f" Most Common Side Effects: {cohort_data['side_effects'].mode()[0]}")
            print(f" Top Conditions: {cohort_data['condition'].value_counts().head(3).to_dict()}")
            print(f"  Top Medicines: {cohort_data['medicine_name'].value_counts().head(3).to_dict()}")
        
        return df_with_clusters

class MedicineRecommender:
    """Medicine recommendation based on symptoms and past reviews"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        self.condition_encoder = LabelEncoder()
        self.medicine_encoder = LabelEncoder()
        self.effectiveness_encoder = LabelEncoder()
        self.knn_model = None
        self.train_df = None

    def prepare_features(self, df, fit=True):
        """Preparing model features"""

        # TEXT 
        if fit:
            text_features = self.vectorizer.fit_transform(df['combined_review'])
        else:
            text_features = self.vectorizer.transform(df['combined_review'])

        # CONDITION 
        if fit:
            cond = self.condition_encoder.fit_transform(df['condition'])
        else:
            cond = [
                self.condition_encoder.transform([c])[0]
                if c in self.condition_encoder.classes_
                else -1
                for c in df['condition']
            ]
        condition_encoded = csr_matrix(np.array(cond).reshape(-1, 1))

        # MEDICINE 
        if fit:
            med = self.medicine_encoder.fit_transform(df['medicine_name'])
        else:
            med = [
                self.medicine_encoder.transform([m])[0]
                if m in self.medicine_encoder.classes_
                else -1
                for m in df['medicine_name']
            ]
        medicine_encoded = csr_matrix(np.array(med).reshape(-1, 1))

        # RATING
        rating = csr_matrix(df[['rating']].values)

        # EFFECTIVENESS
        if fit:
            eff = self.effectiveness_encoder.fit_transform(df['effectiveness'])
        else:
            eff = [
                self.effectiveness_encoder.transform([e])[0]
                if e in self.effectiveness_encoder.classes_
                else -1
                for e in df['effectiveness']
            ]
        effectiveness_encoded = csr_matrix(np.array(eff).reshape(-1, 1))

        # FINAL FEATURE 
        X = hstack([
            text_features,
            condition_encoded,
            medicine_encoded,
            rating,
            effectiveness_encoded
        ])

        return X

    def train(self, X_train, df_train):
        """Training KNN recommender"""
        self.train_df = df_train.reset_index(drop=True)

        self.knn_model = NearestNeighbors(
            n_neighbors=10,
            metric='cosine',
            algorithm='brute'
        )
        self.knn_model.fit(X_train)

        print("HERE Medicine recommendation system trained successfully...")
        return self

    def recommend(self, condition, symptoms_text, top_n=5):
        """Recommending medicines"""

        # ---- QUERY VECTOR ----
        text_vec = self.vectorizer.transform([symptoms_text])

        if condition in self.condition_encoder.classes_:
            cond_val = self.condition_encoder.transform([condition])[0]
        else:
            cond_val = -1

        query_vec = hstack([
            text_vec,
            csr_matrix([[cond_val]]),
            csr_matrix([[0]]),      # dummy medicine
            csr_matrix([[0]]),      # dummy rating
            csr_matrix([[0]])       # dummy effectiveness
        ])

        # ---- KNN SEARCH ----
        distances, indices = self.knn_model.kneighbors(query_vec, n_neighbors=top_n)

        results = self.train_df.iloc[indices[0]].copy()
        results['similarity'] = 1 - distances[0]

        # ---- AGGREGATE BY MEDICINE ----
        agg = (
            results
            .groupby('medicine_name')
            .agg(
                avg_rating=('rating', 'mean'),
                count=('rating', 'count'),
                avg_similarity=('similarity', 'mean'),
                effectiveness=('effectiveness', lambda x: x.mode()[0])
            )
            .reset_index()
            .sort_values(
                by=['avg_similarity', 'avg_rating', 'count'],
                ascending=False
            )
        )

        return agg.head(top_n)

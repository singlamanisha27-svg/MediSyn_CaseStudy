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

# importing classes of 4 PSs
from CaseStudy_MediSyn import DataPreprocessor, SentimentClassifier, EffectivenessPredictor, CustomerCohortIdentifier, MedicineRecommender

def main():
    """Main function"""
    
    # Initialize paths
    train_path = 'train.tsv'
    test_path = 'test.tsv'
    
    # Load and preprocess data
    preprocessor = DataPreprocessor(train_path, test_path)
    train_df, test_df = preprocessor.load_data()
    
    # Combine reviews
    train_df = preprocessor.combine_reviews(train_df)
    test_df = preprocessor.combine_reviews(test_df)
    
    # Create sentiment labels
    train_df = preprocessor.create_sentiment_labels(train_df)
    test_df = preprocessor.create_sentiment_labels(test_df)

    # Create sentiment text
    train_df = preprocessor.create_sentiment_text(train_df)
    test_df = preprocessor.create_sentiment_text(test_df)
    
    # Handle missing values
    train_df = train_df.fillna('')
    test_df = test_df.fillna('')
    
    # ============================================================
    # SOLUTION 1: SENTIMENT CLASSIFICATION
    # ============================================================
    sentiment_clf = SentimentClassifier()
    sentiment_clf.train(train_df['sentiment_text'], train_df['sentiment'])
    sentiment_accuracy, sentiment_predictions = sentiment_clf.evaluate(
        test_df['sentiment_text'], test_df['sentiment']
    )


    # ============================================================
    # SOLUTION 2: EFFECTIVENESS PREDICTION
    # ============================================================
    effectiveness_pred = EffectivenessPredictor()
    X_train_eff, y_train_eff = effectiveness_pred.prepare_features(train_df)
    effectiveness_pred.train(X_train_eff, y_train_eff)
    
    X_test_eff, y_test_eff = effectiveness_pred.prepare_features(test_df, fit=False)
    eff_accuracy, eff_predictions, eff_qwk = effectiveness_pred.evaluate(X_test_eff, y_test_eff)


    # ============================================================
    # SOLUTION 3: CUSTOMER COHORT IDENTIFICATION
    # ============================================================
    cohort_identifier = CustomerCohortIdentifier(n_clusters=5)
    X_cohorts = cohort_identifier.prepare_features(train_df)
    clusters = cohort_identifier.identify_cohorts(X_cohorts)
    train_df_with_cohorts = cohort_identifier.analyze_cohorts(train_df, clusters)

    # ============================================================
    # SOLUTION 4: MEDICINE RECOMMENDATION
    # ============================================================
    recommender = MedicineRecommender()
    X_train = recommender.prepare_features(train_df)
    recommender.train(X_train, train_df)

    print("\n" + "=" * 60)
    print("SOLUTION 4: EXAMPLE RECOMMENDATIONS")
    print("=" * 60)

    example_conditions = (
        train_df['condition']
        .value_counts()
        .head(3)
        .index
        .tolist()
    )

    for condition in example_conditions:
        print(f"\nCondition: {condition}")
        print("-" * 60)

        recommendations = recommender.recommend(
            condition,
            f"I have {condition} and need effective treatment",
            top_n=3
        )

        for _, row in recommendations.iterrows():
            print(f"\nMedicine: {row['medicine_name']}")
            print(f"Average Rating: {row['avg_rating']:.2f}/10")
            print(f"Effectiveness: {row['effectiveness']}")
            print(f"Similarity Score: {row['avg_similarity']:.3f}")

    
    return {
        'sentiment_classifier': sentiment_clf,
        'effectiveness_predictor': effectiveness_pred,
       'cohort_identifier': cohort_identifier,
        'recommender': recommender
       }

## Calling the main functioon
if __name__ == "__main__":
    results = main()
    
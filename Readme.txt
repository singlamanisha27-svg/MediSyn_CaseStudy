Case Study: Medisyn Labs - ML Solution (How to Run)
======================================================

############### Desription ####################

After labelling the columns, Basic preprocessing and cleaning of data is performed.
This step can be viewed in the class DataPreprocessor

=======================================================
PS1: Classify customer reviews as positive or negative
=======================================================

In this, after creating the Target column and cleaning the overall review and benefit review columns, tf-idf is used to get the feature vector. These are used to train Logistic Regression, Random Forest and Gradient Boosting approaches. It is noticed that Logistic Regression outperformed in classifying customer reviews.

The code can be viewed in Class SentimentClassifier

=======================================================
PS2: Effectiveness Prediction
=======================================================

To get effectiveness rating prediction ofa medicine, tf-idf vector is used on the given columns while effectivenss is used as a target label. These vectors are further used to train Random Forest and Gradient Boosting classifier and it is noticed that Gradient Boosting outperforms here. But since there are five classes in this problem and a lot of ambiguity in this data, Quadratic weighted kappa is calculated to get a clearer picture.

This code can be viewed in Class EffectivenessPredictor

=========================================================
PS3: Customer Cohort Identifier
=========================================================

To identify cohorts of customers with similar reviews and ratings, k-means clustering is used where k is calculated using elbow method. 
The code can be viewed in Class CustomerCohortIdentifier

=============================================================
PS4: Medicine Recommendation
============================================================
This part recommends medicines based on customer symptoms and reviews. tf-idf is used to get feature vector and knn recommender is used to get k-neighbours for the similarity check.
This part can be viewed in the Class MedicineRecommender

#####################How to RUN####################################
In this folder, you can see these files:
1. train.tsv
2. test.tsv
3. CaseStudy_MediSyn.py
4. main.py
5. Readme

first two are the data files used for training and testing of the model.
All the classes are build in CaseStudy_MediSyn.py
"main.py" is the file that needs to run to see the results.
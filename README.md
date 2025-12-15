# Credit Default Prediction on LendingClub
A Time Aware and Interpretable Baseline

## Overview
This project builds a leakage free, time aware credit default prediction system using LendingClub loan data. The goal is to predict default risk at loan approval using only origination time features, emphasizing realistic evaluation and interpretability rather than inflated performance.

## Motivation
Many credit risk models rely on post approval information or random data splits, leading to data leakage and overly optimistic results. This project enforces strict chronological splits and removes all post loan variables to better reflect real world lending conditions.

## Dataset and Splits
The dataset consists of accepted LendingClub loans from 2015 to 2019. The prediction target is binary, distinguishing default like outcomes from fully paid loans.

Data is split chronologically:
Training: 2015 to 2017  
Validation: 2018  
Test: 2019  

No shuffling is used.

## Features and Preprocessing
Only origination time features are retained. Post approval fields, high cardinality text fields, and leakage prone variables are removed. Feature engineering includes mid FICO score, installment to income ratio, and credit age. Imputation, scaling, and encoding are performed using training set statistics only.

## Models
The following models are evaluated:
Logistic Regression as an interpretable baseline  
Decision Tree for simple nonlinear interactions  
Gradient Boosted Trees for stronger tabular performance  
FICO based baselines as industry reference points  

Models are selected using validation ROC AUC.

## Evaluation
Performance is evaluated on the held out test set using ROC AUC and Precision Recall AUC. Results fall within ranges reported in the literature for leakage free credit default prediction and highlight the limitations of origination only data.

## Data Availability
Due to GitHub file size limits, full training datasets are not included. Validation and test datasets are provided in compressed form. All preprocessing and modeling steps are reproducible using the code in this repository.

## Repository Structure
code contains preprocessing, modeling, and evaluation scripts  
train_results contains prediction outputs and evaluation plots  
LendingClub_ds contains compressed validation and test datasets

## Future Work
Future directions include SHAP based interpretability, benchmarking against additional tree based models, and fairness analysis.

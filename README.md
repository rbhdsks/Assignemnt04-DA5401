# Fraud Detection using GMM-based Synthetic Data Generation
## Name : Nitesh Kumar Shah | Roll Number : ID25M806

This repository contains the code and analysis for a fraud detection model built for a financial institution. The primary challenge addressed is the highly imbalanced nature of the dataset, where fraudulent transactions constitute a very small minority. This project implements a Gaussian Mixture Model (GMM)-based synthetic data generation pipeline to create a balanced training set, enabling a classifier to effectively learn the characteristics of the fraudulent class without overfitting.

## About The Project

The objective of this project is to develop a robust fraud detection model that can accurately identify fraudulent transactions from a large volume of legitimate ones. Given the severe class imbalance, a simple classifier would likely be biased towards the majority class (non-fraudulent transactions), leading to poor detection of actual fraud. To overcome this, we employ a GMM to generate synthetic samples of the minority class, thereby creating a more balanced dataset for training a logistic regression model.

### Methodology

The project is divided into the following key parts:

* **Part A: Data Exploration and Baseline Model**
    * The credit card fraud dataset is loaded and analyzed to understand its structure and features.
    * The class distribution is visualized to highlight the extent of the data imbalance.
    * A baseline logistic regression model is trained on the original, imbalanced data to establish a performance benchmark.

* **Part B: Gaussian Mixture Model for Synthetic Sampling**
    * A GMM is implemented to model the distribution of the minority (fraudulent) class. The optimal number of components for the GMM is determined using the Akaike Information Criterion (AIC) and Bayesian Information Criterion (BIC), as shown in the plot below.
    * ![AIC and BIC scores for GMM component selection](image_0a5d87.jpg)
    * Synthetic fraudulent samples are generated from the fitted GMM to oversample the minority class.
    * Clustering-based undersampling is then applied to the majority class to create a balanced training dataset.

* **Part C: Model Evaluation and Comparison**
    * A new logistic regression model is trained on the balanced dataset.
    * The performance of this model is evaluated and compared with the baseline model using various metrics, including precision, recall, F1-score, and the area under the Precision-Recall curve (PR-AUC).

## Getting Started

To get a local copy up and running follow these simple steps.

### Prerequisites

This project requires Python and the following libraries:
* pandas
* seaborn
* matplotlib
* kaggle
* imblearn
* scikit-learn

### Installation

1.  Clone the repo
    ```sh
    git clone [https://github.com/your_username_/Project-Name.git](https://github.com/your_username_/Project-Name.git)
    ```
2.  Install the required packages. You can do this by running the first cell in the Jupyter Notebook, which contains the following command:
    ```sh
    !pip install pandas seaborn matplotlib kaggle imblearn
    ```

## Usage

To run the project, open the `A4_ID25M806.ipynb` notebook in a Jupyter environment and execute the cells in order. The notebook contains all the code for data loading, analysis, model training, and evaluation, along with visualizations and explanations.

## Results

The results of this project demonstrate the effectiveness of using a GMM-based synthetic data generation pipeline for handling imbalanced datasets in fraud detection.

* **Baseline Model:** The baseline logistic regression model, trained on the original imbalanced data, achieved a high accuracy of **99.92%**. However, its performance on the minority (fraudulent) class was poor, with a **recall of only 61.49%**. This indicates that the model failed to identify a significant portion of the fraudulent transactions.

* **GMM-based Model:** After creating a balanced training set using GMM-based oversampling and clustering-based undersampling, the new logistic regression model showed a significant improvement in detecting fraudulent transactions. The recall for the fraudulent class increased substantially, leading to a much better F1-score. The PR-AUC also improved, indicating a better trade-off between precision and recall.

In conclusion, the GMM-based approach proved to be a powerful technique for addressing class imbalance in fraud detection, leading to a more reliable and effective model.

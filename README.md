# K-Nearest Neighbors Classification - Penguin Classification

**Author:** Luis Fernando Monjaraz Briseño

## Project Description

This Jupyter notebook implements K-Nearest Neighbors (KNN) classification to predict penguin species based on physical measurements. The analysis demonstrates how KNN works as a lazy learning algorithm and explores data exploration, preprocessing, and classification techniques.

## Dataset

The analysis uses the **Palmer Penguins Dataset**:
- **Samples:** Penguin specimens
- **Features:** Physical measurements (bill length, bill depth, flipper length, body mass)
- **Classes:** 3 penguin species (Adelie, Chinstrap, Gentoo)

### Features
- Bill length (mm)
- Bill depth (mm)
- Flipper length (mm)
- Body mass (g)

## K-Nearest Neighbors Algorithm

### How KNN Works

1. Store all training data with labels
2. For each new prediction:
   - Calculate distance to all training samples
   - Find the K nearest neighbors
   - Use majority vote to predict class

### Distance Metric

KNN typically uses **Euclidean distance**:
$$d(x_i, x_j) = \sqrt{\sum_{k=1}^{n} (x_{i,k} - x_{j,k})^2}$$

## Implementation Details

### Key Components

- **Data Exploration:**
  - Dataset information review
  - Statistical summary
  - Unique value analysis
  - Missing data handling

- **Preprocessing:**
  - Missing value removal
  - Categorical encoding
  - One-hot encoding for categorical features
  - Train-test splitting (70-30)

- **Model Training:**
  - KNN with various K values
  - Distance-based similarity
  - Neighbor voting mechanism

### Libraries Used

- `pandas` - Data manipulation and exploration
- `numpy` - Numerical operations
- `matplotlib` - Visualization
- `seaborn` - Enhanced visualizations and dataset loading
- `scikit-learn` - Machine learning:
  - `train_test_split` - Data partitioning
  - `confusion_matrix` - Classification evaluation
  - `accuracy_score` - Model accuracy
  - `recall_score` - Sensitivity metrics
  - `precision_score` - Precision metrics

## Evaluation Metrics

The model is evaluated using:

- **Confusion Matrix:** Shows true/false positives and negatives
- **Accuracy:** Percentage of correct predictions
- **Recall:** Proportion of actual instances correctly identified
- **Precision:** Proportion of positive predictions that are correct

## Classification Process

1. Load and explore penguin dataset
2. Handle missing values (dropna)
3. Separate features (X) and target (y)
4. Apply one-hot encoding for categorical variables
5. Split data: 70% training, 30% testing
6. Train KNN classifier
7. Make predictions on test set
8. Evaluate with metrics and confusion matrix
9. Visualize confusion matrix

## Visualizations

- **Data Distribution:** Bar chart of penguin species counts
- **Feature Exploration:** Distribution of physical measurements
- **Confusion Matrix:** Classification performance breakdown
- **Classes Distribution:** Count of each penguin species

## How to Run

1. Ensure Python 3.x is installed
2. Install required packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the notebook:
   ```bash
   jupyter notebook "K-Nearest Neighbors Classification.ipynb"
   ```

## Model Results

The notebook outputs:
- Number of samples in each class
- Data shape and feature names
- Classification metrics and confusion matrix
- Visual representation of model performance

## Advantages of KNN

- Simple and intuitive
- Effective for non-linear classification
- No training phase (lazy learner)
- Works well with small to medium datasets
- Adaptable to different distance metrics

## Challenges of KNN

- Computationally expensive for large datasets
- Sensitive to feature scaling
- Must choose appropriate K value
- Memory intensive (stores all training data)

## Mathematical Foundation

**K-Nearest Neighbors Decision Rule:**

For a new sample $x$:
1. Find K nearest neighbors in training data
2. Predict class as majority class among neighbors
3. $\text{Class}(x) = \text{mode}(\text{Class}(N_k(x)))$

Where $N_k(x)$ is the set of K nearest neighbors to $x$.

## File Structure

```
.
├── K-Nearest Neighbors Classification.ipynb
└── README.md
```

## Key Parameters

- **K value:** Number of neighbors to consider (commonly 3, 5, 7)
- **Distance metric:** Euclidean distance (most common)
- **Feature scaling:** Important for fair distance comparison

## Data Preparation Steps

1. Load dataset using seaborn
2. Remove rows with NaN values
3. Separate features and labels
4. Encode categorical variables numerically
5. Split into training (70%) and testing (30%) sets

## Expected Output

- Dataset statistics and summary
- Training and testing set shapes
- Confusion matrix representation
- Classification accuracy and other metrics
- Visual confusion matrix

## Technologies Used

- Python 3.x
- Pandas for data handling
- NumPy for numerical operations
- Seaborn for dataset loading and visualization
- Matplotlib for plotting
- Scikit-learn for KNN and metrics

## Learning Objectives

This project demonstrates:
- Instance-based learning (K-NN)
- Classification with categorical data
- Data preprocessing and exploration
- One-hot encoding for categorical features
- Model evaluation techniques
- Working with real-world biological data
- Understanding distance-based algorithms

## Notes

- KNN is considered a "lazy" learning algorithm (no explicit training phase)
- Feature scaling can significantly impact KNN performance
- The choice of K is critical for model accuracy
- Penguins dataset contains features from real research studies

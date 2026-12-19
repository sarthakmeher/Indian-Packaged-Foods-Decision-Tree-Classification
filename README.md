# Indian Packaged Foods Classification Using Decision Tree

## Problem Statement

Build a Machine Learning classification model using the **Decision Tree** algorithm to predict the **food category** of a packaged food product based on its nutritional composition.

## Dataset

Indian Packaged Foods Nutritional Composition Dataset (2026) – `packaged_foods_india-Ieivcg.csv`

- 852 packaged food products sold in India
- Target variable: `Category` (13 classes – Chocolate, Snacks, Instant Food, Juice, Biscuit, Icecream, Sweets, Cake, Spread, Sauce, Dairy, Waffle, Wafer)
- Features used (13): Serving size, Calories, Carbohydrates, Proteins, Total fat, Saturated fat, Trans fat, Sugar, Sodium, Dietary fibre, Cholesterol, Calcium, Iron

## Project Steps

1. Import libraries and load the dataset
2. Understand the dataset (info, describe, missing values, duplicates)
3. Data cleaning
   - Drop almost-empty columns (`Collected_By`, `Remarks`, `Source_of_Data`, `Collection_Date`)
   - Convert text values like `<1`, `7,65`, `4L8` in nutrient columns to numbers
   - Remove duplicate rows
4. Exploratory Data Analysis (category distribution, calories distribution, calories vs category, average nutrients, correlation heatmap)
5. Feature encoding and missing values
   - Missing values filled with the median
   - `Category` encoded using Label Encoding
   - `Item name`, `Brand_Name`, `Sub_Category` and `Ingredients` are not used as features
6. Train-test split (80% train, 20% test, stratified, `random_state=42`)
7. Build the Decision Tree model (`criterion='entropy'`, `max_depth=7`)
8. Model evaluation (accuracy, precision, recall, F1 score, confusion matrix, classification report)
9. Visualize the decision tree and feature importance
10. Predict the category of a new food product

## Repository Files

| File | Description |
| --- | --- |
| `Decision_Tree_Packaged_Foods.ipynb` | Complete notebook with code and outputs |
| `packaged_foods_india-Ieivcg.csv` | Dataset |
| `README.md` | Project documentation |

## How to Run

1. Open `Decision_Tree_Packaged_Foods.ipynb` in Google Colab.
2. Upload `packaged_foods_india-Ieivcg.csv` in the Colab Files panel.
3. Run all the cells in order.

## New Product Prediction

| Feature | Value |
| --- | --- |
| Item name | High Protein Snack |
| Brand_Name | Sample Brand |
| Serving_Size_g | 50 |
| Calories_kcal | 220 |
| Carbohydrates_g | 25 |
| Proteins_g | 12 |

Only 4 nutrient values are given, so the remaining nutrients are filled with the median of the dataset.

**Predicted category: `BISCUIT`**

## Results

| Metric | Score |
| --- | --- |
| Accuracy | 0.69 |
| Precision (weighted) | 0.71 |
| Recall (weighted) | 0.69 |
| F1 Score (weighted) | 0.69 |

## Conclusion

- The dataset has 852 products in 13 categories, and the categories are imbalanced (Chocolate has the most products, Wafer the least).
- Some nutrient columns had text values like `<1` and `7,65`, which were cleaned before building the model.
- The Decision Tree gives around 69% accuracy. Juice and Chocolate are predicted well, while small categories like Wafer and Waffle are predicted poorly because of very few samples.
- Sugar, carbohydrates, fat and sodium are the most important features.
- For the new product, only 4 of 13 nutrients were given and the rest were filled with the median, so the prediction is only an estimate.

## Tools Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Google Colab

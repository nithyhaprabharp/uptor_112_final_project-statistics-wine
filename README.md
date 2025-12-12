
##  Project Title

Statistical Analysis & Simple Classification Modeling on the Wine Dataset

##  Project Description

This project is to performs an in‑depth statistical analysis and compute **10+ statistical measures** from a chosen numeric feature of the Wine dataset.
Additionally, a Logistic Regression model is trained to classify wine types based on chemical properties.

This project demonstrates:
- Understanding of descriptive statistics  
- Ability to visualize distributions  
- Interpretation of statistical patterns  
- Basic predictive modeling workflow  

##  Project Goals

1. Load and explore the Wine dataset.  
2. Select a numeric feature (**Alcohol**) for detailed statistical analysis.  
3. Compute **10+ statistical measures**, including:
   - Mean, Median, Mode  
   - Standard Deviation, Variance, Range  
   - Skewness, Kurtosis  
   - Quantiles (Q1, Q2, Q3), IQR  
   - Correlation & Covariance with another feature  
4. Visualize the computed statistics using:
   - Bar chart  
   - Histogram  
   - Boxplot  
   - KDE plot  
5. Train a simple **Logistic Regression** model to classify wine types.  
6. Evaluate the model using accuracy, classification report, and confusion matrix.

---

##  Dataset Description

The dataset contains **chemical analysis results** of wines grown in the same region but derived from three different cultivars.

**Total Columns: 14**
- 13 numeric chemical features  
- 1 target column (`Class`) with values: 1, 2, 3  

**Example Features:**
- Alcohol  
- Malic Acid  
- Magnesium  
- Flavanoids  
- Color Intensity  
- Proline  


## Statistical Measures Computed
The following statistics were calculated for the **Alcohol** column:

- 1. Mean  
- 2. Median  
- 3. Mode  
- 4. Standard Deviation  
- 5. Variance  
- 6. Range  
- 7. Skewness  
- 8. Kurtosis  
- 9. Q1 (25%), Q2 (50%), Q3 (75%)  
- 10. Interquartile Range (IQR)  
- 11. Correlation with Proline  
- 12. Covariance with Proline  

These metrics help understand the **distribution**, **spread**, **shape**, and **relationships** of alcohol content across all wine samples.

### Interpretation of Your Statistical Output

1. Mean: 13.0006
- This is the average alcohol content across all wine samples.
- If you add all alcohol values and divide by the number of wines, you get ~13.0.
Meaning:
Most wines in this dataset have around 13% alcohol.

2. Median: 13.05
- The middle value when all alcohol values are sorted.
- Half the wines have alcohol below 13.05, half above.
Meaning:
The distribution is fairly centered around 13%.

3. Mode: 12.37
- The most frequently occurring alcohol value.
Meaning:
12.37% alcohol appears more often than any other single value.

4. Standard Deviation: 0.8118
- Measures spread around the mean.
- A small value (<1) means alcohol values don’t vary too much.
Meaning:
Most wines are within ±0.8% alcohol from the mean.

5. Variance: 0.6590
- Square of standard deviation.
- Also indicates spread.
Meaning:
Low variance → alcohol levels are consistent across wines.

6. Range: 3.8
- Difference between max and min alcohol values.
Meaning:
The lowest alcohol wine and highest alcohol wine differ by 3.8%.

7. Skewness: -0.051
- Measures symmetry of the distribution.
- Negative value → slight left skew (longer tail on the left).
Meaning:
Alcohol values are almost symmetric, with a tiny lean toward lower values.

8. Kurtosis: -0.852
- Measures peakedness or tail heaviness.
- Negative → flatter than a normal distribution (platykurtic).
Meaning:
Alcohol values are more spread out and have lighter tails than a normal curve.

9. 25th Percentile (Q1): 12.36
- 25% of wines have alcohol ≤ 12.36%.

10. 50th Percentile (Q2): 13.05
- Same as median.

11. 75th Percentile (Q3): 13.67
- 75% of wines have alcohol ≤ 13.67%.

12. IQR: 1.315
- Q3 – Q1
- Middle 50% of alcohol values fall within a 1.315% range.
Meaning:
The central portion of the data is tightly packed.

13. Correlation with Proline: 0.6437
- Correlation ranges from -1 to +1.
- +0.64 = moderately strong positive correlation.
Meaning:
As Alcohol increases, Proline also tends to increase.
These two features move together.

14. Covariance with Proline: 164.56
- Measures how two variables change together.
- Positive → they increase together.
- Large value because covariance is not scaled.
Meaning:
Alcohol and Proline have a strong upward relationship, but the number itself is not directly interpretable without scaling.


---

## Visualizations 

###  1. Bar Chart of All Statistics  
Shows the magnitude of each computed statistical measure.

###  2. Histogram + KDE  
Displays the frequency distribution and density of alcohol values.

###  3. Boxplot  
Highlights median, quartiles, and potential outliers.

###  4. KDE Plot  
Shows the smooth probability density curve.

These visuals make the statistical findings easier to interpret.

---

##  Machine Learning Model

###  Model Used  
**Logistic Regression** (multi-class classification)

### Steps:
- Split dataset into training and testing sets  
- Standardize features using `StandardScaler`  
- Train Logistic Regression with `class_weight='balanced'`  
- Predict wine classes  
- Evaluate using:
  - Accuracy  
  - Classification Report  
  - Confusion Matrix Heatmap  


### Purpose  
This simple model demonstrates how statistical features can be used for predictive tasks.


##  Conclusion
This assignment successfully demonstrates the use of descriptive statistics, data visualization, and basic machine learning on the Wine dataset.  
The project highlights how statistical understanding supports better modeling decisions and provides a strong foundation for more advanced data analysis tasks.



from sklearn.datasets import load_iris
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.cluster import KMeans

COLOR_ANSI_RED = '\033[31m'
COLOR_ANSI_GREEN = '\033[32m'
COLOR_ANSI_BLUE = '\033[34m'
COLOR_ANSI_YELLOW = '\033[33m'
COLOR_ANSI_FIOL = '\033[35m'
COLOR_ANSI_RESET = '\033[0m'

def GetKmean(text, x):
    print(f"\n\n{COLOR_ANSI_FIOL}KMean metod in processing ({text}){COLOR_ANSI_RESET}...")
    kmeans = KMeans(n_clusters = 3, random_state = 10)
    kmeans.fit(x)

    yKmean = kmeans.labels_
    clustersCenter = kmeans.cluster_centers_
    print(f"Center of clusters:")
    for i, c in enumerate(clustersCenter):
        print(f"For {COLOR_ANSI_GREEN}{i}{COLOR_ANSI_RESET} cluster - {COLOR_ANSI_BLUE}{c}{COLOR_ANSI_RESET}")
    tab = pd.crosstab(y, yKmean, rownames = ['Classes'], colnames = ['Clusters'])
    print(f"{COLOR_ANSI_YELLOW}Confusion Matrix{COLOR_ANSI_RESET}\n{tab}")
    correct = np.sum(np.max(tab.values, axis = 0))
    total = np.sum(tab.values)
    acc = correct / total
    err = 1 - acc
    print(f"Correct: {COLOR_ANSI_YELLOW}{correct}{COLOR_ANSI_RESET}")
    print(f"Total: {COLOR_ANSI_YELLOW}{total}{COLOR_ANSI_RESET}")
    print(f"Accuracy: {COLOR_ANSI_GREEN}{acc:.4f}{COLOR_ANSI_RESET}")
    print(f"Error: {COLOR_ANSI_RED}{err * 100:.1f}{COLOR_ANSI_RESET}%")

iris = load_iris()
x = iris.data
y = iris.target
data = pd.DataFrame(data = iris.data, columns = iris.feature_names)
print(f"\n{COLOR_ANSI_FIOL}Sample 'iris'{COLOR_ANSI_RESET}\n {data.head()}")
print(f"\n{COLOR_ANSI_FIOL}Structure of sample 'iris'{COLOR_ANSI_RESET}")
data.info()
print(f"\n{COLOR_ANSI_FIOL}Features{COLOR_ANSI_RESET} ({COLOR_ANSI_GREEN}{len(iris.feature_names)}{COLOR_ANSI_RESET}) {COLOR_ANSI_YELLOW}{iris.feature_names}{COLOR_ANSI_RESET}")
print(f"\n{COLOR_ANSI_FIOL}Classes{COLOR_ANSI_RESET} ({COLOR_ANSI_GREEN}{len(iris.target_names)}{COLOR_ANSI_RESET}) {COLOR_ANSI_RED}{iris.target_names}{COLOR_ANSI_RESET}")
print(f"\n{COLOR_ANSI_FIOL}Descriptive Statistics:{COLOR_ANSI_RESET}\n {data.describe()}")
features = iris.feature_names
classes = iris.target_names

print(f"\n{COLOR_ANSI_FIOL}Variance Threshold Method{COLOR_ANSI_RESET}")
df = pd.DataFrame(x, columns = iris.feature_names)
variance = df.var()
print(f"{COLOR_ANSI_YELLOW}Variances:{COLOR_ANSI_RESET}\n{variance}")
threshold = 0.2
selector = VarianceThreshold(threshold = threshold)
xVar = selector.fit_transform(x)
featuresSelected = df.columns[selector.get_support()]
print(f"Selected features: {COLOR_ANSI_GREEN}{list(featuresSelected)}{COLOR_ANSI_RESET}")

plt.figure()
plt.bar(variance.index, variance.values, color = 'skyblue', edgecolor = 'navy')
plt.title("Variance Threshold Method")
plt.xlabel("Features")
plt.ylabel("Variance")
plt.axhline(y = threshold, c = "r", linestyle = '--')
plt.show()

print(f"\n{COLOR_ANSI_FIOL}Univariate Feature Selection{COLOR_ANSI_RESET}")
selector = SelectKBest(score_func = f_classif, k = 3)
xUFS = selector.fit_transform(x, y)
scores = selector.scores_
featuresSelected = df.columns[selector.get_support()]
print(F"Feature scores: {COLOR_ANSI_BLUE}{scores}{COLOR_ANSI_RESET}")
print(f"Selected features: {COLOR_ANSI_GREEN}{list(featuresSelected)}{COLOR_ANSI_RESET}")

plt.figure()
plt.bar(features, scores)
plt.title("Feature Importance (F-test)")
plt.xlabel("Features")
plt.ylabel("F-score")
plt.show()

print(f"\n{COLOR_ANSI_FIOL}Recursive Feature Elimination{COLOR_ANSI_RESET}")
model = LogisticRegression(max_iter = 1000)
selector = RFE(estimator = model, n_features_to_select = 3)
xRFE = selector.fit_transform(x, y)
ranking = selector.ranking_
featuresSelected = df.columns[selector.get_support()]
print(F"Feature ranking: {COLOR_ANSI_BLUE}{ranking}{COLOR_ANSI_RESET}")
print(f"Selected features: {COLOR_ANSI_GREEN}{list(featuresSelected)}{COLOR_ANSI_RESET}")

plt.figure()
plt.bar(features, ranking)
plt.title("Feature Ranking (RFE)")
plt.xlabel("Features")
plt.ylabel("Ranking (lower is better)")
plt.show()

print(f"\n{COLOR_ANSI_FIOL}L1-based feature selection{COLOR_ANSI_RESET}")
model = LogisticRegression(C = 0.3, solver = 'saga', l1_ratio = 1, max_iter = 5000)
selector = SelectFromModel(model)
xLone = selector.fit_transform(x, y)
coef = np.mean(np.abs(selector.estimator_.coef_), axis = 0)
featuresSelected = df.columns[selector.get_support()]
print(F"Feature coef: {COLOR_ANSI_BLUE}{coef}{COLOR_ANSI_RESET}")
print(f"Selected features: {COLOR_ANSI_GREEN}{list(featuresSelected)}{COLOR_ANSI_RESET}")

plt.figure()
plt.bar(features, coef)
plt.title("L1-based feature selection")
plt.xlabel("Features")
plt.ylabel("Coefs")
plt.show()

print(f"\n{COLOR_ANSI_FIOL}Treebased feature selection{COLOR_ANSI_RESET}")
model = ExtraTreesClassifier(n_estimators = 100, random_state = 10)
model.fit(x, y)
featuresImport = model.feature_importances_
selector = SelectFromModel(model, threshold = "mean", prefit = True)
xTree = selector.transform(x)
featuresSelected = df.columns[selector.get_support()]
print(F"Coef. importances: {COLOR_ANSI_BLUE}{featuresImport}{COLOR_ANSI_RESET}")
print(f"Selected features: {COLOR_ANSI_GREEN}{list(featuresSelected)}{COLOR_ANSI_RESET}")

plt.figure()
plt.bar(features, featuresImport)
plt.title("Treebased feature selection")
plt.xlabel("Features")
plt.ylabel("Coef. Importance")
plt.show()

print(f"\n{COLOR_ANSI_FIOL}Compare results{COLOR_ANSI_RESET}")
GetKmean("Variance Threshold Method", xVar)
GetKmean("Univariate Feature Selection", xUFS)
GetKmean("Recursive Feature Elimination", xRFE)
GetKmean("L1-based feature selection", xLone)
GetKmean("Treebased feature selection", xTree)

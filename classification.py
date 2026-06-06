import pandas as pd
# from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from lazypredict.Supervised import LazyClassifier
import pickle

data = pd.read_csv("diabetes.csv")
# profile = ProfileReport(data, title="Diabetes Report")
# profile.to_file("diabetes.html")
target = "Outcome"
x = data.drop(target, axis=1)
y = data[target]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=1009)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
# models, predictions = clf.fit(x_train, x_test, y_train, y_test)


# params = {
#     "n_estimators": [50, 100, 200],
#     "criterion": ["gini", "entropy", "log_loss"],
#     # "max_depth": [None, 2, 5]
# }
#
# model = GridSearchCV(
#     estimator=SVC(),
#     param_grid=params,
#     scoring="recall",
#     cv=5,
#     verbose=2,
#     n_jobs=4
# )
model = RandomForestClassifier(random_state=100)
model.fit(x_train, y_train)
# print(model.best_score_)
# print(model.best_params_)
# print("---------")
# # pickle.dump([model, scaler], open("model.pkl", 'wb'))
y_predict = model.predict(x_test)
# print(y_predict)
# y_predict = model.predict_proba(x_test)
# print(y_predict)
print(classification_report(y_test, y_predict))



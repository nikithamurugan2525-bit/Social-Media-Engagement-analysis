# Bi variate analysis :

# NUMERICAL : 1 . Scatterplot

# Plotly :  used for the data visualization and machine learning models for graph , plot,and creating the dashboards and 3D plots

# simple plot
import plotly.express as px
from seaborn import load_dataset

fig = px.line(x=[1,2,3],y=[1,2,3])
fig.show()

# Types of chart :

# 1. line chart

import plotly.express as px

fig = px.line(x=[1,2,3],y=[2,4,6],title = 'Line graph')
fig.show()


# for scatter plot:
fig = px.scatter(x=[1,3,5,7],y = [2,4,6,8])
fig.show()

# color  attributes with different colors:
import plotly.express as px
df = px.data.iris()

fig = px.scatter(df, x="sepal_width", y="sepal_length",
                 color="species")
fig.show()


# correlation :
# By using the numpy

import numpy as np
x = np.array([1,2,3,4,5])
y = np.array([2,4,6,8,10])
corr = np.corrcoef(x,y)
print("Correlation coefficient :",corr)


# by using the pandas:
import pandas as pd


data = pd.DataFrame(
    {'X': [1, 2, 3, 4, 5], 'Y': [5, 7, 3, 9, 1]})
corre = data['X'].corr(data['Y'])
print("Correlation using the pandas :",corre)

# Regression :
# 1.Linear Regression:

from sklearn.linear_model import LinearRegression

x = np.array([10,20,30,40,50])
y = np.array([1,4,9,16,25])

model = LinearRegression()
model.fit(x,y)
print("predicted score :",model.predict([4])[0])
print("Coefficient",model.coef_)
print("Intercept",model.intercept_)


# Multiple Regression :
from sklearn.linear_model import LinearRegression
x = [[2,90],[3,40],[5,80],[5,100]]
y = [25,30,40,45]

model = LinearRegression()
model.fit(x,y)

print("prediction:",model.predict(x,y))
print("coefficient :",model.coef_)
print("Intercept:",model.intercept_)

# Polynomial Regression : using the formula 1+x^2 + x^3 + x^4 +......

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

x = np.array([5,10,15,20,25])
y = [2,4,6,8,10]
poly = PolynomialFeatures(degree = 2)
x_poly = poly.fit_transform(x)

model = LinearRegression()
model.fit(x_poly,y)

print("prediction :",model.predict(poly.transform([4]))[0])


# Chi square testing :
# Chi-squared test indicates that there is a relationship between two entities. Handling data often involves testing hypotheses to extract useful information. In categorical analysis, chi-square tests are used to determine whether observed frequencies differ significantly from expected frequencies under a given hypothesi
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

df = 2
alpha = 0.05

critical_value = stats.chi2.ppf(1 - alpha, df)
print(critical_value)

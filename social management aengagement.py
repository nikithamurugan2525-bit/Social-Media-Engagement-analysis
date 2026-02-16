import pandas as pd
import numpy as np
import  plotly.express as px
from sklearn.linear_model  import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


df = pd.read_csv('Social Media Engagement Dataset.csv')
print(df.dtypes)
# For the numerical types of datas :

x = df[['likes_count']]
y = df['shares_count']
model = LinearRegression()
model.fit(x,y)

fig = px.scatter(x=df['likes_count'],y=df['shares_count'],color=df['day_of_week'],title='Amount of likes and shares depending upon the week of day ')
fig.show()

print("prediction :", model.predict(x),y)
print("Coefficient :",model.coef_)
print("Intercept :",model.intercept_)

# for the categorical and the numerical datas:

x1 = df['brand_name']
y1 = df['sentiment_score']

fig = px.box(x=x1,y=y1,title="Categorical Vs numerical data")
fig.show()

# categorical vs categorical datas :

x2 = df['language']
y2 = df['location']

fig = px.bar(x=x2,y=y2)
fig.show()


x4 = df[['language']]
y4 = df['location']
poly = PolynomialFeatures(degree=2)
a = poly.fit_transform(x)
model.fit(a,y)
print("prediction using polynomial features :",model.predict(poly.transform(x)))

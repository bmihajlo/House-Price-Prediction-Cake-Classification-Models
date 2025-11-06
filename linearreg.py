import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk

df = pd.read_csv('house_prices_train.csv')


print(df.head())
print(df.tail())
print(df.info())
print(df.describe())


input_features = ['Year_built', 'Area', 'Bath_no', 'Bedroom_no']

plt.figure(figsize=(12, 10))
for i, feature in enumerate(input_features):
    plt.subplot(2, 2, i+1)
    plt.scatter(df[feature], df['Price'], alpha=0.6)
    plt.title(f"Price vs {feature}")
    plt.xlabel(feature)
    plt.ylabel("Price")
plt.tight_layout()
plt.show()




print(df.corr().tail(1))

print("Broj nula u podacima")
print(df.isnull().sum())

X = df[['Year_built', 'Area', 'Bath_no']]
Y = df['Price']


X_train, X_val, Y_train,Y_val = sk.model_selection.train_test_split(X, Y, test_size=0.25)

model = sk.linear_model.LinearRegression()
model.fit(X_train, Y_train)
print(model.score(X_val, Y_val))


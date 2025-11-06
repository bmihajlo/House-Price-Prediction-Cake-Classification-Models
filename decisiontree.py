import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn as sk

df = pd.read_csv('cakes_train.csv')

print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

df['eggs'] = df['eggs'] * 70
df['sum'] = df[['flour', 'eggs', 'sugar', 'milk', 'butter', 'baking_powder']].sum(axis=1)
for col in ['flour', 'eggs', 'sugar', 'milk', 'butter', 'baking_powder']:
    df[col] = df[col] / df['sum']


plt.figure(figsize=(10, 8))
corr_matrica = df.copy()
corr_matrica['type'] = corr_matrica['type'].map({'muffin': 0, 'cupcake': 1})
sns.heatmap(corr_matrica.corr(), annot=True)
plt.title("Korelaciona matrica atributa")
plt.show()

atributi = ['flour', 'eggs', 'sugar', 'milk', 'butter', 'baking_powder']
X = df[atributi]
Y = df['type']

Y = Y.map({'muffin': 0, 'cupcake': 1})

X_train, X_valid, Y_train, Y_valid = sk.model_selection.train_test_split(X, Y, test_size=0.25)

model = sk.tree.DecisionTreeClassifier(random_state=42)
model.fit(X_train, Y_train)

plt.figure(figsize=(20, 10))
sk.tree.plot_tree(model, feature_names=atributi, class_names=['muffin', 'cupcake'], filled=True)
plt.title("Decision Tree")
plt.show()

Y_pred = model.predict(X_valid)
print(sk.metrics.accuracy_score(Y_valid, Y_pred))
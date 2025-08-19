import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

url = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
penguins = pd.read_csv(url)

penguins_after_dropna = penguins.dropna()

le = LabelEncoder()
penguins_after_dropna['sex_encoded'] = le.fit_transform(penguins_after_dropna['sex'])

scaler = StandardScaler()
features_train = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'sex_encoded']
X = pd.DataFrame(scaler.fit_transform(penguins_after_dropna[features_train]), columns=features_train)

y = penguins_after_dropna['species']

model = KNeighborsClassifier(n_neighbors=7)
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print(f"Acurácia em cada fold: {scores}")
print(f"Acurácia média: {scores.mean()}")
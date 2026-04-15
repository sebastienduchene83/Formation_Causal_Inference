print("OK VS Code")
import pandas as pd
import statsmodels.api as sm
import numpy as np
from causaldata import gapminder

df = gapminder.load_pandas().data
df = df[["lifeExp", "gdpPercap", "pop"]].dropna().copy()

df["log_gdpPercap"] = np.log(df["gdpPercap"])
df["pop_millions"] = df["pop"] / 1_000_000

print("\n=== Statistiques descriptives ===")
print(df[["lifeExp", "log_gdpPercap", "pop_millions"]].describe())

X = df[["log_gdpPercap", "pop_millions"]]
X = sm.add_constant(X)
y = df["lifeExp"]

model = sm.OLS(y, X).fit(cov_type="HC1")

print(model.summary())
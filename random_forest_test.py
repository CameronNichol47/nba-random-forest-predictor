import os
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from random_forest import RandomForest
from sklearn.metrics import confusion_matrix

def spurs_okc_df():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    columns = [
        ('Unnamed: 2_level_0', 'Date'),
        ('Unnamed: 4_level_0', 'Opp'),
        ('Unnamed: 3_level_0', 'Unnamed: 3_level_1'),
        ('Score', 'Rslt'),
        ('Advanced', 'ORtg'),
        ('Advanced', 'DRtg'),
        ('Advanced', 'TS%'),
        ('Offensive Four Factors', 'eFG%'),
        ('Offensive Four Factors', 'TOV%'),
        ('Offensive Four Factors', 'ORB%'),
        ('Offensive Four Factors', 'FT/FGA')
    ]

    html_path = os.path.join(BASE_DIR, "2025-26 San Antonio Spurs Team Game Log _ Basketball-Reference.com.html")
    tables = pd.read_html(html_path)
    spurs_reg = tables[0]
    spurs_reg["Playoff"] = 0

    spurs_post = tables[1]
    spurs_post["Playoff"] = 1

    spurs_df = pd.concat([spurs_reg, spurs_post])
    spurs_playoff = spurs_df["Playoff"].copy()
    spurs_df = spurs_df[columns].copy()
    spurs_df.columns = ["Date", "Opponent", "Location", "Result", "ORtg", "DRtg", "TS", "eFG", "TOV", "ORB", "FT_FGA"]
    spurs_df["Playoff"] = spurs_playoff.values
    spurs_df["Team"] = "SAS"

    html_path = os.path.join(BASE_DIR, "2025-26 Oklahoma City Thunder Team Game Log _ Basketball-Reference.com.html")
    tables = pd.read_html(html_path)
    okc_reg = tables[0]
    okc_reg["Playoff"] = 0

    okc_post = tables[1]
    okc_post["Playoff"] = 1

    okc_df = pd.concat([okc_reg, okc_post])
    okc_playoff = okc_df["Playoff"].copy()
    okc_df = okc_df[columns].copy()
    okc_df.columns = ["Date", "Opponent", "Location", "Result", "ORtg", "DRtg", "TS", "eFG", "TOV", "ORB", "FT_FGA"]
    okc_df["Playoff"] = okc_playoff.values
    okc_df["Team"] = "OKC"

    return pd.concat([spurs_df, okc_df], ignore_index=True)

df = spurs_okc_df()

df["Location"] = df["Location"].apply(lambda x: "A" if x == "@" else "H")
df = df[df["ORtg"] != "ORtg"]
df = df.dropna(subset=["ORtg"])


#print("OKC vs SAS", count)

numeric_cols = [
    "ORtg",
    "DRtg",
    "TS",
    "eFG",
    "TOV",
    "ORB",
    "FT_FGA"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col])

df["Win"] = (df["Result"] == "W").astype(int)
df["Home"] = (df["Location"] == "H").astype(int)

df["Date"] = pd.to_datetime(df["Date"])

df["HeadToHead"] = (
    ((df["Team"] == "OKC") & (df["Opponent"] == "SAS")) |
    ((df["Team"] == "SAS") & (df["Opponent"] == "OKC"))
).astype(int)

df = df.sort_values(["Team", "Date"])

df["Win_last5"] = (
    df.groupby("Team")["Win"]
      .transform(lambda x: x.shift(1).rolling(5).mean())
)

for col in numeric_cols:
    df[f"{col}_last5"] = (
        df.groupby("Team")[col]
          .transform(lambda x: x.shift(1).rolling(5).mean())
    )

rolling_cols = [f"{col}_last5" for col in numeric_cols] + ["Win_last5"]
df = df.dropna(subset=rolling_cols).reset_index(drop=True)

#print(df.to_string())
#print(df[["Team", "Date", "ORtg", "ORtg_last5"]].head(6))

base_df = df.copy()

train_df, test_df = train_test_split(
    base_df,
    test_size=0.2,
    random_state=1234
)

okc_home = train_df[
    (train_df["Team"] == "OKC") &
    (train_df["Location"] == "H")
]

spurs_away = train_df[
    (train_df["Team"] == "SAS") &
    (train_df["Location"] == "A")
]

playoff_games = train_df[
    train_df["Playoff"] == 1
]

train_df_weighted = pd.concat(
    [train_df, okc_home, spurs_away, playoff_games],
    ignore_index=True
)

features = [
    "Home",
    "Playoff",
    "HeadToHead",
    "Win_last5",
    "ORtg_last5",
    "DRtg_last5",
    "TS_last5",
    "eFG_last5",
    "TOV_last5",
    "ORB_last5",
    "FT_FGA_last5"
]
X_train = train_df_weighted[features].values
y_train = train_df_weighted["Win"].values

X_test = test_df[features].values
y_test = test_df["Win"].values

clf = RandomForest(
    n_trees=300,
    max_depth=10
)

clf.fit(X_train, y_train)

predictions = clf.predict(X_test)

acc = np.mean(predictions == y_test)

print("Train rows:", len(train_df))
print("Weighted train rows:", len(train_df_weighted))
print("Test rows:", len(test_df))
print("Accuracy:", acc)

print(confusion_matrix(y_test, predictions))

print(df["Win"].value_counts())
print(df["Win"].value_counts(normalize=True))

okc_latest = df[df["Team"] == "OKC"].sort_values("Date").iloc[-1]

game7 = np.array([[
    1,                         # Home: OKC is home
    1,                         # Playoff
    1,                         # HeadToHead
    okc_latest["Win_last5"],
    okc_latest["ORtg_last5"],
    okc_latest["DRtg_last5"],
    okc_latest["TS_last5"],
    okc_latest["eFG_last5"],
    okc_latest["TOV_last5"],
    okc_latest["ORB_last5"],
    okc_latest["FT_FGA_last5"]
]])

game7_prediction = clf.predict(game7)

print("Game 7 Prediction:", "OKC Win" if game7_prediction[0] == 1 else "OKC Loss")
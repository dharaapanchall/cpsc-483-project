
import glob, os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42



try:
    from google.colab import files
    if not glob.glob("*marvel_cast*.csv") or not glob.glob("*marvel_master*.csv"):
        files.upload()
except ImportError:
    pass

cast = pd.read_csv(glob.glob("*marvel_cast*.csv")[0])
master = pd.read_csv(glob.glob("*marvel_master*.csv")[0])
print("cast rows:", cast.shape, "| master rows:", master.shape)
cast.head()


tinfo = master.drop_duplicates(["title", "year"])[
    ["title", "year", "is_tv_series", "is_animated", "is_mcu_canon", "universe"]]
df = cast.merge(tinfo, on=["title", "year"], how="left")
df["title_key"] = df.title + " (" + df.year.astype(str) + ")"   
df = df.sort_values(["year", "title", "cast_order"]).reset_index(drop=True)
history = {}                      
prior_n, prior_best = {}, {}
for (yr, key), g in df.groupby(["year", "title_key"], sort=True):
    for idx, row in g.iterrows():
        past = [o for (y, o) in history.get(row.actor_tmdb_id, []) if y < yr]
        prior_n[idx] = len(past)
        prior_best[idx] = min(past) if past else 15   
    for idx, row in g.iterrows():
        history.setdefault(row.actor_tmdb_id, []).append((yr, row.cast_order))
df["prior_marvel_titles"] = pd.Series(prior_n)
df["prior_best_billing"] = pd.Series(prior_best)


STOP = {"the", "of", "and", "a", "man", "men", "in", "season", "series", "tv", "vol", "2", "3", "ii"}
def words(s):
    return {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}
def character_in_title(r):
    main_title = r.title.split(":")[0].split("(")[0]
    return int(bool(words(main_title) & words(r.character)))

df["character_in_title"] = df.apply(character_in_title, axis=1)
df["voice_role"] = df.character.fillna("").str.contains("voice", case=False).astype(int)
df["has_photo"] = df.profile_path.notna().astype(int)
df["log_actor_popularity"] = np.log1p(df.popularity)   
df["cast_listed"] = df.groupby("title_key").cast_order.transform("size")

df = pd.get_dummies(df, columns=["universe"], prefix="uni", dtype=int)
for c in ["is_tv_series", "is_animated", "is_mcu_canon"]:
    df[c] = df[c].fillna(0)

FEATURES = ["log_actor_popularity", "prior_marvel_titles", "prior_best_billing", "character_in_title",
            "voice_role", "has_photo", "year", "is_tv_series", "is_animated", "is_mcu_canon",
            "cast_listed"] + [c for c in df if c.startswith("uni_")]
X, y, groups = df[FEATURES], df.cast_order, df.title_key
print(len(FEATURES), "features:", FEATURES)

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups.iloc[train_idx]
print(f"train: {len(X_train)} rows from {groups_train.nunique()} titles")
print(f"test:  {len(X_test)} rows from {groups.iloc[test_idx].nunique()} titles")

param_grid = {"max_depth": [2, 3, 4, 5, 6, 8, 10, None],
              "min_samples_leaf": [1, 5, 10, 20, 40]}
grid = GridSearchCV(DecisionTreeRegressor(random_state=RANDOM_STATE), param_grid,
                    cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error")
grid.fit(X_train, y_train, groups=groups_train)
tree = grid.best_estimator_     
print("Best parameters:", grid.best_params_)
print("Best CV RMSE: %.3f" % -grid.best_score_)


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}

baseline_pred = np.full(len(y_test), y_train.mean()) 
unpruned = DecisionTreeRegressor(random_state=RANDOM_STATE).fit(X_train, y_train)

results = pd.DataFrame({
    "Decision tree (test)": metrics(y_test, tree.predict(X_test)),
    "Baseline: mean (test)": metrics(y_test, baseline_pred),
    "Decision tree (train)": metrics(y_train, tree.predict(X_train)),
    "Unpruned tree (train)": metrics(y_train, unpruned.predict(X_train)),
    "Unpruned tree (test)": metrics(y_test, unpruned.predict(X_test)),
}).T.round(3)
print("Training-set mean billing position: %.2f" % y_train.mean())
results

print(export_text(tree, feature_names=FEATURES))

importance = pd.Series(tree.feature_importances_, FEATURES).sort_values(ascending=False)
importance[importance > 0].round(3)



plt.figure(figsize=(18, 8))
plot_tree(tree, feature_names=FEATURES, filled=False, max_depth=2, fontsize=11, impurity=False)
plt.title("Top levels of the final decision tree (value = average billing position)")
plt.show()


plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)

depths = range(1, 13)
train_rmse, cv_rmse = [], []
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
    train_rmse.append(np.sqrt(mean_squared_error(y_train, m.fit(X_train, y_train).predict(X_train))))
    cv_rmse.append(-cross_val_score(m, X_train, y_train, groups=groups_train, cv=GroupKFold(5),
                                    scoring="neg_root_mean_squared_error").mean())
print(pd.DataFrame({"depth": depths, "train RMSE": train_rmse, "CV RMSE": cv_rmse}).round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(depths, train_rmse, "-o", label="Training RMSE")
ax.plot(depths, cv_rmse, "-o", label="5-fold CV RMSE (grouped by title)")
ax.set_xlabel("max_depth (no leaf-size limit)"); ax.set_ylabel("RMSE (billing positions)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/Figure1_depth_curve.png", dpi=200); plt.show()


imp = importance[importance > 0].sort_values()
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.barh(imp.index, imp.values)
for i, v in enumerate(imp.values):
    ax.text(v + .01, i, f"{v:.0%}", va="center")
ax.set_xlabel("Feature importance (share of error reduction)")
fig.tight_layout(); fig.savefig("figures/Figure3_importance.png", dpi=200); plt.show()



pred = tree.predict(X_test)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.boxplot([pred[y_test.values == k] for k in range(15)], positions=range(15), widths=.6)
ax.plot([0, 14], [0, 14], ls="--", color="gray", lw=1)
ax.set_xlabel("Actual billing position (0 = top-billed)"); ax.set_ylabel("Predicted billing position")
fig.tight_layout(); fig.savefig("figures/Figure4_pred_vs_actual.png", dpi=200); plt.show()


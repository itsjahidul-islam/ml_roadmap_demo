# ml_roadmap_demo.py  - every cell from the video, in order
# --- r1 ---
import numpy as np, pandas as pd
a = np.array([1, 2, 3, 4])
print(a * 10)                                  # NumPy: math on a whole list at once
df = pd.DataFrame({"city": ["Dhaka", "Dhaka", "Sylhet"], "sales": [120, 80, 50]})
print(df.groupby("city")["sales"].sum())      # pandas: group and add up

# --- r2 ---
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
print("rows, features:", X.shape)
print("labels:", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})

# --- r3 ---
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
print("baseline accuracy:", round(base.score(X_te, y_te), 3))
print("model accuracy   :", round(model.score(X_te, y_te), 3))

# --- r4 ---
from sklearn.tree import DecisionTreeClassifier
for depth in (1, 3, 5, None):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_tr, y_tr)
    print(f"depth={str(depth):<5} train={tree.score(X_tr, y_tr):.3f}  test={tree.score(X_te, y_te):.3f}")

# --- r5 ---
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
print("5 folds:", scores.round(3))
print(f"mean = {scores.mean():.3f}  +/- {scores.std():.3f}")

# --- r6 ---
import torch, torch.nn as nn
torch.manual_seed(0)
Xt = torch.tensor(StandardScaler().fit_transform(X_tr), dtype=torch.float32); yt = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
net = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.01); loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(1, 61):
    opt.zero_grad(); loss = loss_fn(net(Xt), yt); loss.backward(); opt.step()
    if epoch in (1, 20, 40, 60): print(f"epoch {epoch:>2}  loss = {loss.item():.3f}")
sc = StandardScaler().fit(X_tr)
pred = (net(torch.tensor(sc.transform(X_te), dtype=torch.float32)) > 0).int().squeeze().numpy()
print("test accuracy:", round((pred == y_te).mean(), 3))

# --- x_leak ---
# extra example: data leakage on PURE NOISE. There is nothing to learn here.
from sklearn.feature_selection import SelectKBest, f_classif
rng = np.random.default_rng(0)
Xn = rng.normal(size=(100, 2000)); yn = rng.integers(0, 2, size=100)   # random features, random labels
Xpick = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)             # wrong: picks features using ALL labels
print("leaky  (select first, then CV):", round(cross_val_score(LogisticRegression(), Xpick, yn, cv=5).mean(), 3))
safe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("honest (select inside the CV) :", round(cross_val_score(safe, Xn, yn, cv=5).mean(), 3))

# --- x_shuffle ---
# extra example: shuffle the labels. An honest test should now give about 50 percent.
y_fake = np.random.default_rng(1).permutation(y)
s = cross_val_score(model, X, y_fake, cv=5)
print("accuracy with shuffled labels:", s.round(2), " mean", round(s.mean(), 2))

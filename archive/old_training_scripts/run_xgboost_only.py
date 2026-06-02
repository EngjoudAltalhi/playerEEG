import joblib
import numpy as np
import random
from data_loader import load_all_sessions


artifact = joblib.load("model_output_comparison/selected_model_focus.joblib")

model = artifact["model"]
threshold = artifact["threshold"]
feature_cols = artifact["feature_columns"]

df, _ = load_all_sessions(
    temporal_features=True,
    session_normalize=True,
    target_cols=["Focus"]
)

required_cols = feature_cols + ["Focus", "player_id"]
df = df.dropna(subset=required_cols).copy()


player_ids = sorted(df["player_id"].astype(str).unique())
selected_player = random.choice(player_ids)


df_player = df[df["player_id"].astype(str) == selected_player].copy()


X = df_player[feature_cols].to_numpy(dtype=float)
y_true = (df_player["Focus"].to_numpy(dtype=float) > threshold).astype(int)


y_pred = model.predict(X)


accuracy = (y_pred == y_true).mean()
focused_count = int((y_pred == 1).sum())
not_focused_count = int((y_pred == 0).sum())
focused_ratio = float(np.mean(y_pred))


if focused_ratio >= 0.60:
    final_status = "Focused"
elif focused_ratio >= 0.45:
    final_status = "Moderate"
else:
    final_status = "Not Focused"


print(f"Player ID: {selected_player}")
print(f"Samples: {len(df_player)}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Focused predictions: {focused_count}")
print(f"Not focused predictions: {not_focused_count}")
print(f"Focused ratio: {focused_ratio:.4f}")
print(f"Final Status: {final_status}")
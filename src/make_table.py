import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
rows = [
    ["Always \"no cancer\" (reference)", "0.719", "0", "0", "0", "0.500", "0.281"],
    ["Baseline: log. regression (color)", "0.849", "0.739", "0.711", "0.725", "0.894", "0.752"],
    ["Network: CNN (regularized)", "0.863", "0.760", "0.749", "0.754", "0.921", "0.830"],
]
fig, ax = plt.subplots(figsize=(9, 1.35))
ax.axis("off")
t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
             colWidths=[0.36] + [0.11] * 6)
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1, 1.6)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#bbbbbb")
    cell.set_linewidth(0.6)
    if c == 0:
        cell.set_text_props(ha="left")
        cell.PAD = 0.03
    if r == 0:
        cell.set_facecolor("#eeeeee")
        cell.set_text_props(weight="bold")
    if r == 3:
        cell.set_facecolor("#e8f1fb")
        cell.set_text_props(weight="bold")
fig.savefig("test_results_table.png", dpi=300, bbox_inches="tight", pad_inches=0.03)

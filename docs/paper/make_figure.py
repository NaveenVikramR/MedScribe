import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"Inter","font.size":8.5})
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_OK, C_BAD = "#257de0", "#f47230"
gates = ["LLM corrects directly","Legacy thresholds","Retuned thresholds","Phonetic baseline","Edit distance","Raw-span gate"]
data = {  # (auto-corrections, wrong)
 "Synthetic TEST (sealed)":      [(304,98),(225,44),(137,19),(37,8),(46,0),(102,4)],
 "Real ASR/OCR noise":           [(164,78),(108,34),(71,12),(29,9),(8,0),(38,2)],
 "PriMock57 real consultations": [(258,225),(93,76),(63,49),(16,10),(3,2),(10,4)],
}
fig, axes = plt.subplots(1,3, figsize=(7.2,2.75), sharey=True)
for ax,(title,rows) in zip(axes,data.items()):
    xmax = max(a for a,_ in rows)*1.32
    for i,(a,w) in enumerate(rows):
        y = len(rows)-1-i; c = a-w; h=0.62
        gap = xmax*0.004 if (c and w) else 0
        if c: ax.barh(y, c-gap, height=h, color=C_OK, left=0)
        if w: ax.barh(y, w, height=h, color=C_BAD, left=c+gap)
        ax.text(a+xmax*0.02, y, f"{w}/{a}", va="center", ha="left", color=TXT, fontsize=7.5,
                fontweight="bold" if gates[i]=="Raw-span gate" else "normal")
    ax.set_xlim(0,xmax); ax.set_title(title, fontsize=8.5, color=TXT, loc="left", fontweight="semibold")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=TXT2, length=0)
    ax.set_xlabel("auto-corrections", color=TXT2, fontsize=7.5)
axes[0].set_yticks(range(len(gates))); axes[0].set_yticklabels(gates[::-1], color=TXT)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C_OK,label="correct"),Patch(color=C_BAD,label="wrong")], loc="upper right",
           ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.995,1.02))
fig.text(0.01,0.995,"Labels: wrong / total auto-corrections (production backend). Panels have separate x-scales.",
         fontsize=7, color=TXT2, va="top")
fig.tight_layout(rect=(0,0,1,0.93), w_pad=1.2)
fig.savefig("docs/paper/fig_gates.png", dpi=300)

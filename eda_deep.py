# -*- coding: utf-8 -*-
"""
深度 EDA：分析訓練集資料分布
- 各欄位標籤分布
- 標籤共現矩陣（cross-tab）
- 文字長度分布
- 少數類別樣本範例
"""
# TRAIN_FILE = "vpesg_4k_train_1000.json"
import json
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, sys

TRAIN_FILE = "vpesg4k_train_1000.json"
if not os.path.exists(TRAIN_FILE):
    sys.exit(f"❌ 找不到 {TRAIN_FILE}，請把此腳本放在資料旁邊執行")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
# 文字長度（字元數）
df["text_len"] = df["data"].apply(len)

EVAL_FIELDS = {
    "promise_status":        ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                               "more_than_5_years", "N/A"],
    "evidence_status":       ["Yes", "No", "N/A"],
    "evidence_quality":      ["Clear", "Not Clear", "Misleading", "N/A"]
}
FIELD_WEIGHTS = {
    "promise_status": 0.20,
    "verification_timeline": 0.15,
    "evidence_status": 0.30,
    "evidence_quality": 0.35,
}

print("=" * 65)
print(f"資料集總筆數: {len(df)}")
print("=" * 65)

# ── 1. 各欄位標籤分布 ──────────────────────────────────────
print("\n【1】各欄位標籤分布")
for field, labels in EVAL_FIELDS.items():
    counts = Counter(df[field])
    total  = len(df)
    print(f"\n  {field}  (評分權重={FIELD_WEIGHTS[field]}):")
    print(f"  {'標籤':<30} {'筆數':>6}  {'佔比':>7}  {'不平衡比'}")
    max_cnt = max(counts.get(l, 0) for l in labels)
    for label in labels:
        cnt  = counts.get(label, 0)
        pct  = cnt / total * 100
        ratio = max_cnt / cnt if cnt > 0 else float('inf')
        flag = " ⚠️ 嚴重少數" if ratio > 10 else (" ⚡ 少數" if ratio > 3 else "")
        print(f"  {label:<30} {cnt:>6}  {pct:>6.1f}%  1:{ratio:.1f}{flag}")

# ── 2. 標籤共現矩陣 ──────────────────────────────────────
print("\n【2】標籤共現矩陣（promise_status × evidence_quality）")
ct = pd.crosstab(df["promise_status"], df["evidence_quality"])
print(ct.to_string())

print("\n  promise_status × evidence_status:")
ct2 = pd.crosstab(df["promise_status"], df["evidence_status"])
print(ct2.to_string())

print("\n  promise_status × verification_timeline:")
ct3 = pd.crosstab(df["promise_status"], df["verification_timeline"])
print(ct3.to_string())

# ── 3. 文字長度統計 ──────────────────────────────────────
print("\n【3】文字長度統計（字元數）")
print(f"  最短: {df['text_len'].min()}")
print(f"  最長: {df['text_len'].max()}")
print(f"  平均: {df['text_len'].mean():.0f}")
print(f"  中位: {df['text_len'].median():.0f}")
print(f"  >512字元: {(df['text_len'] > 512).sum()} 筆 ({(df['text_len'] > 512).mean()*100:.1f}%)")
print(f"  >1024字元: {(df['text_len'] > 1024).sum()} 筆 ({(df['text_len'] > 1024).mean()*100:.1f}%)")
print(f"  >2048字元: {(df['text_len'] > 2048).sum()} 筆 ({(df['text_len'] > 2048).mean()*100:.1f}%)")

# 各標籤的文字長度
print("\n  各 evidence_quality 標籤的平均文字長度:")
for label in EVAL_FIELDS["evidence_quality"]:
    sub = df[df["evidence_quality"] == label]["text_len"]
    if len(sub) > 0:
        print(f"    {label:<15}: n={len(sub):4d}, mean={sub.mean():.0f}, median={sub.median():.0f}, max={sub.max()}")

# ── 4. 少數類別樣本範例 ──────────────────────────────────
print("\n【4】少數類別樣本範例")
minority_cases = [
    ("evidence_quality", "Misleading"),
    ("evidence_quality", "Not Clear"),
    ("promise_status",   "No"),
    ("verification_timeline", "more_than_5_years"),
    ("evidence_status",  "No"),
]
for field, label in minority_cases:
    sub = df[df[field] == label]
    print(f"\n  [{field} = {label}]  共 {len(sub)} 筆")
    for _, row in sub.head(2).iterrows():
        text_preview = row["data"][:120].replace("\n", " ")
        print(f"    → {text_preview}...")
        print(f"       promise={row['promise_status']} | timeline={row['verification_timeline']} | es={row['evidence_status']} | eq={row['evidence_quality']}")

# ── 5. 組合標籤分布（找出稀有組合）──────────────────────
print("\n【5】最稀有的標籤組合（前 15）")
df["combo"] = (df["promise_status"] + " | " +
               df["verification_timeline"] + " | " +
               df["evidence_status"] + " | " +
               df["evidence_quality"])
combo_counts = Counter(df["combo"])
print(f"  共 {len(combo_counts)} 種組合")
print("\n  最稀有（≤3筆）:")
rare = [(k, v) for k, v in combo_counts.items() if v <= 3]
for combo, cnt in sorted(rare, key=lambda x: x[1])[:15]:
    print(f"    {cnt:3d} 筆  {combo}")

print("\n  最常見（前 10）:")
for combo, cnt in combo_counts.most_common(10):
    pct = cnt / len(df) * 100
    print(f"    {cnt:4d} 筆 ({pct:.1f}%)  {combo}")

# ── 6. 視覺化 ──────────────────────────────────────────
fig = plt.figure(figsize=(20, 22))
gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.35)

colors_map = {
    "promise_status":        sns.color_palette("Set2", 2),
    "verification_timeline": sns.color_palette("Set2", 5),
    "evidence_status":       sns.color_palette("Set2", 3),
    "evidence_quality":      sns.color_palette("Set2", 4),
}

# 4 個欄位的 bar chart
for idx, (field, labels) in enumerate(EVAL_FIELDS.items()):
    ax = fig.add_subplot(gs[idx, 0])
    counts = Counter(df[field])
    vals   = [counts.get(l, 0) for l in labels]
    total  = sum(vals)
    bars   = ax.bar(labels, vals, color=colors_map[field], edgecolor='white', linewidth=1.2)
    ax.set_title(f"{field}  (w={FIELD_WEIGHTS[field]})", fontsize=12, fontweight='bold')
    ax.set_ylabel("Count")
    ax.tick_params(axis='x', rotation=25)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{v}\n({v/total*100:.1f}%)", ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(True, axis='y', alpha=0.3)

# 文字長度分布
ax_len = fig.add_subplot(gs[0, 1])
ax_len.hist(df["text_len"], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax_len.axvline(512,  color='red',    linestyle='--', linewidth=1.5, label='512 (MAX_LEN)')
ax_len.axvline(1024, color='orange', linestyle='--', linewidth=1.5, label='1024')
ax_len.axvline(df["text_len"].median(), color='green', linestyle='-', linewidth=1.5,
               label=f'Median={df["text_len"].median():.0f}')
ax_len.set_title("Text Length Distribution (chars)", fontsize=12, fontweight='bold')
ax_len.set_xlabel("Characters")
ax_len.set_ylabel("Count")
ax_len.legend(fontsize=9)
ax_len.grid(True, alpha=0.3)

# evidence_quality × promise_status heatmap
ax_heat = fig.add_subplot(gs[1, 1])
ct_heat = pd.crosstab(df["evidence_quality"], df["promise_status"])
sns.heatmap(ct_heat, annot=True, fmt='d', cmap='YlOrRd', ax=ax_heat,
            linewidths=0.5, cbar_kws={'shrink': 0.8})
ax_heat.set_title("evidence_quality × promise_status", fontsize=12, fontweight='bold')

# evidence_quality 各類別文字長度 boxplot
ax_box = fig.add_subplot(gs[2, 1])
eq_labels = EVAL_FIELDS["evidence_quality"]
box_data  = [df[df["evidence_quality"] == l]["text_len"].values for l in eq_labels]
bp = ax_box.boxplot(box_data, labels=eq_labels, patch_artist=True,
                    medianprops=dict(color='red', linewidth=2))
for patch, color in zip(bp['boxes'], sns.color_palette("Set2", 4)):
    patch.set_facecolor(color)
ax_box.set_title("Text Length by evidence_quality", fontsize=12, fontweight='bold')
ax_box.set_ylabel("Characters")
ax_box.axhline(512, color='red', linestyle='--', linewidth=1.2, label='512 (MAX_LEN)')
ax_box.legend(fontsize=9)
ax_box.grid(True, axis='y', alpha=0.3)

# 組合標籤 top-15 bar
ax_combo = fig.add_subplot(gs[3, 1])
top15 = combo_counts.most_common(15)
labels_c = [c[:45] for c, _ in top15]
vals_c   = [v for _, v in top15]
bars_c   = ax_combo.barh(labels_c[::-1], vals_c[::-1],
                          color=sns.color_palette("husl", 15))
ax_combo.set_title("Top-15 Label Combinations", fontsize=12, fontweight='bold')
ax_combo.set_xlabel("Count")
for bar, v in zip(bars_c, vals_c[::-1]):
    ax_combo.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                  str(v), va='center', fontsize=8)
ax_combo.grid(True, axis='x', alpha=0.3)

# 稀有組合數量統計
ax_rare = fig.add_subplot(gs[3, 0])
thresholds = [1, 2, 3, 5, 10, 20]
rare_cnts  = [sum(1 for v in combo_counts.values() if v <= t) for t in thresholds]
ax_rare.bar([str(t) for t in thresholds], rare_cnts, color='salmon', edgecolor='white')
ax_rare.set_title("# Rare Combinations (≤ N samples)", fontsize=12, fontweight='bold')
ax_rare.set_xlabel("Threshold N")
ax_rare.set_ylabel("# Combinations")
for i, (bar, v) in enumerate(zip(ax_rare.patches, rare_cnts)):
    ax_rare.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(v), ha='center', fontsize=10)
ax_rare.grid(True, axis='y', alpha=0.3)

fig.suptitle("VeriPromiseESG 2026 — Deep EDA Report", fontsize=16, fontweight='bold', y=1.01)
plt.savefig("eda_deep.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ 視覺化已儲存至 eda_deep.png")
print("=" * 65)

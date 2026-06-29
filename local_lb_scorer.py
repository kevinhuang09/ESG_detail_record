# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026 — 一鍵本地 LB 模擬評分機器
=====================================================
使用方式：
  python local_lb_scorer.py

只需要兩個檔案（放在同一資料夾）：
  1. vpesg_4k_train_1000.json   ← 訓練集（有標籤）
  2. submission.csv             ← 你的提交檔

原理：
  - 用 train_test_split(random_state=42, test_size=0.2) 切出驗證集（與 v5/v8 完全相同）
  - 從 submission.csv 中撈出對應 ID 的預測
  - 用 v5 的 evaluate_hybrid 評分（與競賽 LB 最接近）
  - 輸出分數 + HTML 報告

注意：
  - submission.csv 是對「測試集」的預測，驗證集的 ID 不在裡面
  - 所以本腳本會從 prediction_origin.json（驗證集預測）讀取
  - 若找不到 prediction_origin.json，會提示你怎麼產生
"""

import json
import os
import sys
import csv
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from collections import Counter

# ============================================================
# 設定（與 v5/v8 完全一致）
# ============================================================
TRAIN_FILE       = "vpesg_4k_train_1000.json"
PRED_FILE        = "prediction_origin.json"   # v5/v8 跑完後產生的驗證集預測
SUBMISSION_FILE  = "submission.csv"           # 競賽提交檔（測試集用，僅供參考）
HTML_OUTPUT      = "local_lb_report.html"

EVAL_FIELDS = {
    "promise_status":        ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                               "more_than_5_years", "N/A"],
    "evidence_status":       ["Yes", "No", "N/A"],
    "evidence_quality":      ["Clear", "Not Clear", "Misleading", "N/A"]
}

FIELD_WEIGHTS = {
    "promise_status":        0.2,
    "verification_timeline": 0.15,
    "evidence_status":       0.3,
    "evidence_quality":      0.35
}

# ============================================================
# v5 評分函數（gt 也做 fallback，與競賽最接近）
# ============================================================
def evaluate_hybrid(gt_list, pred_list):
    assert len(gt_list) == len(pred_list), \
        f"筆數不符：gt={len(gt_list)}, pred={len(pred_list)}"

    results        = {}
    weighted_score = 0.0

    for field, labels in EVAL_FIELDS.items():
        fallback = labels[0]

        y_true = [
            v if v in labels else fallback
            for v in [item.get(field, "") for item in gt_list]
        ]
        y_pred = [
            v if v in labels else fallback
            for v in [item.get(field, "") for item in pred_list]
        ]

        macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro",  zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, labels=labels, average="micro",  zero_division=0)
        report   = classification_report(y_true, y_pred, labels=labels, zero_division=0)
        weight   = FIELD_WEIGHTS[field]
        weighted_score += macro_f1 * weight

        results[field] = {
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "report":   report,
            "weight":   weight,
            "y_true":   y_true,
            "y_pred":   y_pred,
        }

    results["final_weighted_score"] = weighted_score
    return results

# ============================================================
# 印出結果
# ============================================================
def print_results(results):
    print("\n" + "=" * 65)
    print("  VeriPromiseESG 2026 — 本地 LB 模擬評分（v5 評分邏輯）")
    print("=" * 65)
    print(f"\n{'欄位':<28} {'Macro F1':>10} {'Micro F1':>10} {'權重':>8} {'加權貢獻':>10}")
    print("-" * 65)
    for field in EVAL_FIELDS:
        r = results[field]
        contrib = r["macro_f1"] * r["weight"]
        print(f"  {field:<26} {r['macro_f1']:>10.4f} {r['micro_f1']:>10.4f} "
              f"{r['weight']:>8.2f} {contrib:>10.4f}")
    print("-" * 65)
    print(f"  {'最終加權分數（模擬 LB）':<26} {results['final_weighted_score']:>10.5f}")
    print("=" * 65)

    print("\n\n📋 各欄位詳細 Classification Report：")
    for field in EVAL_FIELDS:
        r = results[field]
        print(f"\n{'─' * 55}")
        print(f"  {field}  (Macro F1={r['macro_f1']:.4f}, 權重={r['weight']})")
        print(f"{'─' * 55}")
        print(r["report"])

    print("\n\n📊 預測 vs Ground Truth 標籤分佈：")
    for field, labels in EVAL_FIELDS.items():
        r      = results[field]
        gt_cnt = Counter(r["y_true"])
        pd_cnt = Counter(r["y_pred"])
        n      = len(r["y_true"])
        print(f"\n  {field}:")
        print(f"    {'標籤':<30} {'GT':>6} {'GT%':>6}  {'Pred':>6} {'Pred%':>6}")
        print(f"    {'-'*55}")
        for label in labels:
            gc = gt_cnt.get(label, 0)
            pc = pd_cnt.get(label, 0)
            print(f"    {label:<30} {gc:>6d} {gc/n*100:>5.1f}%  {pc:>6d} {pc/n*100:>5.1f}%")

# ============================================================
# 輸出 HTML 報告
# ============================================================
def save_html(results, n_val, pred_source, out_path):
    rows = ""
    for field in EVAL_FIELDS:
        r      = results[field]
        contrib = r["macro_f1"] * r["weight"]
        color  = "#d4edda" if r["macro_f1"] >= 0.7 else ("#fff3cd" if r["macro_f1"] >= 0.5 else "#f8d7da")
        rows  += f"""
        <tr style="background:{color}">
          <td><b>{field}</b></td>
          <td>{r['macro_f1']:.4f}</td>
          <td>{r['micro_f1']:.4f}</td>
          <td>{r['weight']}</td>
          <td>{contrib:.4f}</td>
        </tr>"""

    final       = results["final_weighted_score"]
    final_color = "#28a745" if final >= 0.7 else ("#ffc107" if final >= 0.5 else "#dc3545")

    detail = ""
    for field, labels in EVAL_FIELDS.items():
        r      = results[field]
        gt_cnt = Counter(r["y_true"])
        pd_cnt = Counter(r["y_pred"])
        n      = len(r["y_true"])
        dist   = ""
        for label in labels:
            gc = gt_cnt.get(label, 0)
            pc = pd_cnt.get(label, 0)
            dist += f"<tr><td>{label}</td><td>{gc} ({gc/n*100:.1f}%)</td><td>{pc} ({pc/n*100:.1f}%)</td></tr>"
        detail += f"""
        <h3>{field} <small style="color:#666">Macro F1={r['macro_f1']:.4f} | 權重={r['weight']}</small></h3>
        <table border="1" cellpadding="5" style="border-collapse:collapse;margin-bottom:8px;width:auto">
          <tr><th>標籤</th><th>GT 分佈</th><th>Pred 分佈</th></tr>{dist}
        </table>
        <pre style="background:#f8f9fa;padding:10px;border-radius:4px;font-size:13px">{r['report']}</pre><hr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
  <title>VeriPromiseESG 本地 LB 模擬報告</title>
  <style>
    body{{font-family:'Segoe UI',Arial,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;color:#333}}
    h1{{color:#2c3e50;border-bottom:3px solid #3498db;padding-bottom:10px}}
    h2{{color:#2980b9;margin-top:30px}}
    table{{border-collapse:collapse;width:100%;margin:15px 0}}
    th{{background:#3498db;color:white;padding:10px;text-align:left}}
    td{{padding:8px 10px;border:1px solid #ddd}}
    .score-box{{font-size:2.5em;font-weight:bold;color:{final_color};
                text-align:center;padding:20px;border:3px solid {final_color};
                border-radius:12px;margin:20px 0}}
    .info{{background:#e8f4fd;padding:12px 16px;border-radius:8px;margin:10px 0;font-size:14px}}
    pre{{font-family:monospace}}
  </style>
</head>
<body>
  <h1>🏆 VeriPromiseESG 2026 本地 LB 模擬報告</h1>
  <div class="info">
    📏 評分邏輯：v5（gt fallback 保護，與競賽 LB 最接近）<br>
    📂 預測來源：<code>{pred_source}</code><br>
    📊 驗證集筆數：{n_val} 筆（從 1000 筆訓練集以 random_state=42, test_size=0.2 切出）
  </div>

  <div class="score-box">模擬 LB 分數：{final:.5f}</div>

  <h2>📊 各欄位分數摘要</h2>
  <table>
    <tr><th>欄位</th><th>Macro F1</th><th>Micro F1</th><th>權重</th><th>加權貢獻</th></tr>
    {rows}
  </table>

  <h2>📋 各欄位詳細報告</h2>
  {detail}
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n✅ HTML 報告已儲存：{out_path}")

# ============================================================
# 主程式
# ============================================================
def main():
    print("=" * 65)
    print("  VeriPromiseESG 2026 — 本地 LB 模擬評分機器")
    print("=" * 65)

    # ── Step 1：確認訓練集存在，切出驗證集 GT ──────────────────
    if not os.path.exists(TRAIN_FILE):
        print(f"\n❌ 找不到訓練集：{TRAIN_FILE}")
        print("   請把 vpesg_4k_train_1000.json 放在同一資料夾")
        sys.exit(1)

    print(f"\n📂 載入訓練集：{TRAIN_FILE}")
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    _, val_data = train_test_split(all_data, test_size=0.2, random_state=42)
    print(f"   → 切出驗證集 {len(val_data)} 筆（random_state=42，與 v5/v8 相同）")

    # 建立 GT 的 id → item 對照表
    gt_by_id = {item["id"]: item for item in val_data}
    val_ids  = [item["id"] for item in val_data]

    # ── Step 2：讀取預測結果 ────────────────────────────────────
    pred_source = None
    pred_by_id  = {}

    # 優先讀 prediction_origin.json（v5/v8 跑完後的驗證集預測）
    if os.path.exists(PRED_FILE):
        print(f"\n📂 載入驗證集預測：{PRED_FILE}")
        with open(PRED_FILE, "r", encoding="utf-8") as f:
            pred_data = json.load(f)
        pred_by_id  = {item["id"]: item for item in pred_data}
        pred_source = PRED_FILE
        print(f"   → {len(pred_data)} 筆")

    # 若沒有 prediction_origin.json，嘗試從 submission.csv 撈（通常是測試集，會撈不到）
    elif os.path.exists(SUBMISSION_FILE):
        print(f"\n⚠️  找不到 {PRED_FILE}，嘗試從 {SUBMISSION_FILE} 撈驗證集 ID...")
        df = pd.read_csv(SUBMISSION_FILE, encoding="utf-8-sig")
        for _, row in df.iterrows():
            pred_by_id[str(row["id"])] = row.to_dict()
        pred_source = SUBMISSION_FILE
        print(f"   → submission.csv 共 {len(pred_by_id)} 筆")

    else:
        print(f"\n❌ 找不到預測檔案！")
        print(f"   需要以下其中一個檔案：")
        print(f"   1. {PRED_FILE}  ← 執行 v5/v8 後自動產生（推薦）")
        print(f"   2. {SUBMISSION_FILE}  ← 競賽提交檔（測試集，通常無法對齊驗證集 ID）")
        print(f"\n💡 解決方法：先執行 v5.py 或 v8.py，它會產生 prediction_origin.json")
        sys.exit(1)

    # ── Step 3：對齊 ID ─────────────────────────────────────────
    matched_gt   = []
    matched_pred = []
    missing_ids  = []

    for vid in val_ids:
        sid = str(vid)
        if sid in pred_by_id:
            matched_gt.append(gt_by_id[vid])
            matched_pred.append(pred_by_id[sid])
        else:
            missing_ids.append(vid)

    print(f"\n🔗 ID 對齊結果：")
    print(f"   驗證集 GT  : {len(val_ids)} 筆")
    print(f"   成功對齊   : {len(matched_gt)} 筆")
    if missing_ids:
        print(f"   ⚠️  找不到預測的 ID：{len(missing_ids)} 筆")
        print(f"      前 5 個：{missing_ids[:5]}")
        if len(missing_ids) == len(val_ids):
            print(f"\n❌ 所有驗證集 ID 都找不到對應預測！")
            print(f"   submission.csv 是測試集的預測，ID 與驗證集不同。")
            print(f"   請改用 prediction_origin.json（執行 v5.py 或 v8.py 後產生）")
            sys.exit(1)

    if len(matched_gt) == 0:
        print("\n❌ 沒有任何可評分的資料，請確認預測檔案的 ID 格式。")
        sys.exit(1)

    print(f"\n✅ 開始評分（{len(matched_gt)} 筆）...")

    # ── Step 4：評分 ────────────────────────────────────────────
    results = evaluate_hybrid(matched_gt, matched_pred)

    # ── Step 5：輸出結果 ────────────────────────────────────────
    print_results(results)
    save_html(results, len(matched_gt), pred_source, HTML_OUTPUT)

    print(f"\n🎯 最終模擬 LB 分數：{results['final_weighted_score']:.5f}")
    print(f"   （基於驗證集 {len(matched_gt)} 筆，random_state=42）")

    return results["final_weighted_score"]


if __name__ == "__main__":
    main()
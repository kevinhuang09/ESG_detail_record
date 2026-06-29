# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026 — 本地評分機器（CSV 版）
基於 v5 的 evaluate_hybrid 評分邏輯（含 gt fallback 保護）

使用方式：
  python vpesg_local_scorer.py --gt ground_truth.csv --pred prediction.csv

CSV 格式要求：
  - 必須包含欄位：promise_status, verification_timeline, evidence_status, evidence_quality
  - 可以有其他欄位（id, data 等），會自動忽略
  - 支援 UTF-8 / UTF-8-BOM 編碼
  - 也支援 JSON 格式（.json 副檔名）

輸出：
  - 各欄位 Macro F1 / Micro F1
  - 加權總分（與競賽 LB 計算方式相同）
  - 各欄位 Classification Report
  - 可選：輸出 HTML 報告
"""

import argparse
import json
import os
import sys
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from collections import Counter

# ============================================================
# 競賽設定（與 v5 完全一致）
# ============================================================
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
# 讀取檔案（支援 CSV / JSON）
# ============================================================
def load_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    elif ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(path, encoding="utf-8-sig", sep=sep)
    else:
        raise ValueError(f"不支援的檔案格式：{ext}（請使用 .csv / .tsv / .json）")
    return df


def validate_columns(df: pd.DataFrame, path: str):
    missing = [f for f in EVAL_FIELDS if f not in df.columns]
    if missing:
        raise ValueError(
            f"❌ 檔案 {path} 缺少必要欄位：{missing}\n"
            f"   現有欄位：{list(df.columns)}"
        )


# ============================================================
# 核心評分函數（v5 版本：gt 也做 fallback 保護）
# ============================================================
def evaluate_hybrid(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict:
    """
    v5 版本的 evaluate_hybrid：
    - gt 的不合法標籤 → fallback 到該欄位第一個合法標籤
    - pred 的不合法標籤 → 同樣 fallback（避免 sklearn 報錯）
    """
    assert len(gt_df) == len(pred_df), \
        f"筆數不符：gt={len(gt_df)}, pred={len(pred_df)}"

    results        = {}
    weighted_score = 0.0

    for field, labels in EVAL_FIELDS.items():
        fallback = labels[0]

        # v5 邏輯：gt 也做 fallback
        y_true = [
            v if v in labels else fallback
            for v in gt_df[field].fillna("").astype(str).tolist()
        ]
        y_pred = [
            v if v in labels else fallback
            for v in pred_df[field].fillna("").astype(str).tolist()
        ]

        macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro",  zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, labels=labels, average="micro",  zero_division=0)
        report   = classification_report(y_true, y_pred, labels=labels, zero_division=0)
        weight   = FIELD_WEIGHTS.get(field, 0)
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
def print_results(results: dict):
    print("\n" + "=" * 65)
    print("  VeriPromiseESG 2026 — 本地評分結果（v5 評分邏輯）")
    print("=" * 65)

    print(f"\n{'欄位':<28} {'Macro F1':>10} {'Micro F1':>10} {'權重':>8} {'加權貢獻':>10}")
    print("-" * 65)

    for field, labels in EVAL_FIELDS.items():
        r = results[field]
        contrib = r["macro_f1"] * r["weight"]
        print(f"  {field:<26} {r['macro_f1']:>10.4f} {r['micro_f1']:>10.4f} "
              f"{r['weight']:>8.2f} {contrib:>10.4f}")

    print("-" * 65)
    print(f"  {'最終加權分數':<26} {results['final_weighted_score']:>10.5f}")
    print("=" * 65)

    print("\n\n📋 各欄位詳細 Classification Report：")
    for field in EVAL_FIELDS:
        r = results[field]
        print(f"\n{'─' * 55}")
        print(f"  {field}  (Macro F1={r['macro_f1']:.4f}, 權重={r['weight']})")
        print(f"{'─' * 55}")
        print(r["report"])

    # 標籤分佈比較
    print("\n\n📊 預測 vs Ground Truth 標籤分佈比較：")
    for field, labels in EVAL_FIELDS.items():
        r = results[field]
        gt_cnt   = Counter(r["y_true"])
        pred_cnt = Counter(r["y_pred"])
        print(f"\n  {field}:")
        print(f"    {'標籤':<30} {'GT 數量':>8} {'GT %':>7} {'Pred 數量':>10} {'Pred %':>8}")
        print(f"    {'-'*60}")
        n = len(r["y_true"])
        for label in labels:
            gc = gt_cnt.get(label, 0)
            pc = pred_cnt.get(label, 0)
            print(f"    {label:<30} {gc:>8d} {gc/n*100:>6.1f}% {pc:>10d} {pc/n*100:>7.1f}%")


# ============================================================
# 輸出 HTML 報告（可選）
# ============================================================
def save_html_report(results: dict, gt_path: str, pred_path: str, out_path: str):
    rows = ""
    for field, labels in EVAL_FIELDS.items():
        r = results[field]
        contrib = r["macro_f1"] * r["weight"]
        color = "#d4edda" if r["macro_f1"] >= 0.7 else ("#fff3cd" if r["macro_f1"] >= 0.5 else "#f8d7da")
        rows += f"""
        <tr style="background:{color}">
          <td><b>{field}</b></td>
          <td>{r['macro_f1']:.4f}</td>
          <td>{r['micro_f1']:.4f}</td>
          <td>{r['weight']}</td>
          <td>{contrib:.4f}</td>
        </tr>"""

    final = results["final_weighted_score"]
    final_color = "#28a745" if final >= 0.7 else ("#ffc107" if final >= 0.5 else "#dc3545")

    detail_sections = ""
    for field, labels in EVAL_FIELDS.items():
        r = results[field]
        gt_cnt   = Counter(r["y_true"])
        pred_cnt = Counter(r["y_pred"])
        n = len(r["y_true"])
        dist_rows = ""
        for label in labels:
            gc = gt_cnt.get(label, 0)
            pc = pred_cnt.get(label, 0)
            dist_rows += f"<tr><td>{label}</td><td>{gc} ({gc/n*100:.1f}%)</td><td>{pc} ({pc/n*100:.1f}%)</td></tr>"

        report_html = r["report"].replace("\n", "<br>").replace(" ", "&nbsp;")
        detail_sections += f"""
        <h3>{field} &nbsp;<small style="color:#666">Macro F1={r['macro_f1']:.4f} | 權重={r['weight']}</small></h3>
        <table border="1" cellpadding="5" style="border-collapse:collapse;margin-bottom:8px">
          <tr><th>標籤</th><th>GT 分佈</th><th>Pred 分佈</th></tr>
          {dist_rows}
        </table>
        <pre style="background:#f8f9fa;padding:10px;border-radius:4px;font-size:13px">{r['report']}</pre>
        <hr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
  <title>VeriPromiseESG 2026 本地評分報告</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 960px; margin: 40px auto; padding: 0 20px; color: #333; }}
    h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
    h2 {{ color: #2980b9; margin-top: 30px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
    th {{ background: #3498db; color: white; padding: 10px; text-align: left; }}
    td {{ padding: 8px 10px; border: 1px solid #ddd; }}
    .score-box {{ font-size: 2.5em; font-weight: bold; color: {final_color};
                  text-align: center; padding: 20px; border: 3px solid {final_color};
                  border-radius: 12px; margin: 20px 0; }}
    pre {{ font-family: monospace; }}
  </style>
</head>
<body>
  <h1>🏆 VeriPromiseESG 2026 本地評分報告</h1>
  <p>📂 Ground Truth：<code>{gt_path}</code><br>
     📂 Prediction：<code>{pred_path}</code><br>
     📏 評分邏輯：v5（gt fallback 保護）</p>

  <div class="score-box">最終加權分數：{final:.5f}</div>

  <h2>📊 各欄位分數摘要</h2>
  <table>
    <tr><th>欄位</th><th>Macro F1</th><th>Micro F1</th><th>權重</th><th>加權貢獻</th></tr>
    {rows}
  </table>

  <h2>📋 各欄位詳細報告</h2>
  {detail_sections}
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n✅ HTML 報告已儲存：{out_path}")


# ============================================================
# 主程式
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="VeriPromiseESG 2026 本地評分機器（v5 評分邏輯，支援 CSV/JSON）"
    )
    parser.add_argument("--gt",   required=True,  help="Ground Truth 檔案路徑（.csv / .json）")
    parser.add_argument("--pred", required=True,  help="預測結果檔案路徑（.csv / .json）")
    parser.add_argument("--html", default=None,   help="輸出 HTML 報告路徑（可選，例如 report.html）")
    parser.add_argument("--id",   default=None,   help="用來對齊的 ID 欄位名稱（可選，例如 id）")
    args = parser.parse_args()

    # 讀取檔案
    print(f"\n📂 載入 Ground Truth：{args.gt}")
    gt_df = load_file(args.gt)
    print(f"   → {len(gt_df)} 筆，欄位：{list(gt_df.columns)}")

    print(f"📂 載入 Prediction：{args.pred}")
    pred_df = load_file(args.pred)
    print(f"   → {len(pred_df)} 筆，欄位：{list(pred_df.columns)}")

    # 驗證欄位
    validate_columns(gt_df,   args.gt)
    validate_columns(pred_df, args.pred)

    # 若有指定 ID 欄位，依 ID 對齊
    if args.id:
        if args.id not in gt_df.columns or args.id not in pred_df.columns:
            print(f"⚠️  找不到 ID 欄位 '{args.id}'，改用順序對齊")
        else:
            pred_df = pred_df.set_index(args.id).reindex(gt_df[args.id].values).reset_index()
            print(f"✅ 已依 '{args.id}' 欄位對齊兩個檔案")

    # 筆數檢查
    if len(gt_df) != len(pred_df):
        print(f"⚠️  筆數不符（gt={len(gt_df)}, pred={len(pred_df)}），取較小值進行評分")
        n = min(len(gt_df), len(pred_df))
        gt_df   = gt_df.iloc[:n].reset_index(drop=True)
        pred_df = pred_df.iloc[:n].reset_index(drop=True)

    # 評分
    results = evaluate_hybrid(gt_df, pred_df)

    # 印出結果
    print_results(results)

    # 輸出 HTML（可選）
    if args.html:
        save_html_report(results, args.gt, args.pred, args.html)

    return results["final_weighted_score"]


if __name__ == "__main__":
    score = main()
    sys.exit(0)

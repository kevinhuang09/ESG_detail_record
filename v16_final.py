import os
# [v12-fix] 關閉 HuggingFace Hub 的 Discussions API 呼叫（避免 403 Forbidden）
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]     = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"]     = "1"
os.environ["TOKENIZERS_PARALLELISM"]             = "false"

# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026 ESG Promise Verification Competition
v16：修復 DeBERTa-v2-710M NaN Loss 問題

核心改動：
  [v14-1] 換大模型：hfl/chinese-roberta-wwm-ext-large（1024 dim, 24 layers）
          原本：hfl/chinese-roberta-wwm-ext（768 dim, 12 layers）
          預期提升：+0.03~0.08（更強的語意理解能力）
          LR 從 2e-5 → 1e-5（large 模型用更小 LR）

  [v14-2] 各欄位 per-field class weight 控制（根據歷史最佳版本）：
          evidence_quality      → v6 最佳：關閉 class weight（純 CE）
          evidence_status       → v8 最佳：啟用 class weight
          promise_status        → v5 最佳：關閉 class weight（純 CE）
          verification_timeline → v12 最佳：啟用 class weight

  [v14-3] BATCH_SIZE 從 4 → 2 + GRAD_ACCUM = 2
          large 模型顯存需求更大，梯度累積維持等效 batch=4

  繼承自 v13：移除 post-process + within_2_years 資料增強 + tokenizer fallback
"""

import matplotlib
matplotlib.use("Agg")

print("套件載入中...")

import json
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import DebertaV2Tokenizer, DebertaV2Model, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import random
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print('套件載入完成！')
print(f'PyTorch 版本: {torch.__version__}')
print(f'CUDA 可用: {torch.cuda.is_available()}')

# ============================================================
# Step 1: 確認本機檔案存在
# ============================================================
TRAIN_FILE = "vpesg4k_train_1000.json"
TEST_FILE  = "vpesg4k_test_2000.json"

for path in [TRAIN_FILE, TEST_FILE]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n❌ 找不到檔案：{path}\n"
            f"   請確認該檔案與本程式放在同一資料夾下。\n"
            f"   目前工作目錄：{os.getcwd()}"
        )
    print(f"✅ 找到檔案：{path}")

# ============================================================
# Step 2: 超參數設定
# ============================================================
MODEL_NAME   = "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"  # [v15-1] 最強中文 encoder（710M, DeBERTa-v2-XLarge）
# MODEL_NAME = "hfl/chinese-roberta-wwm-ext-large"     # fallback: roberta large
# [v15 備用模型（若主模型 403，取消下方其中一行的註解）：
# MODEL_NAME = "hfl/chinese-macbert-base"
# MODEL_NAME = "hfl/chinese-bert-wwm-ext"
# MODEL_NAME = "bert-base-chinese"
MAX_LEN      = 512
BATCH_SIZE   = 1            # [v15-3] 710M 模型顯存需求極大，從 2 → 1
GRAD_ACCUM   = 4            # [v15-3] 梯度累積，等效 batch = BATCH_SIZE * GRAD_ACCUM = 4
EPOCHS       = 15
LR           = 5e-6         # [v16-3] 710M 模型更保守 LR（1e-5 → 5e-6），避免 NaN
DROPOUT_P    = 0.1
MEAN_POOLING = True
WARMUP_RATIO = 0.15          # [v16-4] 更長 warmup（0.1 → 0.15）
LABEL_SMOOTH = 0.1

# [v14-2] 各欄位是否啟用 class weight（根據歷史最佳版本）
USE_CLASS_WEIGHT = {
    "evidence_quality":      False,   # v6 最佳：純 CE，無 class weight
    "evidence_status":       True,    # v8 最佳：啟用 class weight
    "promise_status":        False,   # v5 最佳：純 CE，無 class weight
    "verification_timeline": True,    # v12 最佳：啟用 class weight
}

# [v8-1] Bagging 設定
N_BAGS       = 5           # 訓練幾個 bag（建議 3~5，越多越穩但越慢）
BAG_RATIO    = 1.0         # 每個 bag 抽取訓練集的比例（bootstrap with replacement）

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

EMPTY_FALLBACK = {
    "promise_status":        "No",
    "verification_timeline": "N/A",
    "evidence_status":       "N/A",
    "evidence_quality":      "N/A",
}

label2id = {field: {label: i for i, label in enumerate(labels)}
            for field, labels in EVAL_FIELDS.items()}
id2label = {field: {i: label for i, label in enumerate(labels)}
            for field, labels in EVAL_FIELDS.items()}
num_labels = {field: len(labels) for field, labels in EVAL_FIELDS.items()}

print('\n超參數設定完成！')
print(f'  MODEL_NAME   : {MODEL_NAME}')
print(f'  MAX_LEN      : {MAX_LEN}')
print(f'  BATCH_SIZE   : {BATCH_SIZE}')
print(f'  EPOCHS       : {EPOCHS}')
print(f'  LR           : {LR}')
print(f'  DROPOUT_P    : {DROPOUT_P}')
print(f'  MEAN_POOLING : {MEAN_POOLING}')
print(f'  LABEL_SMOOTH : {LABEL_SMOOTH}')
print(f'  N_BAGS       : {N_BAGS}')
print(f'  BAG_RATIO    : {BAG_RATIO}')

# ============================================================
# Step 3: 載入訓練資料（80/20 split）
# ============================================================
with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    all_data = json.load(f)

# 資料清洗：空字串 → 語意正確標籤
print("\n🔍 資料清洗（空字串 → 語意正確標籤）...")
dirty_count = 0
for item in all_data:
    for field, fallback in EMPTY_FALLBACK.items():
        val = item.get(field, "")
        if val not in label2id[field]:
            item[field] = fallback
            dirty_count += 1

if dirty_count == 0:
    print("  ✅ 所有標籤均合法，無需清洗")
else:
    print(f"  ✅ 已修正 {dirty_count} 個空值標籤（空字串 → N/A / No）")

train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)

print(f"\n訓練資料載入成功！共 {len(all_data)} 筆")
print(f"   訓練集: {len(train_data)} 筆")
print(f"   驗證集: {len(val_data)} 筆")

# ============================================================
# [v12-2] 資料增強：Misleading & within_2_years
# ============================================================

def _aug_char_swap(text, n=3, seed=0):
    """隨機交換相鄰字元"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        if len(chars) < 4:
            break
        i = rng.randint(1, len(chars) - 2)
        chars[i], chars[i+1] = chars[i+1], chars[i]
    return "".join(chars)

def _aug_insert_noise(text, noise="，。、；：", n=2, seed=0):
    """在隨機位置插入標點（不改語意）"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        pos = rng.randint(1, max(1, len(chars) - 1))
        chars.insert(pos, rng.choice(noise))
    return "".join(chars)

def _aug_delete_char(text, n=2, seed=0):
    """隨機刪除非關鍵字元"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        if len(chars) < 10:
            break
        i = rng.randint(1, len(chars) - 2)
        chars.pop(i)
    return "".join(chars)

def _aug_repeat_sent(text, seed=0):
    """重複第一句，強化語意信號"""
    rng = random.Random(seed)
    sents = [s.strip() for s in re.split(r'[。！？\n]', text) if s.strip()]
    if sents:
        return text + "。" + rng.choice(sents[:min(2, len(sents))])
    return text

def _aug_synonym(text, seed=0):
    """ESG 領域同義詞替換"""
    syns = {
        "承諾": ["保證", "宣示", "表示"],
        "目標": ["指標", "目的", "方向"],
        "完成": ["達成", "實現", "落實"],
        "減排": ["降低排放", "減少碳排", "碳減量"],
        "碳中和": ["淨零排放", "碳平衡", "零碳"],
        "再生能源": ["綠能", "可再生能源", "清潔能源"],
        "進度": ["進展", "成效", "執行狀況"],
        "預計": ["計畫", "預期", "規劃"],
        "報告": ["揭露", "說明", "呈現"],
        "數據": ["數字", "資料", "指標"],
        "聲稱": ["宣稱", "表示", "指出"],
        "誤導": ["不實", "偏差", "失真"],
    }
    rng = random.Random(seed)
    result = text
    for orig, alts in syns.items():
        if orig in result:
            result = result.replace(orig, rng.choice(alts), 1)
    return result


def augment_minority(train_data):
    """
    [v13-2] 保守資料增強：只對 within_2_years 做增強。
    Misleading 只有 1 筆，v12 增強 30 筆引入過多噪音（evidence_quality ↓0.0192），故不動。
    within_2_years 有 13 筆，增強 5 種 × 每筆 = ~65 筆（擴增 5x）。
    增強樣本只加入訓練集，驗證集完全不動。
    """
    augmented = []
    within2_items    = [d for d in train_data if d["verification_timeline"] == "within_2_years"]
    misleading_items = [d for d in train_data if d["evidence_quality"] == "Misleading"]

    print(f"\n[v13-2] 資料增強前：within_2_years={len(within2_items)} 筆, Misleading={len(misleading_items)} 筆（不增強）")

    # within_2_years：5 種增強 × 每筆（各用不同 seed）
    aug_fns_w = [_aug_char_swap, _aug_insert_noise, _aug_delete_char,
                 _aug_repeat_sent, _aug_synonym]
    for item in within2_items:
        for seed, fn in enumerate(aug_fns_w):
            new_item = dict(item)
            new_item["data"] = fn(item["data"], seed=seed)
            augmented.append(new_item)

    result = train_data + augmented
    print(f"[v13-2] 新增 {len(augmented)} 筆增強樣本（within_2_years），訓練集共 {len(result)} 筆")
    return result
# [v12-2] 對訓練集做資料增強（驗證集不動）
train_data = augment_minority(train_data)




def safe_class_weight(labels, y_ids):
    """
    安全版 compute_class_weight：
    若某個 class 在 y_ids 中完全沒出現（bootstrap 可能發生），
    該 class 的 weight 補 1.0，避免 ValueError。
    """
    present_classes = list(set(y_ids))
    all_classes     = list(range(len(labels)))

    # 只對有出現的 class 計算 balanced weight
    w_present = compute_class_weight(
        class_weight='balanced',
        classes=np.array(sorted(present_classes)),
        y=np.array(y_ids)
    )

    # 建立完整 weight 陣列，缺失 class 補 1.0
    weights = np.ones(len(labels), dtype=np.float64)
    for cls, w in zip(sorted(present_classes), w_present):
        weights[cls] = w

    return np.clip(weights, 1.0, 10.0)

# ============================================================
# [v7-1] 計算 Class Weights（針對訓練集）
# ============================================================
print("\n📊 計算各欄位 Class Weights...")
class_weights_dict = {}

for field, labels in EVAL_FIELDS.items():
    y_train = [item[field] for item in train_data]
    y_ids   = [label2id[field][y] for y in y_train]
    classes = list(range(len(labels)))

    weights = safe_class_weight(labels, y_ids)
    class_weights_dict[field] = torch.tensor(weights, dtype=torch.float)

    print(f"\n  {field}:")
    for i, (label, w) in enumerate(zip(labels, weights)):
        count = y_train.count(label)
        print(f"    [{i}] {label:30s}: count={count:4d}, weight={w:.3f}")

# ============================================================
# [v8-2] Stratified Bootstrap Sampling
# ============================================================
def stratified_bootstrap(data, n_samples, random_state=None):
    """
    Stratified bootstrap：
    - 以 promise_status（主要欄位）為 stratify key
    - 在每個 stratum 內做 bootstrap（有放回抽樣）
    - 確保少數類別（No）在每個 bag 都有足夠樣本
    """
    rng = np.random.RandomState(random_state)

    # 依 promise_status 分組
    strata = {}
    for i, item in enumerate(data):
        key = item["promise_status"]
        strata.setdefault(key, []).append(i)

    # 計算每個 stratum 應抽取的數量（按比例）
    total = len(data)
    sampled_indices = []
    for key, indices in strata.items():
        n_stratum = max(1, round(n_samples * len(indices) / total))
        # bootstrap：有放回抽樣
        sampled = rng.choice(indices, size=n_stratum, replace=True).tolist()
        sampled_indices.extend(sampled)

    # 若總數不足，補充隨機抽樣
    while len(sampled_indices) < n_samples:
        sampled_indices.append(rng.randint(0, total))

    # 截斷到 n_samples
    rng.shuffle(sampled_indices)
    sampled_indices = sampled_indices[:n_samples]

    return [data[i] for i in sampled_indices]


# ============================================================
# Step 4: EDA
# ============================================================
train_df = pd.DataFrame(train_data)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Training data label distribution", fontsize=16, fontweight='bold')

for idx, (field, labels) in enumerate(EVAL_FIELDS.items()):
    ax = axes[idx // 2][idx % 2]
    counts = Counter(train_df[field])
    ordered_counts = {label: counts.get(label, 0) for label in labels}
    bars = ax.bar(ordered_counts.keys(), ordered_counts.values(),
                  color=sns.color_palette("husl", len(labels)))
    ax.set_title(f"{field}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Label")
    ax.set_ylabel("Number")
    ax.tick_params(axis='x', rotation=30)
    for bar, (label, count) in zip(bars, ordered_counts.items()):
        total_cnt = sum(ordered_counts.values())
        pct = count / total_cnt * 100
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("label_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nEDA 完成，label_distribution.png 已儲存")

# ============================================================
# Step 5: Tokenizer & Dataset
# ============================================================
# [v12-fix] 自動 fallback：主模型失敗時依序嘗試備用模型
_FALLBACK_MODELS = [
    "hfl/chinese-roberta-wwm-ext-large",   # [v15] DeBERTa 失敗時 fallback
    "hfl/chinese-roberta-wwm-ext",
    "hfl/chinese-macbert-base",
    "bert-base-chinese",
]

def _load_tokenizer_with_fallback(model_name, fallbacks):
    for name in [model_name] + fallbacks:
        try:
            # [v15-2] DeBERTa-v2 用 DebertaV2Tokenizer；BERT 系列 fallback 用 BertTokenizer
            try:
                tok = DebertaV2Tokenizer.from_pretrained(name)
            except Exception:
                from transformers import BertTokenizer
                tok = BertTokenizer.from_pretrained(name)
            print(f"\n✅ tokenizer 載入成功：{name}")
            return tok, name
        except Exception as e:
            print(f"  ⚠️  {name} 失敗：{e}，嘗試備用...")
    raise RuntimeError("❌ 所有模型均載入失敗，請檢查網路或手動下載")

tokenizer, MODEL_NAME = _load_tokenizer_with_fallback(MODEL_NAME, _FALLBACK_MODELS)


class ESGDataset(Dataset):
    def __init__(self, data, tokenizer, label2id):
        self.data      = data
        self.tokenizer = tokenizer
        self.label2id  = label2id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        text   = sample['data']

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LEN,
            padding='max_length',
            return_tensors='pt'
        )

        input_ids      = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        # [v15-2] DeBERTa-v2 不使用 token_type_ids，移除

        labels = {}
        for field, mapping in self.label2id.items():
            labels[field] = torch.tensor(mapping[sample[field]], dtype=torch.long)

        return {
            'input_ids':      input_ids,
            'attention_mask': attention_mask,
            'labels':         labels
        }


class ESGTestDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data      = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        text   = sample['data']

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LEN,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'input_ids':      encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            # [v15-2] DeBERTa-v2 不使用 token_type_ids，移除
        }


def collate_fn(batch):
    return {
        'input_ids':      torch.stack([item['input_ids']      for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        # [v15-2] DeBERTa-v2 不使用 token_type_ids，移除
        'labels': {
            field: torch.stack([item['labels'][field] for item in batch])
            for field in EVAL_FIELDS
        }
    }


def collate_fn_test(batch):
    return {
        'input_ids':      torch.stack([item['input_ids']      for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        # [v15-2] DeBERTa-v2 不使用 token_type_ids，移除
    }


# 驗證集 DataLoader（固定，所有 bag 共用）
val_dataset = ESGDataset(val_data, tokenizer, label2id)
val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                         shuffle=False, collate_fn=collate_fn)

print(f"\n驗證集 DataLoader 建立完成！Batch 數: {len(val_loader)}")

# ============================================================
# Step 6: 模型架構
# ============================================================

class MultiTaskDeBERTa(nn.Module):
    """
    [v15-2] 換用 DebertaV2Model（IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese）
    - hidden_size = 1536（DeBERTa-v2-XLarge）
    - 不使用 token_type_ids（DeBERTa-v2 架構不支援）
    - Mean Pooling：對所有非 padding token 的 hidden state 取平均
    """
    def __init__(self, num_labels_dict, dropout_p=DROPOUT_P, mean_pooling=MEAN_POOLING):
        super().__init__()
        self.mean_pooling = mean_pooling

        self.deberta  = DebertaV2Model.from_pretrained(MODEL_NAME)
        hidden_size   = self.deberta.config.hidden_size  # 1536 for XLarge

        self.dropout = nn.Dropout(dropout_p)

        self.classifiers = nn.ModuleDict({
            field: nn.Linear(hidden_size, n)
            for field, n in num_labels_dict.items()
        })

    def forward(self, input_ids, attention_mask):
        # [v15-2] DeBERTa-v2 不傳 token_type_ids
        outputs = self.deberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if self.mean_pooling:
            token_embeddings = outputs.last_hidden_state
            mask_expanded    = attention_mask.unsqueeze(-1).float()
            sum_embeddings   = (token_embeddings * mask_expanded).sum(dim=1)
            sum_mask         = mask_expanded.sum(dim=1).clamp(min=1e-6)  # [v16-5] NaN guard
            pooled = sum_embeddings / sum_mask
        else:
            # DeBERTa-v2 沒有 pooler_output，用 CLS token
            pooled = outputs.last_hidden_state[:, 0, :]

        pooled = self.dropout(pooled)

        return {
            field: clf(pooled)
            for field, clf in self.classifiers.items()
        }


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'\n使用裝置: {device}')

# ============================================================
# Step 7: 訓練與推論函數
# ============================================================

def build_criterions(class_weights_device):
    """
    [v14-2] 各欄位 per-field class weight 控制：
      - USE_CLASS_WEIGHT[field]=True  → 帶 class weight + label smooth（v8 配置）
      - USE_CLASS_WEIGHT[field]=False → 純 CrossEntropyLoss（v5/v6 配置）
    """
    criterions = {}
    for field in EVAL_FIELDS:
        if USE_CLASS_WEIGHT[field]:
            criterions[field] = nn.CrossEntropyLoss(
                weight=class_weights_device[field],
                label_smoothing=LABEL_SMOOTH
            )
        else:
            criterions[field] = nn.CrossEntropyLoss()   # 純 CE，無 class weight
    return criterions


def train_one_epoch(model, dataloader, optimizer, scheduler, criterions, device):
    """
    [v16-6] 加入 NaN 偵測與 skip：
      - loss 為 NaN/Inf 時跳過該 step，不更新梯度
      - 梯度累積（GRAD_ACCUM），等效 batch_size = BATCH_SIZE * GRAD_ACCUM
    """
    model.train()
    total_loss  = 0.0
    valid_steps = 0
    nan_steps   = 0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids, attention_mask)

        loss = sum(
            criterions[field](logits[field], batch["labels"][field].to(device))
            for field in EVAL_FIELDS
        )

        # [v16-6] NaN/Inf 偵測：跳過問題 step
        if torch.isnan(loss) or torch.isinf(loss):
            nan_steps += 1
            optimizer.zero_grad()
            if (step + 1) % 50 == 0:
                print(f"  Step {step+1}/{len(dataloader)}, Loss: NaN (skipped, total={nan_steps})")
            continue

        # 梯度累積
        loss = loss / GRAD_ACCUM
        loss.backward()

        if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        real_loss    = loss.item() * GRAD_ACCUM
        total_loss  += real_loss
        valid_steps += 1

        if (step + 1) % 50 == 0:
            print(f"  Step {step+1}/{len(dataloader)}, Loss: {real_loss:.4f}")

    if nan_steps > 0:
        print(f"  ⚠️  本 Epoch 共 {nan_steps} 個 NaN step 被跳過")

    return total_loss / max(valid_steps, 1)


def predict_raw(model, dataloader, device):
    """回傳 logits tensor dict"""
    model.eval()
    all_logits = {field: [] for field in EVAL_FIELDS}

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            # [v15-2] DeBERTa-v2 不使用 token_type_ids
            logits = model(input_ids, attention_mask)

            for field in EVAL_FIELDS:
                all_logits[field].append(logits[field].cpu())

    return {field: torch.cat(v, dim=0) for field, v in all_logits.items()}


def postprocess(logits_dict, id2label):
    """
    [v12-1] Post-process：純 argmax，不強制覆蓋任何欄位。
    EDA 顯示 promise=No 時 evidence_quality=Clear 有 186 筆，
    強制 N/A 反而製造錯誤，故移除。
    """
    n = logits_dict["promise_status"].shape[0]
    predictions = []

    for i in range(n):
        pred = {
            field: id2label[field][logits_dict[field][i].argmax().item()]
            for field in EVAL_FIELDS
        }
        predictions.append(pred)

    return predictions


def majority_vote(all_bag_preds):
    """
    [v8-1] Majority Vote Ensemble
    all_bag_preds: List[List[dict]]  shape = (N_BAGS, N_samples)
    回傳: List[dict]  shape = (N_samples,)
    """
    n_samples = len(all_bag_preds[0])
    final_preds = []

    for i in range(n_samples):
        voted = {}
        for field in EVAL_FIELDS:
            votes = [bag[i][field] for bag in all_bag_preds]
            # 多數決；若平票取第一個 bag 的結果
            voted[field] = Counter(votes).most_common(1)[0][0]

        # [v12-1] 移除強制 N/A：EDA 顯示 promise=No 時其他欄位不一定是 N/A
        final_preds.append(voted)

    return final_preds


def evaluate_hybrid(gt_data, pred_data):
    assert len(gt_data) == len(pred_data)

    results        = {}
    weighted_score = 0.0

    for field, labels in EVAL_FIELDS.items():
        y_true   = [item[field] for item in gt_data]
        y_pred   = [item[field] for item in pred_data]
        macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro",  zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, labels=labels, average="micro",  zero_division=0)
        report   = classification_report(y_true, y_pred, labels=labels, zero_division=0)
        weight   = FIELD_WEIGHTS.get(field, 0)
        weighted_score += macro_f1 * weight

        results[field] = {
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "report":   report,
            "weight":   weight
        }

    results["final_weighted_score"] = weighted_score
    return results


print("函數定義完成！")

# ============================================================
# Step 8: Bagging 訓練主迴圈
# ============================================================
n_train      = len(train_data)
n_bag_samples = int(n_train * BAG_RATIO)

all_bag_val_preds  = []   # 每個 bag 在驗證集的預測
bag_model_paths    = []   # 每個 bag 最佳模型路徑
bag_best_scores    = []

print(f"\n{'=' * 60}")
print(f"開始 Bagging 訓練！共 {N_BAGS} 個 Bag")
print(f"  每個 Bag 訓練樣本數: {n_bag_samples}（bootstrap with replacement）")
print(f"  每個 Bag 訓練 {EPOCHS} 個 Epoch")
print(f"{'=' * 60}")

for bag_idx in range(N_BAGS):
    print(f"\n{'#' * 60}")
    print(f"  Bag {bag_idx + 1} / {N_BAGS}")
    print(f"{'#' * 60}")

    # [v8-2] Stratified Bootstrap Sampling
    bag_data = stratified_bootstrap(train_data, n_bag_samples, random_state=bag_idx * 42)

    # 印出 bag 的標籤分佈（確認少數類別有被抽到）
    bag_ps_counts = Counter(item["promise_status"] for item in bag_data)
    bag_eq_counts = Counter(item["evidence_quality"] for item in bag_data)
    print(f"  promise_status 分佈: {dict(bag_ps_counts)}")
    print(f"  evidence_quality 分佈: {dict(bag_eq_counts)}")

    # 重新計算這個 bag 的 class weights
    bag_class_weights = {}
    for field, labels in EVAL_FIELDS.items():
        y_bag = [item[field] for item in bag_data]
        y_ids = [label2id[field][y] for y in y_bag]
        classes = list(range(len(labels)))
        w = safe_class_weight(labels, y_ids)
        bag_class_weights[field] = torch.tensor(w, dtype=torch.float).to(device)

    criterions = build_criterions(bag_class_weights)

    # 建立 DataLoader
    bag_dataset = ESGDataset(bag_data, tokenizer, label2id)
    bag_loader  = DataLoader(bag_dataset, batch_size=BATCH_SIZE,
                             shuffle=True, collate_fn=collate_fn)

    # 初始化模型（每個 bag 從頭訓練）
    model = MultiTaskDeBERTa(num_labels).to(device)  # [v15-2]

    # [v16-7] Sanity check：確認模型初始化後無 NaN 參數
    nan_params = [n for n, p in model.named_parameters() if torch.isnan(p).any()]
    if nan_params:
        print(f"  ⚠️  發現 NaN 參數（前3個）：{nan_params[:3]}，重新初始化...")
        model = MultiTaskDeBERTa(num_labels).to(device)
    else:
        print(f"  ✅ 模型初始化正常，無 NaN 參數")

    # [v16-1][v16-2] 參數分組：bias/LayerNorm 不加 weight_decay；eps=1e-6 防 NaN
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=LR,
                                  eps=1e-6, betas=(0.9, 0.999))  # [v16-1]
    total_steps  = len(bag_loader) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    bag_save_path = f"best_model_bag{bag_idx}.pt"
    bag_best_score = 0.0
    bag_history    = {"loss": [], "score": []}

    for epoch in range(EPOCHS):
        print(f"\n  [Bag {bag_idx+1}] Epoch {epoch+1}/{EPOCHS}")
        avg_loss = train_one_epoch(model, bag_loader, optimizer, scheduler, criterions, device)
        bag_history["loss"].append(avg_loss)
        print(f"    平均 Loss: {avg_loss:.4f}")

        logits_dict = predict_raw(model, val_loader, device)
        preds       = postprocess(logits_dict, id2label)
        results     = evaluate_hybrid(val_data, preds)
        score       = results["final_weighted_score"]
        bag_history["score"].append(score)

        print(f"    加權分數: {score:.5f}")
        for field in EVAL_FIELDS:
            r = results[field]
            print(f"      {field}: Macro F1={r['macro_f1']:.4f} (w={r['weight']})")

        if score > bag_best_score:
            bag_best_score = score
            torch.save(model.state_dict(), bag_save_path)
            print(f"    ★ Bag {bag_idx+1} 最佳模型已儲存！分數: {bag_best_score:.5f}")

    bag_model_paths.append(bag_save_path)
    bag_best_scores.append(bag_best_score)
    print(f"\n  Bag {bag_idx+1} 完成！最佳分數: {bag_best_score:.5f}")

print(f"\n{'=' * 60}")
print(f"所有 Bag 訓練完成！")
for i, (path, score) in enumerate(zip(bag_model_paths, bag_best_scores)):
    print(f"  Bag {i+1}: {path}  →  最佳分數: {score:.5f}")
print(f"{'=' * 60}")

# ============================================================
# Step 9: Ensemble 推論（驗證集）
# ============================================================
print(f"\n{'=' * 60}")
print(f"Step 9: Ensemble 推論（驗證集）")
print(f"{'=' * 60}")

all_bag_val_preds = []

for bag_idx, bag_save_path in enumerate(bag_model_paths):
    model = MultiTaskDeBERTa(num_labels).to(device)  # [v15-2]
    model.load_state_dict(torch.load(bag_save_path, map_location=device))
    print(f"  載入 Bag {bag_idx+1}: {bag_save_path}")

    logits_dict = predict_raw(model, val_loader, device)
    preds       = postprocess(logits_dict, id2label)
    all_bag_val_preds.append(preds)

    # 印出單個 bag 的分數
    single_results = evaluate_hybrid(val_data, preds)
    print(f"    Bag {bag_idx+1} 單獨分數: {single_results['final_weighted_score']:.5f}")

# Majority Vote
ensemble_val_preds = majority_vote(all_bag_val_preds)
ensemble_results   = evaluate_hybrid(val_data, ensemble_val_preds)

print(f"\n{'=' * 60}")
print(f"Ensemble 最終評估結果（驗證集）")
print(f"{'=' * 60}")

for field in EVAL_FIELDS:
    r = ensemble_results[field]
    print(f"\n--- {field} (權重: {r['weight']}) ---")
    print(r["report"])
    print(f"  Macro F1: {r['macro_f1']:.4f}  |  Micro F1: {r['micro_f1']:.4f}")

print(f"\n{'=' * 60}")
print(f"Ensemble 最終加權分數: {ensemble_results['final_weighted_score']:.5f}")
print(f"{'=' * 60}")

# 視覺化 F1
fields    = list(EVAL_FIELDS.keys())
macro_f1s = [ensemble_results[f]["macro_f1"] for f in fields]
micro_f1s = [ensemble_results[f]["micro_f1"] for f in fields]
weights   = [FIELD_WEIGHTS[f] for f in fields]

x     = range(len(fields))
width = 0.3

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar([i - width/2 for i in x], macro_f1s, width,
               label='Macro F1', color='steelblue', alpha=0.8)
bars2 = ax.bar([i + width/2 for i in x], micro_f1s, width,
               label='Micro F1',  color='coral',     alpha=0.8)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)

ax.set_xlabel("Task label")
ax.set_ylabel("F1 Score")
ax.set_title(
    f"F1 Score by Task (v16 DeBERTa-v2-710M NaN-fixed, N={N_BAGS})\n"
    f"Final Weighted Score: {ensemble_results['final_weighted_score']:.5f}",
    fontsize=14, fontweight='bold')
ax.set_xticks(list(x))
ax.set_xticklabels([f"{f}\n(w={w})" for f, w in zip(fields, weights)], fontsize=9)
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(ensemble_results["final_weighted_score"], color='green', linestyle='--',
           linewidth=2, label=f"Weighted Score={ensemble_results['final_weighted_score']:.4f}")
ax.legend()

plt.tight_layout()
plt.savefig("f1_scores.png", dpi=150, bbox_inches='tight')
plt.close()
print("已儲存 f1_scores.png")

# 儲存驗證集預測結果
VAL_OUTPUT_PATH = "prediction_origin.json"
val_output = []
for orig, pred in zip(val_data, ensemble_val_preds):
    item = dict(orig)
    item.update(pred)
    val_output.append(item)

with open(VAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(val_output, f, ensure_ascii=False, indent=2)

print(f"✅ 驗證集預測結果已儲存至: {VAL_OUTPUT_PATH}（{len(val_output)} 筆）")

# ============================================================
# Step 10: 對本機 vpesg4k_test_2000.json 進行推論
# ============================================================
print(f"\n{'=' * 60}")
print(f"Step 10: 載入本機測試集並推論（{TEST_FILE}）")
print(f"{'=' * 60}")

with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"測試集載入成功！共 {len(test_data)} 筆")

test_dataset = ESGTestDataset(test_data, tokenizer)
test_loader  = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn_test
)

print(f"測試集 Batch 數: {len(test_loader)}")
print("開始 Ensemble 推論...")

all_bag_test_preds = []

for bag_idx, bag_save_path in enumerate(bag_model_paths):
    model = MultiTaskDeBERTa(num_labels).to(device)  # [v15-2]
    model.load_state_dict(torch.load(bag_save_path, map_location=device))
    print(f"  Bag {bag_idx+1} 推論中...")

    test_logits = predict_raw(model, test_loader, device)
    test_preds  = postprocess(test_logits, id2label)
    all_bag_test_preds.append(test_preds)

ensemble_test_preds = majority_vote(all_bag_test_preds)
print(f"推論完成！共 {len(ensemble_test_preds)} 筆預測結果")

TEST_OUTPUT_PATH = "prediction.json"
test_output = []
for orig, pred in zip(test_data, ensemble_test_preds):
    item = dict(orig)
    item.update(pred)
    test_output.append(item)

with open(TEST_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(test_output, f, ensure_ascii=False, indent=2)

print(f"\n✅ 測試集預測結果已儲存至: {TEST_OUTPUT_PATH}（{len(test_output)} 筆）")

print("\n📋 前3筆測試預測結果：")
for i, item in enumerate(test_output[:3]):
    print(f"\n--- 第{i+1}筆 (ID: {item.get('id', 'N/A')}) ---")
    for field in EVAL_FIELDS:
        print(f"  {field}: {item[field]}")

print("\n📊 測試集預測標籤分佈：")
test_pred_df = pd.DataFrame(ensemble_test_preds)
for field, labels in EVAL_FIELDS.items():
    counts = Counter(test_pred_df[field])
    print(f"\n  {field}:")
    for label in labels:
        cnt = counts.get(label, 0)
        pct = cnt / len(ensemble_test_preds) * 100
        print(f"    {label:30s}: {cnt:5d} ({pct:.1f}%)")

print(f"\n{'=' * 60}")
print(f"全部完成！")
print(f"  驗證集結果 → {VAL_OUTPUT_PATH}  ({len(val_output)} 筆)")
print(f"  測試集結果 → {TEST_OUTPUT_PATH}  ({len(test_output)} 筆)  ← 競賽提交用")
print(f"  Ensemble 驗證加權分數: {ensemble_results['final_weighted_score']:.5f}")
print(f"  各 Bag 最佳分數: {[f'{s:.5f}' for s in bag_best_scores]}")
print(f"{'=' * 60}")

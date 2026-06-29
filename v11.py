# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026 ESG Promise Verification Competition
v11：資料增強（Misleading × 30、within_2_years × 4）+ 全部 v10 優化

修改摘要（相對 v8）：
  [v9-1] Focal Loss：取代 CrossEntropyLoss，動態加大難樣本 loss
         gamma=2，對 Misleading / No 等極端少數類別效果顯著
  [v9-2] 2 層分類頭（evidence_quality 專用）：
         Linear(768→256) → GELU → Dropout → Linear(256→4)
         給最高權重欄位更強的表達能力
  [v9-3] Task-specific Loss Weight：
         loss = 0.35*loss_eq + 0.30*loss_es + 0.20*loss_ps + 0.15*loss_vt
         讓高權重欄位的 loss 貢獻更大
  [v9-4] FGM Adversarial Training：
         在 word embedding 層加小擾動，提升少數類別泛化能力
  [v11-1] 資料增強（Data Augmentation）：
         EDA 顯示 Misleading 只有 1 筆（1:738），within_2_years 只有 13 筆（1:28）
         對這兩個極端少數類別做文字增強：
           - Misleading：5 種增強 × 6 seed = 30 筆（擴增 30x）
           - within_2_years：3 種增強 = 每筆 ×3，共 ~52 筆（擴增 4x）
         增強方法：char_swap / insert_noise / delete_char / repeat_sentence / synonym_replace
  [v10-1] 移除 post-process 強制 N/A：
         EDA 顯示 promise=No 時 evidence_quality=Clear 有 186 筆，
         強制覆蓋反而製造錯誤，改為純 argmax 輸出
  [v9-5] 保留 v8/v9 所有優化：
         Bagging(N=5) + Stratified Bootstrap + safe_class_weight
         + Label Smoothing + Post-process + Epochs 15
"""

import matplotlib
matplotlib.use("Agg")

print("套件載入中...")

import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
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
MODEL_NAME   = "hfl/chinese-roberta-wwm-ext"
MAX_LEN      = 512
BATCH_SIZE   = 4
EPOCHS       = 15
LR           = 2e-5
DROPOUT_P    = 0.1
MEAN_POOLING = True
WARMUP_RATIO = 0.1
LABEL_SMOOTH = 0.1          # [v8] Label Smoothing

# [v9-1] Focal Loss gamma
FOCAL_GAMMA  = 2.0

# [v9-4] FGM epsilon
FGM_EPSILON  = 0.5

# [v8] Bagging
N_BAGS       = 5
BAG_RATIO    = 1.0

# [v9-3] Task-specific loss weights（與評分權重一致）
TASK_LOSS_WEIGHTS = {
    "promise_status":        0.20,
    "verification_timeline": 0.15,
    "evidence_status":       0.30,
    "evidence_quality":      0.35,
}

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
print(f'  MODEL_NAME        : {MODEL_NAME}')
print(f'  MAX_LEN           : {MAX_LEN}')
print(f'  BATCH_SIZE        : {BATCH_SIZE}')
print(f'  EPOCHS            : {EPOCHS}')
print(f'  LR                : {LR}')
print(f'  FOCAL_GAMMA       : {FOCAL_GAMMA}')
print(f'  FGM_EPSILON       : {FGM_EPSILON}')
print(f'  N_BAGS            : {N_BAGS}')
print(f'  LABEL_SMOOTH      : {LABEL_SMOOTH}')
print(f'  TASK_LOSS_WEIGHTS : {TASK_LOSS_WEIGHTS}')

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
# [v11-1] 資料增強：Misleading & within_2_years
# ============================================================

def _char_swap(text, n=3, seed=0):
    """隨機交換相鄰字元"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        if len(chars) < 4:
            break
        i = rng.randint(1, len(chars) - 2)
        chars[i], chars[i+1] = chars[i+1], chars[i]
    return "".join(chars)

def _insert_noise(text, noise_chars="，。、；：", n=2, seed=0):
    """在隨機位置插入標點（不改語意）"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        pos = rng.randint(1, max(1, len(chars) - 1))
        chars.insert(pos, rng.choice(noise_chars))
    return "".join(chars)

def _delete_char(text, n=2, seed=0):
    """隨機刪除非關鍵字元"""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(n):
        if len(chars) < 10:
            break
        i = rng.randint(1, len(chars) - 2)
        chars.pop(i)
    return "".join(chars)

def _repeat_sentence(text, seed=0):
    """重複第一句話，強化語意信號"""
    rng = random.Random(seed)
    sentences = re.split(r'[。！？\n]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if sentences:
        chosen = rng.choice(sentences[:min(2, len(sentences))])
        return text + "。" + chosen
    return text

def _synonym_replace(text, seed=0):
    """ESG 領域同義詞替換"""
    synonyms = {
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
    for orig, alts in synonyms.items():
        if orig in result:
            result = result.replace(orig, rng.choice(alts), 1)
    return result


def augment_minority(train_data):
    """
    對 Misleading 和 within_2_years 做資料增強。
    - Misleading     : 5 種增強 × 6 seed → 最多 30 筆新樣本
    - within_2_years : 3 種增強 × 每筆   → 約 3x 擴增
    增強樣本只加入訓練集，不污染驗證集。
    """
    augmented = []

    misleading_items  = [d for d in train_data if d["evidence_quality"] == "Misleading"]
    within2_items     = [d for d in train_data if d["verification_timeline"] == "within_2_years"]

    print(f"\n[v11] 資料增強前：")
    print(f"  Misleading     : {len(misleading_items)} 筆")
    print(f"  within_2_years : {len(within2_items)} 筆")

    # ── Misleading：5 種增強 × 6 seed ──
    aug_fns_misleading = [_char_swap, _insert_noise, _delete_char,
                          _repeat_sentence, _synonym_replace]
    for item in misleading_items:
        for fn in aug_fns_misleading:
            for seed in range(6):
                new_item = dict(item)
                new_item["data"] = fn(item["data"], seed=seed) if fn != _repeat_sentence                                    else fn(item["data"], seed=seed)
                augmented.append(new_item)

    # ── within_2_years：3 種增強（char_swap / insert_noise / synonym_replace）──
    aug_fns_within2 = [_char_swap, _insert_noise, _synonym_replace]
    for item in within2_items:
        for fn in aug_fns_within2:
            new_item = dict(item)
            new_item["data"] = fn(item["data"], seed=42)
            augmented.append(new_item)

    print(f"[v11] 新增增強樣本：{len(augmented)} 筆")
    print(f"  Misleading 增強  : {len(misleading_items) * len(aug_fns_misleading) * 6} 筆")
    print(f"  within_2_years 增強: {len(within2_items) * len(aug_fns_within2)} 筆")

    result = train_data + augmented
    print(f"[v11] 增強後訓練集總筆數：{len(result)} 筆")
    return result


# [v11] 對訓練集做資料增強（驗證集不動）
train_data = augment_minority(train_data)


# ============================================================
# [v8] safe_class_weight：bootstrap 時某 class 可能缺失
# ============================================================
def safe_class_weight(labels, y_ids):
    """
    安全版 compute_class_weight：
    若某個 class 在 y_ids 中完全沒出現（bootstrap 可能發生），
    該 class 的 weight 補 1.0，避免 ValueError。
    """
    present_classes = sorted(set(y_ids))
    w_present = compute_class_weight(
        class_weight='balanced',
        classes=np.array(present_classes),
        y=np.array(y_ids)
    )
    weights = np.ones(len(labels), dtype=np.float64)
    for cls, w in zip(present_classes, w_present):
        weights[cls] = w
    return np.clip(weights, 1.0, 10.0)


# ============================================================
# [v8] 計算全域 Class Weights（針對訓練集）
# ============================================================
print("\n📊 計算各欄位 Class Weights...")
class_weights_dict = {}

for field, labels in EVAL_FIELDS.items():
    y_train = [item[field] for item in train_data]
    y_ids   = [label2id[field][y] for y in y_train]

    weights = safe_class_weight(labels, y_ids)
    class_weights_dict[field] = torch.tensor(weights, dtype=torch.float)

    print(f"\n  {field}:")
    for i, (label, w) in enumerate(zip(labels, weights)):
        count = y_train.count(label)
        print(f"    [{i}] {label:30s}: count={count:4d}, weight={w:.3f}")

# ============================================================
# [v8] Stratified Bootstrap Sampling
# ============================================================
def stratified_bootstrap(data, n_samples, random_state=None):
    rng = np.random.RandomState(random_state)
    strata = {}
    for i, item in enumerate(data):
        key = item["promise_status"]
        strata.setdefault(key, []).append(i)

    total = len(data)
    sampled_indices = []
    for key, indices in strata.items():
        n_stratum = max(1, round(n_samples * len(indices) / total))
        sampled = rng.choice(indices, size=n_stratum, replace=True).tolist()
        sampled_indices.extend(sampled)

    while len(sampled_indices) < n_samples:
        sampled_indices.append(rng.randint(0, total))

    rng.shuffle(sampled_indices)
    return [data[i] for i in sampled_indices[:n_samples]]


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
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
print(f'\n載入 {MODEL_NAME} tokenizer（BertTokenizer）')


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
        token_type_ids = encoding['token_type_ids'].squeeze(0)

        labels = {}
        for field, mapping in self.label2id.items():
            labels[field] = torch.tensor(mapping[sample[field]], dtype=torch.long)

        return {
            'input_ids':      input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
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
            'token_type_ids': encoding['token_type_ids'].squeeze(0),
        }


def collate_fn(batch):
    return {
        'input_ids':      torch.stack([item['input_ids']      for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'token_type_ids': torch.stack([item['token_type_ids'] for item in batch]),
        'labels': {
            field: torch.stack([item['labels'][field] for item in batch])
            for field in EVAL_FIELDS
        }
    }


def collate_fn_test(batch):
    return {
        'input_ids':      torch.stack([item['input_ids']      for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'token_type_ids': torch.stack([item['token_type_ids'] for item in batch]),
    }


# 驗證集 DataLoader（固定，所有 bag 共用）
val_dataset = ESGDataset(val_data, tokenizer, label2id)
val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                         shuffle=False, collate_fn=collate_fn)

print(f"\n驗證集 DataLoader 建立完成！Batch 數: {len(val_loader)}")

# ============================================================
# Step 6: 模型架構
# ============================================================

# [v9-1] Focal Loss
class FocalLoss(nn.Module):
    """
    Focal Loss = -alpha_t * (1 - p_t)^gamma * log(p_t)
    - gamma=0 → 退化為 CrossEntropyLoss
    - gamma=2 → 對難樣本（少數類別）加大懲罰
    - alpha（class weight）與 gamma 同時使用
    """
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0, reduction='mean'):
        super().__init__()
        self.weight          = weight
        self.gamma           = gamma
        self.label_smoothing = label_smoothing
        self.reduction       = reduction

    def forward(self, logits, targets):
        # 先算 CE（含 label smoothing）
        ce_loss = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none'
        )
        # p_t = exp(-CE)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# [v9-4] FGM Adversarial Training
class FGM:
    """
    Fast Gradient Method：在 word_embeddings 加擾動，
    讓模型對少數類別更 robust。
    """
    def __init__(self, model, epsilon=FGM_EPSILON, emb_name='word_embeddings'):
        self.model     = model
        self.epsilon   = epsilon
        self.emb_name  = emb_name
        self.backup    = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = self.epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


# [v9-2] 2 層分類頭（evidence_quality 專用）
class DeepClassifier(nn.Module):
    def __init__(self, hidden_size, num_classes, dropout_p=DROPOUT_P):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class MultiTaskBert(nn.Module):
    def __init__(self, num_labels_dict, dropout_p=DROPOUT_P, mean_pooling=MEAN_POOLING):
        super().__init__()
        self.mean_pooling = mean_pooling

        self.bert    = BertModel.from_pretrained(MODEL_NAME)
        hidden_size  = self.bert.config.hidden_size  # 768

        self.dropout = nn.Dropout(dropout_p)

        # [v9-2] evidence_quality 用 2 層分類頭，其餘用 1 層
        self.classifiers = nn.ModuleDict()
        for field, n in num_labels_dict.items():
            if field == "evidence_quality":
                self.classifiers[field] = DeepClassifier(hidden_size, n, dropout_p)
            else:
                self.classifiers[field] = nn.Linear(hidden_size, n)

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        if self.mean_pooling:
            token_embeddings = outputs.last_hidden_state
            mask_expanded    = attention_mask.unsqueeze(-1).float()
            sum_embeddings   = (token_embeddings * mask_expanded).sum(dim=1)
            sum_mask         = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = outputs.pooler_output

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
    """[v9-1] Focal Loss + Class Weight + Label Smoothing"""
    return {
        field: FocalLoss(
            weight=class_weights_device[field],
            gamma=FOCAL_GAMMA,
            label_smoothing=LABEL_SMOOTH
        )
        for field in EVAL_FIELDS
    }


def train_one_epoch(model, dataloader, optimizer, scheduler, criterions, device, use_fgm=True):
    """[v9-4] FGM Adversarial Training 整合進訓練迴圈"""
    model.train()
    total_loss = 0
    fgm = FGM(model) if use_fgm else None

    for step, batch in enumerate(dataloader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)

        # ── 正常前向 + 反向 ──
        logits = model(input_ids, attention_mask, token_type_ids)

        # [v9-3] Task-specific loss weight
        loss = sum(
            TASK_LOSS_WEIGHTS[field] * criterions[field](
                logits[field], batch["labels"][field].to(device)
            )
            for field in EVAL_FIELDS
        )

        optimizer.zero_grad()
        loss.backward()

        # ── [v9-4] FGM 對抗訓練 ──
        if fgm is not None:
            fgm.attack()
            logits_adv = model(input_ids, attention_mask, token_type_ids)
            loss_adv = sum(
                TASK_LOSS_WEIGHTS[field] * criterions[field](
                    logits_adv[field], batch["labels"][field].to(device)
                )
                for field in EVAL_FIELDS
            )
            loss_adv.backward()
            fgm.restore()
        # ─────────────────────────

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (step + 1) % 50 == 0:
            print(f"    Step {step+1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / len(dataloader)


def predict_raw(model, dataloader, device):
    model.eval()
    all_logits = {field: [] for field in EVAL_FIELDS}

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            logits = model(input_ids, attention_mask, token_type_ids)

            for field in EVAL_FIELDS:
                all_logits[field].append(logits[field].cpu())

    return {field: torch.cat(v, dim=0) for field, v in all_logits.items()}


def postprocess(logits_dict, id2label):
    """
    [v10] Post-process：純 argmax，不強制覆蓋任何欄位。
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
    """[v8] Majority Vote Ensemble"""
    n_samples = len(all_bag_preds[0])
    final_preds = []

    for i in range(n_samples):
        voted = {}
        for field in EVAL_FIELDS:
            votes = [bag[i][field] for bag in all_bag_preds]
            voted[field] = Counter(votes).most_common(1)[0][0]

        # [v10] 移除強制 N/A：EDA 顯示 promise=No 時其他欄位不一定是 N/A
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
n_train       = len(train_data)
n_bag_samples = int(n_train * BAG_RATIO)

bag_model_paths = []
bag_best_scores = []

print(f"\n{'=' * 60}")
print(f"開始 Bagging 訓練！共 {N_BAGS} 個 Bag")
print(f"  每個 Bag 訓練樣本數: {n_bag_samples}（stratified bootstrap）")
print(f"  每個 Bag 訓練 {EPOCHS} 個 Epoch")
print(f"  Focal Loss gamma={FOCAL_GAMMA}, FGM epsilon={FGM_EPSILON}")
print(f"{'=' * 60}")

for bag_idx in range(N_BAGS):
    print(f"\n{'#' * 60}")
    print(f"  Bag {bag_idx + 1} / {N_BAGS}")
    print(f"{'#' * 60}")

    # [v8] Stratified Bootstrap
    bag_data = stratified_bootstrap(train_data, n_bag_samples, random_state=bag_idx * 42)

    bag_ps_counts = Counter(item["promise_status"] for item in bag_data)
    bag_eq_counts = Counter(item["evidence_quality"] for item in bag_data)
    print(f"  promise_status 分佈: {dict(bag_ps_counts)}")
    print(f"  evidence_quality 分佈: {dict(bag_eq_counts)}")

    # 重新計算這個 bag 的 class weights
    bag_class_weights = {}
    for field, labels in EVAL_FIELDS.items():
        y_bag = [item[field] for item in bag_data]
        y_ids = [label2id[field][y] for y in y_bag]
        w = safe_class_weight(labels, y_ids)
        bag_class_weights[field] = torch.tensor(w, dtype=torch.float).to(device)

    # [v9-1] Focal Loss criterions
    criterions = build_criterions(bag_class_weights)

    # 建立 DataLoader
    bag_dataset = ESGDataset(bag_data, tokenizer, label2id)
    bag_loader  = DataLoader(bag_dataset, batch_size=BATCH_SIZE,
                             shuffle=True, collate_fn=collate_fn)

    # 初始化模型
    model = MultiTaskBert(num_labels).to(device)

    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(bag_loader) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    bag_save_path  = f"best_model_bag{bag_idx}.pt"
    bag_best_score = 0.0

    for epoch in range(EPOCHS):
        print(f"\n  [Bag {bag_idx+1}] Epoch {epoch+1}/{EPOCHS}")
        # [v9-4] FGM 在 GPU 上才開啟（CPU 太慢）
        use_fgm = device.type == 'cuda'
        avg_loss = train_one_epoch(model, bag_loader, optimizer, scheduler,
                                   criterions, device, use_fgm=use_fgm)
        print(f"    平均 Loss: {avg_loss:.4f}")

        logits_dict = predict_raw(model, val_loader, device)
        preds       = postprocess(logits_dict, id2label)
        results     = evaluate_hybrid(val_data, preds)
        score       = results["final_weighted_score"]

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
    model = MultiTaskBert(num_labels).to(device)
    model.load_state_dict(torch.load(bag_save_path, map_location=device))
    print(f"  載入 Bag {bag_idx+1}: {bag_save_path}")

    logits_dict = predict_raw(model, val_loader, device)
    preds       = postprocess(logits_dict, id2label)
    all_bag_val_preds.append(preds)

    single_results = evaluate_hybrid(val_data, preds)
    print(f"    Bag {bag_idx+1} 單獨分數: {single_results['final_weighted_score']:.5f}")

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
weights_v = [FIELD_WEIGHTS[f] for f in fields]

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
    f"F1 Score by Task (v9 Bagging Ensemble, N={N_BAGS})\n"
    f"Final Weighted Score: {ensemble_results['final_weighted_score']:.5f}",
    fontsize=14, fontweight='bold')
ax.set_xticks(list(x))
ax.set_xticklabels([f"{f}\n(w={w})" for f, w in zip(fields, weights_v)], fontsize=9)
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(ensemble_results["final_weighted_score"], color='green', linestyle='--',
           linewidth=2, label=f"Weighted={ensemble_results['final_weighted_score']:.4f}")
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
    model = MultiTaskBert(num_labels).to(device)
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

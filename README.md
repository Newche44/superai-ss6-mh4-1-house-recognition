# superai-ss6-mh4-1-house-recognition

# 🏠 MH4.1 — House Recognition

**Super AI Engineer Season 6 | Mini Hackathon 4.1**

Binary image classification เพื่อแยกประเภทบ้าน
ด้วย EfficientNet-B3 + 5-fold cross-validation + Test-Time Augmentation

---

## 📊 Result

| Metric | Value |
|--------|-------|
| **Score (Accuracy)** | **0.98909** |
| Rank | 94 |
| Task type | Binary Image Classification |

---

## 🔧 Tech Stack

`Python` · `PyTorch` · `timm (EfficientNet-B3)` · `albumentations` · `Google Colab`

---

## 🏗️ Approach

### Model
- **Architecture:** EfficientNet-B3 (via `timm`)
- **Pretrained:** ImageNet weights

### Training Strategy
```
5-Fold Stratified Cross-Validation
├── Optimizer: AdamW
├── Scheduler: CosineAnnealingLR
├── Loss: LabelSmoothingCrossEntropy
├── Augmentation: RandomFlip, RandomRotate, ColorJitter, Mixup
└── Mixed Precision: fp16
```

### Inference
```
Test-Time Augmentation (TTA)
├── Original
├── HorizontalFlip
└── VerticalFlip
→ Average probability across all folds × TTA steps
```

---

## 💡 Key Learnings

- **Label Smoothing** ช่วยลด overconfidence โดยเฉพาะ binary task
- **TTA** เพิ่ม score ได้ชัดเจนแม้จะเพิ่มเวลา inference
- **5-fold CV** ให้ OOF estimate ที่เสถียรกว่า single split มาก

---

## 📁 Files

```
mh4.1-colab.py
```

---

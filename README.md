# CVPRLLMDet 項目

本項目基於 [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) 進行開放詞彙目標檢測研究和實驗。

## 項目結構

```
CVPRLLMDet/
├── CLAUDE.md              # Claude Code 使用指南
├── README.md              # 本文件
├── LLMDet/                # LLMDet 官方代碼庫（子倉庫）
├── huggingface/           # 預訓練模型和權重（不納入 Git）
├── grounding_data/        # 訓練和評估數據集（不納入 Git）
└── .gitignore             # Git 忽略規則
```

## 環境配置

### Conda 環境：`openmmlab_llmdet`

本項目使用專門配置的 Conda 環境，嚴格按照 LLMDet 官方 README 要求：

**核心依賴：**
```
Python: 3.8.20
PyTorch: 2.2.1+cu121
transformers: 4.37.2
numpy: 1.23.5 (<1.24 用於 LVIS 評估兼容性)
mmcv: 2.2.0
mmengine: 0.10.5
```

**額外依賴：**
```
timm, deepspeed, peft, wandb
pycocotools, lvis, jsonlines, fairscale, nltk
```

### 環境創建步驟

從現有 `openmmlab` 環境複製：
```bash
conda create --name openmmlab_llmdet --clone openmmlab
conda activate openmmlab_llmdet
```

調整版本以符合 README 要求：
```bash
# 降級 numpy
pip uninstall -y numpy && pip install numpy==1.23.5

# 降級 PyTorch
pip uninstall -y torch torchvision torchaudio torchtriton
pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121

# 降級 transformers
pip install transformers==4.37.2

# 升級 mmcv
pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.2/index.html

# 安裝缺失依賴
pip install timm deepspeed peft wandb
```

下載 NLTK 數據（用於 phrase grounding）：
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('stopwords')"
```

## 數據和模型文件

### 預訓練模型位置

```
huggingface/
├── bert-base-uncased/                           # BERT 語言編碼器
├── siglip-so400m-patch14-384/                   # SigLIP 視覺編碼器（可選）
├── my_llava-onevision-qwen2-0.5b-ov-2/          # LLaVA OneVision LLM
│   ├── config.json
│   ├── model.safetensors                        # 需從 HuggingFace 下載
│   └── mm_projector2.bin                        # MM projector 權重
└── mm_grounding_dino/                           # MM-GDINO 預訓練權重
    ├── grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
    ├── grounding_dino_swin-b_pretrain_obj365_goldg_v3de-f83eef00.pth
    └── grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth
```

**下載來源：**
- LLaVA 模型：[https://huggingface.co/fushh7/LLMDet](https://huggingface.co/fushh7/LLMDet) 或 [ModelScope](https://modelscope.cn/models/fushh7/LLMDet)
- MM-GDINO 權重：[OpenMMLab 官方鏈接](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- BERT：從 HuggingFace 直接下載

### 數據集位置

```
grounding_data/
├── coco/
│   ├── annotations/
│   │   ├── instances_train2017_vg_merged6.jsonl
│   │   ├── lvis_v1_minival_inserted_image_name.json
│   │   └── lvis_od_val.json
│   ├── train2017/
│   └── val2017/
├── flickr30k_entities/
├── gqa/
├── llava_cap/
└── v3det/
```

**數據集下載：**
- COCO 2017: [官網](https://cocodataset.org/) 或 [OpenDataLab](https://opendatalab.com/OpenDataLab/COCO_2017)
- 其他數據集和標註：參見 [LLMDet README](https://github.com/iSEE-Laboratory/LLMDet#4-data-preparation-groundingcap-1m)

### 訓練好的 Checkpoint

```
LLMDet/checkpoints/
└── tiny.pth                                     # LLMDet Swin-T 訓練權重 (2.2 GB)
```

從 [HuggingFace](https://huggingface.co/fushh7/LLMDet) 下載。

## 常用命令

### Inference

激活環境並運行 demo：
```bash
conda activate openmmlab_llmdet
cd ~/CVPRLLMDet/LLMDet

# Open-vocabulary detection
python image_demo.py images/demo.jpeg configs/grounding_dino_swin_t.py \
  --weight checkpoints/tiny.pth --text 'apple .' -c --pred-score-thr 0.4

# Phrase grounding
python image_demo.py images/demo.jpeg configs/grounding_dino_swin_t.py \
  --weight checkpoints/tiny.pth --text 'There are many apples here.' --pred-score-thr 0.35

# Referential expression comprehension
python image_demo.py images/demo.jpeg configs/grounding_dino_swin_t.py \
  --weight checkpoints/tiny.pth --text 'red apple.' --tokens-positive -1 --pred-score-thr 0.4
```

### Training

```bash
cd ~/CVPRLLMDet/LLMDet
bash dist_train.sh configs/grounding_dino_swin_t.py 8 --amp
```

### Evaluation

```bash
bash dist_test.sh configs/grounding_dino_swin_t.py checkpoints/tiny.pth 8
```

## 重要注意事項

1. **Numpy 版本**：必須 <1.24 才能進行 LVIS 評估
2. **Git LFS**：下載 HuggingFace 模型時需要安裝 `git-lfs`
3. **大文件**：checkpoints、數據集和模型權重不納入 Git 版本控制
4. **工作目錄**：所有訓練/評估/推理命令必須在 `LLMDet/` 目錄內執行

## 參考資料

- 官方論文：[LLMDet: Learning Strong Open-Vocabulary Object Detectors under the Supervision of Large Language Models](https://arxiv.org/abs/2501.18954)
- 官方 GitHub：[https://github.com/iSEE-Laboratory/LLMDet](https://github.com/iSEE-Laboratory/LLMDet)
- CVPR 2025 Highlight Paper

## 版本控制說明

本項目採用雙層 Git 結構：
- **根目錄** (`CVPRLLMDet/`)：追蹤項目配置、文檔和自定義腳本
- **LLMDet 子目錄**：保持與官方倉庫的連接，便於同步更新

大文件（模型權重、數據集）不納入版本控制，在 `.gitignore` 中已排除。

---

**創建日期**：2025-10-29
**最後更新**：2025-10-29
**環境狀態**：已驗證可成功運行 inference

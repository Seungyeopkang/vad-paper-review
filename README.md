# Visual Anomaly Detection (UAD) Top-Tier Paper Review

산업용 비전 이상치 탐지(**Unsupervised / Visual Anomaly Detection, UAD/VAD**) 분야의 핵심 논문들을 **5대 연구 계보(Lineage)**로 체계화하고, 각 논문의 **핵심 문제·동작 원리·깔고 있는 가정(Assumptions)·원리적 한계(Failure Modes)**를 비판적으로 분석·검증하는 연구 저장소입니다.

> **선정 기준 (Peer-Reviewed Venues Only)**  
> 본 로드맵은 **CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML, AAAI, IJCAI, WACV, BMVC, ICPR, IJCV, TPAMI, Pattern Recognition (PR)** 등 동료 심사(Peer-Reviewed)를 거친 주요 학회·저널 게재 논문만을 대상으로 합니다. *(미심사 arXiv 프리프린트 및 MDPI 계열 논문은 제외)*

---

## 📂 Repository Structure

```text
vad-paper-review/
├── README.md                          # 전체 5대 계보 로드맵 및 진행 현황
├── templates/
│   └── PAPER_TEMPLATE.md              # 논문 리뷰 표준 템플릿
└── papers/
    ├── 00_baseline/                   # 0. 표준 베이스라인 (PatchCore + 실험 검증 리포트/차트)
    ├── 01_adaptation/                 # 1. Memory-Bank-Free & Feature Adaptation
    ├── 02_unified_efficiency/         # 2. Unified Multi-class, Reconstruction & Efficiency
    ├── 03_logical_ad/                 # 3. Logical Anomaly Detection & Global Reasoning
    ├── 04_foundation_fewshot/         # 4. Foundation Models (VLM/DINO) & Zero-/Few-Shot AD
    └── 05_practical_ad/               # 5. Practical AD (Noisy, Continual, Shift, Pose/Multi-view)
```

- 리뷰 작성 시 [`templates/PAPER_TEMPLATE.md`](./templates/PAPER_TEMPLATE.md) 양식을 사용합니다.

---

## 🗺️ Reading Roadmap (42 Papers across 5 Lineages)

### 0. Baseline (1)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [x] | [**PatchCore**](./papers/00_baseline/01_PatchCore_CVPR2022.md) | CVPR 2022 | ImageNet 중간층 지역 패치 피처(`layer2+3`) + Greedy Coreset + k-NN 거리로 별도 학습 없이 고성능 달성 | Clean·고정자세·도메인불변·국소결함 가정에 의존해 Logical AD·회전·시프트·오염·고FPS 환경에서 붕괴 |

---

### 1. Memory-Bank-Free & Feature Adaptation (5)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | SimpleNet | CVPR 2023 | | |
| [ ] | ReContrast | NeurIPS 2023 | | |
| [ ] | ReConPatch | WACV 2024 | | |
| [ ] | GLASS | ECCV 2024 | | |
| [ ] | SuperSimpleNet | ICPR 2024 | | |

---

### 2. Unified Multi-class, Reconstruction & Efficiency (8)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | UniAD | NeurIPS 2022 | | |
| [ ] | EfficientAD | WACV 2024 | | |
| [ ] | DiAD | AAAI 2024 | | |
| [ ] | HGAD | ECCV 2024 | | |
| [ ] | MambaAD | NeurIPS 2024 | | |
| [ ] | Dinomaly | CVPR 2025 | | |
| [ ] | INP-Former | CVPR 2025 | | |
| [ ] | CostFilter-AD | ICML 2025 | | |

---

### 3. Logical Anomaly Detection & Global Reasoning (8)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | GCAD | IJCV 2022 | | |
| [ ] | SLSG | PR 2024 | | |
| [ ] | PSAD | AAAI 2024 | | |
| [ ] | CSAD | BMVC 2024 | | |
| [ ] | LogicAD | AAAI 2025 | | |
| [ ] | LogSAD | CVPR 2025 | | |
| [ ] | SALAD | ICCV 2025 | | |
| [ ] | LogiCo | ECCV 2026 | | |

---

### 4. Foundation Models (VLM/DINO) & Zero-/Few-Shot AD (9)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | RegAD | ECCV 2022 | | |
| [ ] | WinCLIP | CVPR 2023 | | |
| [ ] | AnomalyCLIP | ICLR 2024 | | |
| [ ] | MuSc | ICLR 2024 | | |
| [ ] | AdaCLIP | ECCV 2024 | | |
| [ ] | VCP-CLIP | ECCV 2024 | | |
| [ ] | PromptAD | CVPR 2024 | | |
| [ ] | MVFA-AD | CVPR 2024 | | |
| [ ] | AnomalyDINO | WACV 2025 | | |

---

### 5. Practical AD (Noisy, Continual, Shift, Pose/Multi-view) (11)

| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | SoftPatch | NeurIPS 2022 | | |
| [ ] | ADShift | ICCV 2023 | | |
| [ ] | Real-IAD | CVPR 2024 | | |
| [ ] | UCAD | AAAI 2024 | | |
| [ ] | IUF | ECCV 2024 | | |
| [ ] | FUN-AD | WACV 2025 | | |
| [ ] | TailedCore | CVPR 2025 | | |
| [ ] | One-for-More | CVPR 2025 | | |
| [ ] | ReplayCAD | IJCAI 2025 | | |
| [ ] | PIAD | CVPR 2025 | | |
| [ ] | PADFormer | ECCV 2026 | | |

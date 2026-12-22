# Visual Anomaly Detection (UAD) Top-Tier Paper Review

산업용 비전 이상치 탐지(**Unsupervised / Visual Anomaly Detection, UAD/VAD**) 분야의 최상위 학회·저널 논문들을 **5대 연구 계보(Lineage)**로 정리하고, 직접 수행한 코드 재현·검증 실험은 별도 `experiments/` 탭으로 분리해 관리하는 연구 저장소입니다.

> **선정 기준 (Peer-Reviewed Venues Only)**  
> **CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML, AAAI, IJCAI, WACV, BMVC, ICPR, IJCV, TPAMI, Pattern Recognition (PR)** 등 동료 심사를 거친 주요 학회·저널 게재 논문만 정리합니다. *(미심사 arXiv 프리프린트 및 MDPI 계열 제외)*

---

## 📂 Repository Structure

```text
vad-paper-review/
├── README.md                          # 전체 논문 로드맵 & 실험 인덱스
├── templates/
│   └── PAPER_TEMPLATE.md              # 통일된 논문 리뷰 포맷 (문제정의→원리→가정/한계→메모)
├── papers/                            # 📚 논문 리뷰 (모든 논문 동일 포맷 유지)
│   ├── 00_baseline/                   # 0. 표준 베이스라인 (PatchCore)
│   ├── 01_adaptation/                 # 1. Memory-Bank-Free & Feature Adaptation
│   ├── 02_unified_efficiency/         # 2. Unified Multi-class, Reconstruction & Efficiency
│   ├── 03_logical_ad/                 # 3. Logical Anomaly Detection & Global Reasoning
│   ├── 04_foundation_fewshot/         # 4. Foundation Models (VLM/DINO) & Zero-/Few-Shot AD
│   └── 05_practical_ad/               # 5. Practical AD (Noisy, Continual, Shift, Pose/Multi-view)
└── experiments/                       # 🧪 직접 수행한 재현 & 통제 실험 기록
    └── patchcore/                     # PatchCore 공식 재현 & Tier 1–3 검증 (차트 포함)
```

---

## 🧪 Experiments (직접 수행한 재현 & 검증 실험)

| Model | Dataset | 핵심 내용 | 리포트 링크 |
| :--- | :--- | :--- | :--- |
| **PatchCore (CVPR 2022)** | MVTec AD (15 cls) & MVTec LOCO | 공식 메인 세팅 재현(`99.11% / 98.11%`) + 14대 약점 Tier 1–3 통제 실험 | [**PatchCore 실험 리포트**](./experiments/patchcore/README.md) |

---

## 📚 Paper Reading Roadmap (42 Papers across 5 Lineages)

### 0. Baseline (1)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [x] | [**PatchCore**](./papers/00_baseline/01_PatchCore_CVPR2022.md) | CVPR 2022 | ImageNet 중간층 지역 패치(`layer2+3`) + Greedy Coreset + k-NN 거리로 비학습 고성능 달성 | Bag-of-Patches·Clean·고정자세·도메인정상성 가정 → Logical AD·회전·시프트·오염·고FPS 취약 |

### 1. Memory-Bank-Free & Feature Adaptation (5)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | SimpleNet | CVPR 2023 | | |
| [ ] | ReContrast | NeurIPS 2023 | | |
| [ ] | ReConPatch | WACV 2024 | | |
| [ ] | GLASS | ECCV 2024 | | |
| [ ] | SuperSimpleNet | ICPR 2024 | | |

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

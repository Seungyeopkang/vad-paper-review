# Visual Anomaly Detection (UAD) Top-Tier Paper Review

산업용 비전 이상치 탐지(**Unsupervised / Visual Anomaly Detection, UAD/VAD**) 분야의 최상위 학회·저널 논문 **50편(2022–2026)**을 **5대 연구 계보(Lineage)**로 체계화하고, 직접 수행한 코드 재현·검증 실험은 별도 `experiments/` 탭으로 분리해 관리하는 연구 저장소입니다.

> **선정 기준 (Peer-Reviewed Venues Only)**  
> **CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML, AAAI, IJCAI, WACV, BMVC, IEEE TPAMI, IJCV, Pattern Recognition (PR)** 등 동료 심사를 거친 최상위 학회·저널 정식 게재 논문만 포함합니다. *(미심사 arXiv 프리프린트 및 MDPI 계열 제외)*

---

## 📂 Repository Structure

```text
vad-paper-review/
├── README.md                          # 전체 50편(2022–2026) 로드맵 & 실험 인덱스
├── templates/
│   └── PAPER_TEMPLATE.md              # 통일된 논문 리뷰 포맷 (문제정의→원리→가정/한계→메모)
├── papers/                            # 📚 논문 리뷰 (모든 논문 동일 포맷 유지)
│   ├── 00_baseline/                   # 0. 표준 베이스라인 (PatchCore)
│   ├── 01_adaptation/                 # 1. Feature Adaptation, Synthesis & Cross-Domain
│   ├── 02_unified_efficiency/         # 2. Unified Multi-class, Reconstruction & Efficiency
│   ├── 03_logical_ad/                 # 3. Logical Anomaly Detection & Global Reasoning
│   ├── 04_foundation_fewshot/         # 4. Foundation Models (VLM / Language-Free VFM) & 0/Few-Shot
│   └── 05_practical_ad/               # 5. Practical AD (Noisy, Continual, Shift, Pose/3D, Benchmarks)
└── experiments/                       # 🧪 직접 수행한 재현 & 통제 실험 기록
    └── patchcore/                     # PatchCore 공식 재현 & Tier 1–3 검증 (차트 포함)
```

---

## 🧪 Experiments (직접 수행한 재현 & 검증 실험)

| Model | Dataset | 핵심 내용 | 리포트 링크 |
| :--- | :--- | :--- | :--- |
| **PatchCore (CVPR 2022)** | MVTec AD (15 cls) & MVTec LOCO | 공식 메인 세팅 재현(`99.11% / 98.11%`) + 14대 약점 Tier 1–3 통제 실험 | [**PatchCore 실험 리포트**](./experiments/patchcore/README.md) |

---

## 📚 Paper Reading Roadmap (50 Papers: 2022–2026, 21 Papers from 2026)

> 각 계보 내에서 **연대기순(2022 → 2026)**으로 정렬되어 있어, 문제 정의와 방법론이 어떻게 진화했는지 흐름을 따라 읽을 수 있습니다.

### 0. Baseline (1)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [x] | [**PatchCore**](./papers/00_baseline/01_PatchCore_CVPR2022.md) | CVPR 2022 | ImageNet 중간층 지역 패치(`layer2+3`) + Greedy Coreset + k-NN 거리로 비학습 고성능 달성 | Bag-of-Patches·Clean·고정자세·도메인정상성 가정 → Logical AD·회전·시프트·오염·고FPS 취약 |

---

### 1. Feature Adaptation, Synthesis & Cross-Domain (8)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [x] | [**SimpleNet**](./papers/01_adaptation/01_SimpleNet_CVPR2023.md) | CVPR 2023 | 얕은 Feature Adaptor + 특징 공간 가우시안 노이즈 합성 + 경량 판별기로 메모리 뱅크 제거(77 FPS) | 선형 어댑터는 도메인 적응 한계, 등방성 가우시안≠실제 결함("노이즈 찾기"), max 오탐·다중클래스/논리이상 취약 |
| [ ] | [ReContrast](https://arxiv.org/abs/2306.02602) | NeurIPS 2023 | | |
| [ ] | [ReConPatch](https://arxiv.org/abs/2305.16713) | WACV 2024 | | |
| [ ] | [GLASS](https://arxiv.org/abs/2407.09359) | ECCV 2024 | | |
| [ ] | [CoMet](https://openaccess.thecvf.com/content/ICCV2025/papers/Aqeel_Towards_Real_Unsupervised_Anomaly_Detection_ICCV_2025_paper.pdf) | ICCV 2025 | | |
| [ ] | [ADPretrain](https://arxiv.org/abs/2511.05245) | NeurIPS 2025 | | |
| [ ] | [REF-CFA](https://openaccess.thecvf.com/content/CVPR2026/papers/Gao_Anomaly-Related_Residual_Fields_for_Cross-domain_Anomaly_Detection_CVPR_2026_paper.pdf) | CVPR 2026 | | |
| [ ] | [IDEAL](https://github.com/mala-lab/IDEAL) | NeurIPS 2026 | | |

---

### 2. Unified Multi-class, Reconstruction & Efficiency (11)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | [UniAD](https://arxiv.org/abs/2206.03687) | NeurIPS 2022 | | |
| [ ] | [EfficientAD](https://arxiv.org/abs/2303.14535) | WACV 2024 | | |
| [ ] | [HGAD](https://arxiv.org/abs/2403.13349) | ECCV 2024 | | |
| [ ] | [MambaAD](https://arxiv.org/abs/2404.06564) | NeurIPS 2024 | | |
| [x] | [**Dinomaly**](./papers/02_unified_efficiency/01_Dinomaly_CVPR2025.md) | CVPR 2025 | DINOv2 + Noisy Bottleneck(Dropout) + Unfocused Linear Attn + Loose Reconstruction으로 항등 복사 억제 | 거대 백본(DINOv2) 의존, 14×14 패치 미세결함 뭉개짐, 논리적 이상 취약, 휴리스틱 튜닝·ViT 연산 부담 |
| [ ] | [INP-Former](https://arxiv.org/abs/2503.02424) | CVPR 2025 | | |
| [ ] | [CostFilter-AD](https://arxiv.org/abs/2505.01476) | ICML 2025 | | |
| [ ] | [MaskAD](https://ojs.aaai.org/index.php/AAAI/article/view/38573) | AAAI 2026 | | |
| [ ] | [UniMMAD](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_UniMMAD_Unified_Multi-Modal_and_Multi-Class_Anomaly_Detection_via_MoE-Driven_Feature_Decompression_CVPR_2026_paper.html) | CVPR 2026 | | |
| [ ] | [SeDiR](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_A_Semantically_Disentangled_Unified_Model_for_Multi-category_3D_Anomaly_Detection_CVPR_2026_paper.html) | CVPR 2026 (Highlight) | | |
| [ ] | [ZUMA](https://doi.org/10.1109/TPAMI.2026.3658856) | IEEE TPAMI 2026 | | |

---

### 3. Logical Anomaly Detection & Global Reasoning (9)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | [GCAD](https://link.springer.com/article/10.1007/s11263-022-01578-9) | IJCV 2022 | | |
| [ ] | [PSAD](https://arxiv.org/abs/2312.13783) | AAAI 2024 | | |
| [ ] | [CSAD](https://arxiv.org/abs/2408.15628) | BMVC 2024 | | |
| [ ] | [LogicAD](https://arxiv.org/abs/2501.01767) | AAAI 2025 | | |
| [ ] | [LogSAD](https://arxiv.org/abs/2503.18325) | CVPR 2025 | | |
| [ ] | [SALAD](https://openaccess.thecvf.com/content/ICCV2025/html/Fucka_SALAD_Semantics-Aware_Logical_Anomaly_Detection_ICCV_2025_paper.html) | ICCV 2025 | | |
| [ ] | [ObjectCore](https://openaccess.thecvf.com/content/WACV2026/papers/Fucka_ObjectCore_-_Efficient_Few-shot_Logical_Anomaly_Detection_using_Object_Representations_WACV_2026_paper.pdf) | WACV 2026 | | |
| [ ] | [LogiCo](https://arxiv.org/abs/2606.28688) | ECCV 2026 | | |
| [ ] | [SCAN](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6072.pdf) | ECCV 2026 | | |

---

### 4. Foundation Models (VLM → Language-Free VFM) & Zero-/Few-Shot AD (11)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | [WinCLIP](https://arxiv.org/abs/2303.14814) | CVPR 2023 | | |
| [ ] | [AnomalyCLIP](https://arxiv.org/abs/2310.18961) | ICLR 2024 | | |
| [ ] | [MuSc](https://arxiv.org/abs/2401.16753) | ICLR 2024 | | |
| [ ] | [AdaCLIP](https://arxiv.org/abs/2407.15795) | ECCV 2024 | | |
| [ ] | [AnomalyDINO](https://arxiv.org/abs/2405.14529) | WACV 2025 | | |
| [ ] | [RareCLIP](https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html) | ICCV 2025 | | |
| [ ] | [FoundAD](https://arxiv.org/abs/2510.01934) | ICLR 2026 | | |
| [ ] | [AnomalyVFM](https://openaccess.thecvf.com/content/CVPR2026/html/Fucka_AnomalyVFM_--_Transforming_Vision_Foundation_Models_into_Zero-Shot_Anomaly_Detectors_CVPR_2026_paper.html) | CVPR 2026 | | |
| [ ] | [VisualAD](https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VisualAD_Language-Free_Zero-Shot_Anomaly_Detection_via_Vision_Transformer_CVPR_2026_paper.html) | CVPR 2026 | | |
| [ ] | [SubspaceAD](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) | CVPR 2026 | | |
| [ ] | [UniADet](https://arxiv.org/abs/2601.05552) | NeurIPS 2026 | | |

---

### 5. Practical AD (Noisy, Continual, Shift, Pose/3D & Next-Gen Benchmarks) (10)
| Status | Paper | Venue | 핵심 문제/아이디어 (1줄) | 깨지는 가정/한계 (1줄) |
| :---: | :--- | :---: | :--- | :--- |
| [ ] | [SoftPatch](https://arxiv.org/abs/2403.14233) | NeurIPS 2022 | | |
| [ ] | [Real-IAD](https://arxiv.org/abs/2403.12580) | CVPR 2024 | | |
| [ ] | [UCAD](https://arxiv.org/abs/2401.01010) | AAAI 2024 | | |
| [ ] | [TailedCore](https://arxiv.org/abs/2504.02775) | CVPR 2025 | | |
| [ ] | [ReplayCAD](https://arxiv.org/abs/2505.06603) | IJCAI 2025 | | |
| [ ] | [MVTec AD 2](https://doi.org/10.1007/s11263-026-02743-0) | IJCV 2026 | | |
| [ ] | [Real-IAD Variety](https://doi.org/10.1016/j.patcog.2026.113354) | PR 2026 | | |
| [ ] | [MeDS](https://arxiv.org/abs/2605.26676) | ICML 2026 | | |
| [ ] | [PADFormer](https://arxiv.org/abs/2608.04210) | ECCV 2026 | | |
| [ ] | [InCLAD](https://arxiv.org/abs/2610.15032) | NeurIPS 2026 | | |

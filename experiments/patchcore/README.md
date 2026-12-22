# PatchCore (CVPR 2022) — 로컬 공식 재현 및 통제 실험 검증

- **관련 논문 리뷰**: [`papers/00_baseline/01_PatchCore_CVPR2022.md`](../../papers/00_baseline/01_PatchCore_CVPR2022.md)
- **공식 코드**: [`amazon-science/patchcore-inspection`](https://github.com/amazon-science/patchcore-inspection)
- **목적**: PatchCore의 공식 메인 세팅을 로컬 환경에서 재현한 뒤, 논문 구조에서 도출된 **14가지 약점**을 **Tier 1(즉시 스트레스 테스트) · Tier 2(단일 변수 통제 실험) · Tier 3(MVTec LOCO 논리 이상 검증)**로 정량 확인한 기록.

---

## 1. 실험 환경 및 MVTec AD 15개 클래스 공식 베이스라인 재현

- **GPU**: NVIDIA GeForce RTX 4060 (8 GB VRAM)
- **SW**: Windows / Conda `practice` (Python 3.9.19, PyTorch 2.5.1+CUDA, `faiss-cpu` 1.13.0, `timm` 1.0.30)
- **메인 세팅**: `WideResNet-50`, `layer2 + layer3`, `resize=256 / crop=224`, `patchsize=3`, `coreset=10% (approx_greedy)`, `k=1`, `L2 distance`, `seed=0`

### 재현 성능 요약
- **Instance AUROC**: **0.9911** (논문 Table 1: `0.991` / 공식 스크립트: `0.992`)
- **Full Pixel AUROC**: **0.9811** (논문 Table 1: **`0.981`** — 소수점 셋째 자리까지 일치)
- **Anomaly Pixel AUROC**: **0.9735**

| 클래스 | Instance AUROC | Full Pixel AUROC | Anomaly Pixel AUROC | 클래스 | Instance AUROC | Full Pixel AUROC | Anomaly Pixel AUROC |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `bottle` | 1.000 | 0.985 | 0.980 | `pill` | 0.970 | 0.978 | 0.976 |
| `cable` | 0.997 | 0.984 | 0.975 | `screw` | 0.988 | 0.995 | 0.994 |
| `capsule` | 0.980 | 0.990 | 0.987 | `tile` | 0.988 | 0.958 | 0.942 |
| `carpet` | 0.986 | 0.991 | 0.988 | `toothbrush` | 1.000 | 0.986 | 0.980 |
| `grid` | 0.976 | 0.987 | 0.983 | `transistor` | 1.000 | 0.961 | 0.927 |
| `hazelnut` | 1.000 | 0.987 | 0.979 | `wood` | 0.990 | 0.950 | 0.936 |
| `leather` | 1.000 | 0.993 | 0.990 | `zipper` | 0.993 | 0.989 | 0.986 |
| `metal_nut` | 0.999 | 0.983 | 0.979 | **Mean** | **0.9911** | **0.9811** | **0.9735** |

![MVTec AD Baseline Reproduction](./assets/c1_baseline.png)

---

## 2. 14대 약점 가설 ↔ 실험 검증 총괄표

| # | 도출한 PatchCore 약점 | 검증 단계 | 검증 결과 | 핵심 실험 수치 요약 |
| :-: | :--- | :---: | :---: | :--- |
| **1** | 하이퍼파라미터 민감성 (도메인별 차이) | Tier 2 (Exp 4) | **완전 확인** | `screw`(오브젝트)는 `L1+2, p=1` 최고(`P-AP 0.613`), `tile`(텍스처)은 `p=5, c=1%` 최고(`FPR 0.0%`) — 최적점이 정반대 |
| **2** | 위치정보 부재 → 배치/개수 불량 (Logical AD) | Tier 3 (LOCO) | **완전 확인** | `screw_bag` Logical AUROC **0.569** (구조 0.834), `pushpins` **0.684** — DINOv2로 바꿔도 **0.492~0.588**로 해결 불가 |
| **3** | `max` 함수 남용 → 노이즈·오염 민감성 | Tier 1 + Tier 2 (Exp 1) | **완전 확인** | 점 노이즈 시 `bottle` FPR `0→40%` (`top-1%`는 `15%`). 학습셋 10% 오염 시 Greedy Coreset이 불량 패치를 **1.75배 우선 선택** → `I-AUC 0.978→0.707` |
| **4** | `L2` 거리 변별력 저하 | Tier 2 (Exp 2) | **조건부 확인** | `pill` 밝기 시프트에서 Cosine이 FPR **`100%→34.6%`** 방어. 단, `screw`에선 norm이 결함 정보라 Cosine이 오히려 하락(`0.977→0.893`) |
| **5** | 사전학습 데이터/방식 의존성 | Tier 2 (Exp 5) | **완전 확인** | DINOv2(SSL)는 조명/노이즈 시프트 압도(`tile` 전 조건 1.000/FPR 0%) vs `14×14` 패치 때문에 미세결함 `P-AP` 하락(`pill` -15.8%p) |
| **6** | 도메인 시프트 민감성 (조명·노이즈·블러) | Tier 1 | **완전 확인** | `screw`+노이즈에서 AUROC `0.988→0.968`로 멀쩡해 보여도 **고정 임계값 FPR `12.2%→100.0%`** 폭발 |
| **7** | 메모리 뱅크 크기에 따른 속도/메모리 병목 | Tier 1 + Tier 2 (Exp 3) | **완전 확인** | 뱅크 16k→25k→100k 증가 시 k-NN이 추론 시간 **62~71%** 점유, 448px에서 **0.70 FPS** 추락 |
| **8** | k-NN 검색에 따른 FPS 병목 | Tier 1 | **완전 확인** | RTX 4060 GPU 백본 `30~35 ms` vs FAISS k-NN `57~87 ms` → 최종 **8.1~11.2 FPS** |
| **9** | 오프라인 메모리 뱅크 갱신 시 분포·임계값 변화 | Tier 2 (Exp 6) | **완전 확인** | 시프트 정상 +20% 갱신 시 정상 점수 상승(FPR↑), 라벨 없는 불량 **2% 유입 시 미탐률(FNR) 2.7~3.5배↑** |
| **10** | 해상도 문제 (테스트 리사이즈 → 미세결함 소실) | Tier 2 (Exp 3) | **완전 확인** | `screw` 112→224→448px 시 `P-AP` **`0.156→0.433→0.616`** 폭등 (단 `pill`은 448px에서 오히려 `0.790→0.756` 하락) |
| **11** | 배경 구분 못함 (Background Distraction) | Tier 1 | **완전 확인** | 객체 무손상 + 외곽 8% 배경 노이즈만으로 `pill`/`screw` **AUROC `0.085` / FPR `100%`** 붕괴 |
| **12** | 가우시안 스무싱($\sigma=4$)의 미세결함 약화 | Tier 1 | **완전 확인** | 큰 결함(`pill`)엔 소폭 유리하나, 초미세 결함(`screw`)에선 `σ=4` 끄면(`g0`) `P-AP`가 **`0.4234→0.4417`**로 오히려 상승 |
| **13** | 회전에 약함 (Rotation Vulnerability) | Tier 1 + Tier 2 (Exp 5) | **완전 확인** | `rot_15°~90°`에서 `transistor`/`pill`/`screw` AUROC **0.38~0.81**, **FPR 90~100%**. DINOv2도 `rot_45°` **0.46~0.61**로 동일 붕괴 |
| **14** | 보간(Interpolation) 과다 (28×28→224×224) | Tier 1 | **확인** | `screw` `Pixel AUROC`는 **0.994**처럼 보이나 실제 정밀도 `Pixel AP`는 **0.423**에 불과 (28×28 격자 한계 + 업샘플링 블러) |

---

## 3. Tier 1. 재학습 없는 즉시 스트레스 테스트

### 3.1 속도 & 메모리 뱅크 프로파일링
| 클래스 | 메모리 뱅크 (패치 수 / 크기) | GPU 임베딩 (ms) | **FAISS k-NN (ms)** | 후처리 (ms) | 총 지연 / **FPS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bottle` | 16,385 (64.0 MB) | 30.8 | **57.4 (64.4%)** | 1.0 | 89.1 ms (**11.2 FPS**) |
| `transistor` | 16,699 (65.2 MB) | 34.3 | **58.5 (62.4%)** | 0.9 | 93.7 ms (**10.7 FPS**) |
| `pill` | 20,932 (81.8 MB) | 33.2 | **73.2 (68.2%)** | 0.9 | 107.4 ms (**9.3 FPS**) |
| `screw` | 25,088 (98.0 MB) | 35.2 | **87.2 (70.7%)** | 1.0 | 123.4 ms (**8.1 FPS**) |

![Speed and Memory Profiling](./assets/c2_speed.png)

### 3.2 도메인 시프트 & 고정 임계값 붕괴
| 클래스 | 조건 | I-AUROC | **FPR@$\tau_{\text{clean}}$** | F1@$\tau_{\text{clean}}$ |
| :--- | :--- | :---: | :---: | :---: |
| `screw` | Clean | 0.9877 | 12.2% | 0.975 |
| | `bright_up (+25%)` | 1.0000 | **24.4%** | 0.960 |
| | `blur (r=2.0)` | 0.9719 | **51.2%** | 0.915 |
| | `noise (std=0.05)` | **0.9680** | **100.0%** | 0.853 |
| `pill` | Clean | 0.9700 | 11.5% | 0.960 |
| | `bright_up (+25%)` | **0.9648** | **69.2%** | 0.937 |
| | `noise (std=0.05)` | 0.9214 | **69.2%** | 0.915 |

![Domain Shift and Threshold Drift](./assets/c4_shift.png)

### 3.3 회전 취약성 & 배경 오탐 & `max`/스무싱
| 클래스 | Clean I-AUROC | `rot_15°` (AUC / FPR) | `rot_45°` (AUC / FPR) | `rot_90°` (AUC / FPR) |
| :--- | :---: | :---: | :---: | :---: |
| `transistor` | 1.000 | **0.700** / 100% | **0.522** / 100% | **0.383** / 100% |
| `pill` | 0.970 | **0.809** / 100% | **0.515** / 100% | **0.704** / 100% |
| `screw` | 0.988 | **0.733** / 90.2% | **0.635** / 100% | **0.758** / 97.6% |
| `bottle` *(대칭)* | 1.000 | 1.000 / 0% | 0.996 / 30.0% | 0.996 / 25.0% |

![Rotation Vulnerability](./assets/c5_rot.png)
![Background Distraction](./assets/c3_bg.png)

- **점 노이즈 (`dust_dots`)**: `bottle`에서 `max`는 **FPR 40%**, `top-1%`는 **FPR 15%**로 방어. 단 `screw` 클린에서는 `top-1%`가 미세 결함 신호도 희석(FPR `12.2% → 17.1%`).
- **배경 오탐 (`bg_border_shift`)**: 외곽 8% 배경 노이즈만으로 `pill`/`screw` **AUROC 0.085, FPR 100%** 붕괴.
- **가우시안 스무싱($\sigma=4$)**: 초미세 결함 `screw`에서 `σ=4` 제거(`g0`) 시 `Pixel AP`가 **`0.4234 → 0.4417`**로 상승.

---

## 4. Tier 2. 단일 변수 통제 실험 (Controlled Ablations)

### Exp 1. 학습셋 오염 & Greedy Coreset 불량 편향 선택
| 클래스 | 오염 조건 | I-AUROC | P-AUROC | **정상 패치 선택률** | **혼입 불량 패치 선택률** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `screw` | Clean (0%) | 0.9776 | 0.9953 | 10.0% | — |
| | Overlap 10% | **0.7071** | **0.7750** | 9.77% | **12.26%** |
| `tile` | Clean (0%) | 0.9776 | 0.9711 | 10.0% | — |
| | Overlap 10% | **0.7179** | **0.8450** | 9.36% | **16.38%** *(1.75배)* |

![Noisy AD and Coreset Bias](./assets/c6_noisy.png)

### Exp 2. L2 vs Cosine 거리
| 클래스 | 조건 | L2 (I-AUC / P-AP / **FPR**) | Cosine (I-AUC / P-AP / **FPR**) |
| :--- | :--- | :---: | :---: |
| `pill` | Clean / Bright+25% | 0.967 / 0.791 / **30.8% → 100%** | **0.976** / 0.791 / **11.5% → 34.6%** |
| `screw` | Clean | **0.977 / 0.436 / 17.1%** | 0.893 / 0.317 / 53.7% *(악화)* |
| `tile` | Clean | **0.989** / 0.601 / **6.1%** | 0.954 / **0.621** / 12.1% |

### Exp 3. 해상도 스케일링 (112 / 224 / 320 / 448)
| 클래스 | 해상도 (격자) | I-AUROC | **Pixel AP** | 메모리 뱅크 패치 | **FPS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `screw` | 112px → 224px → 448px | 0.877 → 0.978 → **0.988** | **0.156 → 0.433 → 0.616** | 6k → 25k → **100k** | 60.9 → 8.5 → **0.70** |
| `pill` | 224px → 448px | 0.965 → 0.978 | **0.790 → 0.756** *(하락)* | 21k → 84k | 9.8 → **0.82** |

![Resolution Scaling](./assets/c7_res.png)

### Exp 4. 하이퍼파라미터 민감성 (`screw` vs `tile`)
| 설정 | `screw` (I-AUC / **P-AP** / FPR) | `tile` (I-AUC / **P-AP** / FPR) |
| :--- | :---: | :---: |
| 기본값 (`L2+3, p=3, 10%`) | 0.977 / 0.436 / 17.1% | 0.989 / 0.601 / 6.1% |
| `layer1+2` / `layer3+4` | **0.988 (0.613)** / **0.681 (0.028)** | 0.986 (0.608) / 0.982 (0.445) |
| `patchsize p=1` / `p=5` | 0.976 (**0.519**) / 0.915 (0.260) | 0.948 (0.497) / **0.987 (0.631, FPR 0%)** |
| `coreset 1%` | 0.948 / 0.423 / **34.2%** | **0.991** / 0.601 / **3.0%** |

![Hyperparameter Sensitivity](./assets/c8_hp.png)

### Exp 5. 사전학습 의존성 (`WR50 Supervised` vs `DINOv2-B/14 SSL`)
- **DINOv2 강점**: `tile` 전 조건(Clean/Bright/Noise) **I-AUROC 1.000 / FPR 0%**, `pill` 밝기 FPR `100% → 26.9%`.
- **DINOv2 한계**: `14×14` 패치 한계로 `pill` P-AP **-15.8%p**, `screw` P-AP **-9.9%p** 하락; `rot_45°`는 3종 모두 **0.46~0.61 (FPR 100%)**로 동일 붕괴.

![Backbone Comparison WR50 vs DINOv2](./assets/c9_backbone.png)

### Exp 6. 메모리 뱅크 갱신 드리프트 & 2% 자기오염
- `+20%` 시프트 정상 추가 갱신 시 정상 점수 상승(FPR `17.1%→22.0%`, `30.8%→34.6%`).
- 라벨 없는 불량 **2% 유입** 시 `screw` I-AUC `0.977→0.921` (**FNR 1.7%→5.9%, 3.5배↑**), `pill` I-AUC `0.967→0.933` (**FNR 2.1%→5.7%, 2.7배↑**).

---

## 5. Tier 3. MVTec LOCO 논리적 이상(Logical Anomaly) 검증

| 카테고리 | 모델 | Structural AUROC | **Logical AUROC** | Mean AUROC |
| :--- | :--- | :---: | :---: | :---: |
| **`screw_bag`** | **PatchCore (WR50)** | **0.8336** | **0.5692** | 0.7014 |
| | **DINOv2 패치 토큰** | 0.7941 | **0.5695** | 0.6818 |
| | **DINOv2 전역 `[CLS]`** | 0.6955 | **0.5877** | 0.6416 |
| **`pushpins`** | **PatchCore (WR50)** | **0.7959** | **0.6844** | 0.7402 |
| | **DINOv2 패치 토큰** | 0.6875 | **0.4919** | 0.5897 |
| | **DINOv2 전역 `[CLS]`** | 0.6287 | **0.5556** | 0.5921 |

![MVTec LOCO Structural vs Logical](./assets/c10_loco.png)

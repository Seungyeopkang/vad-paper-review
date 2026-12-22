# PatchCore (CVPR 2022) — 논문 리뷰 및 로컬 실험 검증

## 1. Paper Info
- **Title**: *Towards Total Recall in Industrial Anomaly Detection*
- **Authors**: Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler
- **Venue / Year**: CVPR 2022
- **Link**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | [Official Code (`amazon-science/patchcore-inspection`)](https://github.com/amazon-science/patchcore-inspection)
- **Lineage**: `0. Baseline`

---

## 2. 문제 정의 (Problem Statement)
- **해결하려는 핵심 문제**: 산업 현장의 콜드 스타트(Cold-Start) 환경에서 **정상 이미지만을 사용해** 미세 결함까지 놓치지 않고(**Total Recall**) 탐지·위치화(Localization)하는 비지도 이상치 탐지(UAD).
- **기존 방법론의 한계**:
  - 재구성 기반(AE/VAE/GAN) 방법론은 정상 패턴을 과일반화해 결함까지 복원해버리는 한계가 존재.
  - 기존 임베딩 기반 방법론(SPADE, PaDiM 등)은 ImageNet 분류 작업에 편향된 깊은(Deep) 레이어 특징을 그대로 사용하거나, 추론 시 모든 정상 패치와의 거리 계산으로 인해 메모리·연산 비용이 과도함.
- **핵심 아이디어 요약**: ImageNet 사전학습 백본의 **중간 계층(`layer2 + layer3`) 지역 패치 특징**을 추출해 도메인 편향을 피하고, **Approximate Greedy Coreset Subsampling**으로 정상 특징 분포의 경계를 유지한 채 메모리 뱅크를 압축한 뒤, **재가중치(Re-weighting)된 k-NN 거리**로 이상 점수를 산출함.

---

## 3. 핵심 방법론 (Method — 동작 원리 단계별 정리)

### Step 1. Locally-Aware Patch Features (`layer2 + layer3` & Adaptive Avg Pooling)
- 사전학습된 CNN(기본 `WideResNet-50`)을 고정(Frozen)하고, 입력 이미지(`224×224`)로부터 **중간 해상도 계층인 `layer2`(`28×28`, 512ch)와 `layer3`(`14×14`, 1024ch)** 피처 맵을 추출함.
  - 너무 얕은 층(`layer1`)은 저수준 노이즈에 민감하고, 너무 깊은 층(`layer4`)은 ImageNet 클래스 의미론에 과적합되어 산업 결함에 부적합하기 때문.
- 각 위치의 피처가 단일 픽셀이 아닌 **지역적 문맥(Local Neighborhood)**을 담도록 `patchsize=3`, `stride=1`의 **Adaptive Average Pooling**을 적용해 주변 패치 정보를 집약함.
- `layer3` 피처를 `28×28`로 이중선형 보간(Bilinear Interpolation) 후 `layer2`와 채널 결합 및 차원 축소(Adaptive Avg Pooling으로 1024차원 정렬)하여 이미지당 **`28×28 = 784`개의 1024차원 지역 패치 임베딩**을 구성함.

### Step 2. Approximate Greedy Coreset Subsampling (Minimax $k$-Center & JL Random Projection)
- 전체 학습 이미지의 모든 패치를 저장하면 추론 시 탐색 비용과 메모리가 선형으로 폭증하므로, 정상 피처 공간의 **다양성과 외곽 경계(Rare Nominal Cases)**를 최대한 보존하는 **Coreset Subsampling**을 수행함.
- **Minimax Facility Location ($k$-Center Greedy)**: 현재 선택된 코어셋 집합 $\mathcal{M}_C$로부터 **가장 멀리 떨어진(최대 최소 거리)** 패치를 반복적으로 선택:
  $$m^* = \arg\max_{m \in \mathcal{M} \setminus \mathcal{M}_C} \min_{n \in \mathcal{M}_C} \| m - n \|_2$$
- 고차원(1024D) 거리 계산의 병목을 줄이기 위해 **Johnson–Lindenstrauss (JL) 무작위 선형 투영**($1024 \rightarrow 128$차원)으로 L2 거리 관계를 근사 보존한 상태에서 Greedy Coreset(기본 10% 또는 1%)을 고속 구축함.

### Step 3. Anomaly Detection & Localization (`max` + $b=9$ Softmax Re-weighting + $28\times28 \rightarrow 224\times224$ Smoothing)
- 테스트 이미지의 각 패치 특징 $p \in \mathcal{P}(x^{\text{test}})$에 대해 메모리 뱅크 $\mathcal{M}_C$ 내 최근접 이웃($k=1$)과의 L2 거리를 계산하고, 가장 이상도가 높은 **최대 거리 패치(`max`)** $m^{\text{test},*}$와 그 최근접 정상 패치 $m^*$를 찾음.
- **이웃 기반 재가중치(Neighborhood-aware Re-weighting)**: $m^*$ 주변의 $b=9$개 최근접 이웃들이 모두 멀리 떨어져 있을수록 실제 이상일 가능성이 높으므로 Softmax 기반 가중치로 이미지 단위 이상 점수 $s$를 보정함:
  $$s = \left( 1 - \frac{\exp \| m^{\text{test},*} - m^* \|_2}{\sum_{m \in \mathcal{N}_b(m^*)} \exp \| m^{\text{test},*} - m \|_2} \right) \cdot \| m^{\text{test},*} - m^* \|_2$$
- **픽셀 단위 이상 맵(Anomaly Map)**: `28×28` 격자별 패치 거리 맵을 입력 해상도(`224×224`)로 **이중선형 보간(Bilinear Upsampling)**한 뒤, 격자 아티팩트를 완화하기 위해 **$\sigma=4$ 가우시안 스무싱(Gaussian Smoothing)**을 적용함.

---

## 4. 깔고 있는 가정 & 원리적 한계 (Assumptions & Limitations)

PatchCore의 구조적 설계는 다음 **14가지 암묵적 가정 및 원리적 약점**을 내포하고 있으며, 아래 5절에서 단일 변수 통제 실험을 통해 실증적으로 검증됨:

1. **하이퍼파라미터 도메인 불변 가정 (약점 #1)**: 고정된 계층(`layer2+3`), 패치 크기(`p=3`), 코어셋 비율(`10%`)이 오브젝트와 텍스처 도메인 모두에 최선이라 가정.
2. **위치 정보 배제 / 전역 논리 부재 (약점 #2)**: 패치를 좌표 없이 독립 집합(Bag-of-Patches)으로 취급하므로 개수·배치·조합 규칙(Logical AD)을 판별 불가.
3. **학습셋 무결성 및 `max` 풀링의 무노이즈 가정 (약점 #3)**: 학습 데이터에 불량 샘플이 0%이며 테스트 시 점 노이즈가 없다고 가정; Greedy Coreset은 이상치를 우선 선택하고 `max`는 단일 오탐 패치에 취약.
4. **등방성 L2 거리 충분성 가정 (약점 #4)**: 피처 크기(norm) 변화와 의미적 결함이 비례한다고 가정하나, 조명 시프트 시 norm 스케일 변화로 L2 거리가 붕괴할 수 있음.
5. **ImageNet 지도학습 백본 의존성 (약점 #5)**: ImageNet 분류 사전학습(`WideResNet-50`) 특징이 산업 도메인 시프트에서도 유지된다고 가정.
6. **테스트 도메인 정상성(Stationarity) 가정 (약점 #6)**: 조명·블러·센서 노이즈 변화 시 AUROC 순위는 유지되더라도 고정 운영 임계값($\tau_{\text{clean}}$) 기준 FPR이 폭발함.
7. **메모리 뱅크 크기 확장성 한계 (약점 #7)**: 고해상도 또는 다중 클래스 확장 시 패치 수가 급증해 메모리 및 k-NN 탐색 비용이 선형 증가.
8. **실시간 k-NN 검색 병목 (약점 #8)**: 매 추론마다 수만 개 코어셋 벡터와의 k-NN 탐색이 전체 지연 시간의 대부분을 점유해 실시간(30+ FPS) 라인 적용이 어려움.
9. **오프라인 정적 메모리 뱅크 가정 (약점 #9)**: 온라인 분포 적응을 위해 정상 샘플을 추가하거나 소량의 미라벨 불량이 유입될 경우 임계값 드리프트 및 자기오염(Memory Poisoning) 발생.
10. **고정 저해상도 입력 리사이즈 한계 (약점 #10)**: `224×224` 리사이즈로 초미세 결함이 소실되며, 해상도를 키우면 FPS가 급락함.
11. **배경 분리 부재 (약점 #11)**: 전경 객체 마스크 없이 배경 패치까지 메모리 뱅크에 포함하여 외곽 배경 변화만으로 오탐이 발생함.
12. **일률적 가우시안 스무싱($\sigma=4$)의 트레이드오프 (약점 #12)**: $\sigma=4$ 블러가 큰 결함의 격자 노이즈를 줄여주나 초미세 결함 신호를 희석시킴.
13. **회전 정렬(Pose Alignment) 가정 (약점 #13)**: 사전학습 백본과 패치 매칭이 회전 불변성을 갖지 못해 각도 편차 발생 시 급격히 붕괴함.
14. **저해상도 격자 보간($28\times28 \rightarrow 224\times224$)의 정밀도 착시 (약점 #14)**: `Pixel AUROC`는 높게 측정되나 실제 픽셀 정밀도(`Pixel AP`)는 8배 업샘플링 블러로 인해 크게 낮음.

---

## 5. 실험 검증 / 메모 (Empirical Verification & Notes)

> **목적**: 공식 코드([`amazon-science/patchcore-inspection`](https://github.com/amazon-science/patchcore-inspection)) 기반으로 MVTec AD 공식 베이스라인을 재현한 뒤, 위 **14가지 구조적 약점**을 **Tier 1(즉시 스트레스 테스트) · Tier 2(단일 변수 통제 실험) · Tier 3(MVTec LOCO 논리 이상 검증)**로 정량 검증한 결과입니다.

### 5.1 실험 환경 및 MVTec AD 15개 클래스 공식 베이스라인 재현
- **GPU**: NVIDIA GeForce RTX 4060 (8 GB VRAM)
- **SW**: Windows / Conda `practice` (Python 3.9.19, PyTorch 2.5.1+CUDA, `faiss-cpu` 1.13.0, `timm` 1.0.30)
- **코드**: 공식 레포지토리 `amazon-science/patchcore-inspection` (`mvtec.py`의 `transform_mean`/`transform_std` 누락 및 Windows 경로 구분자 2줄 보완)
- **메인 세팅**: `WideResNet-50`, `layer2 + layer3`, `resize=256 / crop=224`, `patchsize=3`, `coreset=10% (approx_greedy)`, `k=1`, `L2 distance`, `seed=0`

#### 재현 성능 요약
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

### 5.2 14대 약점 가설 ↔ 실험 검증 총괄표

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

### 5.3 Tier 1. 재학습 없는 즉시 스트레스 테스트 상세 결과
> 저장된 공식 PatchCore 모델(`IM224_WR50_L2-3_P01`)을 그대로 불러와 `bottle`, `pill`, `screw`, `transistor` 4개 클래스에 6가지 교란/분석 적용.

#### (1) 속도 & 메모리 뱅크 프로파일링 (약점 #7, #8)
| 클래스 | 메모리 뱅크 (패치 수 / 크기) | GPU 임베딩 (ms) | **FAISS k-NN (ms)** | 후처리 (ms) | 총 지연 / **FPS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bottle` | 16,385 (64.0 MB) | 30.8 | **57.4 (64.4%)** | 1.0 | 89.1 ms (**11.2 FPS**) |
| `transistor` | 16,699 (65.2 MB) | 34.3 | **58.5 (62.4%)** | 0.9 | 93.7 ms (**10.7 FPS**) |
| `pill` | 20,932 (81.8 MB) | 33.2 | **73.2 (68.2%)** | 0.9 | 107.4 ms (**9.3 FPS**) |
| `screw` | 25,088 (98.0 MB) | 35.2 | **87.2 (70.7%)** | 1.0 | 123.4 ms (**8.1 FPS**) |

![Speed and Memory Profiling](./assets/c2_speed.png)

#### (2) 도메인 시프트 & 고정 임계값(Threshold) 붕괴 (약점 #6, #9)
*(클린 테스트셋 F1 최적 임계값 $\tau_{\text{clean}}$을 고정한 상태에서 시프트 도메인에 적용)*

| 클래스 | 조건 | I-AUROC | **FPR@$\tau_{\text{clean}}$** | F1@$\tau_{\text{clean}}$ | 핵심 해석 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `screw` | Clean | 0.9877 | 12.2% | 0.975 | 기준선 |
| | `bright_up (+25%)` | 1.0000 | **24.4%** | 0.960 | AUROC 1.0인데 오탐 2배 |
| | `blur (r=2.0)` | 0.9719 | **51.2%** | 0.915 | 정상 절반 이상 오탐 |
| | `noise (std=0.05)` | **0.9680** | **100.0%** | 0.853 | **AUROC의 착시**: 0.97처럼 보이나 정상 100% 오탐 |
| `pill` | Clean | 0.9700 | 11.5% | 0.960 | 기준선 |
| | `bright_up (+25%)` | **0.9648** | **69.2%** | 0.937 | AUROC 변화 -0.005인데 오탐 6배 폭증 |
| | `noise (std=0.05)` | 0.9214 | **69.2%** | 0.915 | 심각한 임계값 드리프트 |

![Domain Shift and Threshold Drift](./assets/c4_shift.png)

#### (3) 회전 취약성 (약점 #13)
| 클래스 | Clean I-AUROC | `rot_15°` (AUC / FPR) | `rot_45°` (AUC / FPR) | `rot_90°` (AUC / FPR) |
| :--- | :---: | :---: | :---: | :---: |
| `transistor` | 1.000 | **0.700** / 100% | **0.522** / 100% | **0.383** / 100% |
| `pill` | 0.970 | **0.809** / 100% | **0.515** / 100% | **0.704** / 100% |
| `screw` | 0.988 | **0.733** / 90.2% | **0.635** / 100% | **0.758** / 97.6% |
| `bottle` *(원형 대칭)* | 1.000 | 1.000 / 0% | 0.996 / 30.0% | 0.996 / 25.0% |

![Rotation Vulnerability](./assets/c5_rot.png)

#### (4) `max` 노이즈 민감성(약점 #3) · 배경 오탐(약점 #11) · 스무싱/보간(약점 #12, #14)
- **점 노이즈 (`dust_dots`, 정상 이미지에만 4×4 점 3개 추가)**:
  - `bottle`: `max`는 **FPR 0% → 40.0%** (`AUC 0.983`) / `top-1% mean`은 **FPR 15.0%** (`AUC 0.998`)로 방어.
  - `transistor`: `max` **FPR 6.7%** (`F1 0.952`) / `top-1% mean` **FPR 1.7%** (`F1 0.988`).
  - *트레이드오프*: 극소형 결함인 `screw`에서는 클린 상태에서 `top-1%` 적용 시 미세 결함 점수도 같이 희석되어 클린 FPR이 `12.2% → 17.1%`로 소폭 악화.
- **배경 오탐 (`bg_border_shift`, 객체 무손상 + 외곽 테두리 8%만 노이즈)**:
  - `pill`: **I-AUROC `0.970 → 0.0848`, FPR 100%**
  - `screw`: **I-AUROC `0.988 → 0.0869`, FPR 100%**
  - `transistor`: **FPR `0% → 60.0%`**, F1 `1.000 → 0.690`
- **가우시안 스무싱($\sigma=4$) & 보간 (`Pixel AUROC` vs `Pixel AP`)**:
  - `screw` (초미세 결함): `bilinear+g4` (`P-AUC 0.9942`, **`P-AP 0.4234`**) → `bilinear+g0` (`P-AUC 0.9943`, **`P-AP 0.4417`**, 스무싱 제거 시 오히려 상승!) → `nearest+g0` (`P-AP 0.4091`).
  - `bottle`: `g4` (`P-AP 0.8087`) < `g0` (**`P-AP 0.8103`**).
  - `pill` / `transistor` (큰 결함): `g4`가 격자 노이즈를 눌러줘 `P-AP` 소폭 상승 (`pill` `0.774→0.789`, `transistor` `0.671→0.684`).

![Background Distraction and Smoothing](./assets/c3_bg.png)

---

### 5.4 Tier 2. 단일 변수 통제 실험 (Controlled Ablations) 상세 결과
> 공식 베이스라인(`WR50, L2+3, 224px, p=3, c=10%, L2`)에서 **단 하나의 변수만 변경**해 인과 효과를 분리 측정.

#### Exp 1. 학습 데이터 오염(Noisy AD) & Greedy Coreset의 불량 편향 선택 (약점 #3)
| 클래스 | 오염 조건 | I-AUROC | P-AUROC | **정상 패치 선택률** | **혼입 불량 패치 선택률** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `screw` | Clean (0%) | 0.9776 | 0.9953 | 10.0% | — |
| | Disjoint 10% | 0.9756 | 0.9946 | 9.78% | **12.24%** *(1.25배)* |
| | **Overlap 10%** | **0.7071** | **0.7750** | 9.77% | **12.26%** |
| `tile` | Clean (0%) | 0.9776 | 0.9711 | 10.0% | — |
| | Disjoint 10% | 0.9755 | 0.9602 | 9.61% | **13.91%** *(1.45배)* |
| | **Overlap 10%** | **0.7179** | **0.8450** | 9.36% | **16.38%** *(1.75배!)* |

- **메커니즘 증명**: $k$-center Greedy Coreset이 가장 먼 아웃라이어를 우선 선택하므로, 불량 이미지의 결함 패치가 정상보다 최대 **1.75배 높은 비율**로 메모리 뱅크에 등록되어 탐지 성능이 붕괴함.

![Noisy AD and Coreset Bias](./assets/c6_noisy.png)

#### Exp 2. L2 거리 vs Cosine 거리 (동일 WR50 특징, 약점 #4)
| 클래스 | 조건 | L2 (I-AUC / P-AP / **FPR**) | Cosine (I-AUC / P-AP / **FPR**) |
| :--- | :--- | :---: | :---: |
| `pill` | Clean | 0.967 / 0.791 / 30.8% | **0.976** / 0.791 / **11.5%** |
| | **Bright +25%** | 0.962 / 0.786 / **100.0%** | **0.980** / **0.791** / **34.6%** |
| `screw` | Clean | **0.977 / 0.436 / 17.1%** | 0.893 / 0.317 / 53.7% *(악화)* |
| `tile` | Clean | **0.989** / 0.601 / **6.1%** | 0.954 / **0.621** / 12.1% |

- **발견**: 조명 변화(피처 norm 스케일 이동)가 큰 `pill`에선 Cosine이 유리하지만, 금속 미세결함(`screw`)에선 피처 크기(norm) 자체가 결함 강도 정보라 단순 L2-정규화가 오히려 변별력을 해침.

#### Exp 3. 해상도 스케일링 (112 / 224 / 320 / 448, 약점 #7, #10)
| 클래스 | 해상도 (격자) | I-AUROC | **Pixel AP** | 메모리 뱅크 패치 | **FPS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `screw` *(초미세)* | 112px (14×14) | 0.8766 | **0.1560** | 6,272 | 60.85 |
| | 224px (28×28) | 0.9777 | **0.4330** | 25,088 | 8.54 |
| | 320px (40×40) | 0.9824 | **0.5588** | 51,200 | 2.46 |
| | 448px (56×56) | **0.9879** | **0.6162** *(+18.3%p)* | **100,352** | **0.70** *(12배↓)* |
| `pill` *(큰 결함)* | 224px (28×28) | 0.9645 | **0.7904** *(정점)* | 20,932 | 9.80 |
| | 448px (56×56) | **0.9776** | 0.7560 *(오히려 하락)* | 83,731 | **0.82** |

![Resolution Scaling](./assets/c7_res.png)

#### Exp 4. 하이퍼파라미터 민감성 (`screw` 오브젝트 vs `tile` 텍스처, 약점 #1)
| 설정 (단일 변수 변경) | `screw` (I-AUC / **P-AP** / FPR) | `tile` (I-AUC / **P-AP** / FPR) |
| :--- | :---: | :---: |
| 기본값 (`L2+3, p=3, 10%`) | 0.977 / 0.436 / 17.1% | 0.989 / 0.601 / 6.1% |
| `layer1+2` *(얕은 층)* | **0.988 / 0.613** / 14.6% | 0.986 / 0.608 / 6.1% |
| `layer3+4` *(깊은 층)* | **0.681 / 0.028** / 92.7% *(붕괴)* | 0.982 / 0.445 / 3.0% |
| `patchsize p=1` | 0.976 / **0.519 / 7.3%** *(유리)* | **0.948 / 0.497** / 15.2% *(불리)* |
| `patchsize p=5` | **0.915 / 0.260** / 36.6% *(불리)* | 0.987 / **0.631 / 0.0%** *(최고)* |
| `coreset 1%` | **0.948** / 0.423 / **34.2%** *(악화)* | **0.991** / 0.601 / **3.0%** *(개선)* |

![Hyperparameter Sensitivity](./assets/c8_hp.png)

#### Exp 5. 사전학습 방식 의존성 (`WR50 Supervised` vs `DINOv2-B/14 SSL`, 약점 #5)
| 클래스 | 조건 | WR50 (I-AUC / **P-AP** / **FPR**) | DINOv2-B/14 (I-AUC / **P-AP** / **FPR**) |
| :--- | :--- | :---: | :---: |
| `tile` | Clean / Bright+25% / Noise | 0.989 / 0.601 / 6%→**36%**→9% | **1.000 / 1.000 / 1.000** (**FPR 전부 0.0%**) |
| `pill` | Clean | 0.967 / **0.791** / 30.8% | **0.976** / **0.633** *(-15.8%p)* / 34.6% |
| | Bright+25% / Noise | FPR **100% / 88.5%** | FPR **26.9% / 38.5%** *(압도적 강건성)* |
| `screw` | Clean | **0.977 / 0.436** | **0.926 / 0.337** *(미세결함 약화)* |
| **3종 전체** | **`rot_45°`** | AUC 0.49~0.63 / **FPR 100%** | AUC **0.46~0.61** / **FPR 100%** *(동일 붕괴)* |

![Backbone Comparison WR50 vs DINOv2](./assets/c9_backbone.png)

#### Exp 6. 메모리 뱅크 갱신 시 분포·임계값 드리프트 & 2% 자기오염 (약점 #9)
| 클래스 | 상태 (고정 임계값 유지) | I-AUROC | FPR | **미탐률 FNR** | 정상 평균 점수 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `screw` | v1: 초기 정적 뱅크 | 0.9772 | 17.1% | 1.7% | 1.1818 |
| | v2: +20% 시프트 정상 추가 갱신 | 0.9811 | **22.0%** | 0.0% | **1.2029** *(↑)* |
| | **v3: +라벨 없는 불량 2% 유입** | **0.9207** | 22.0% | **5.9%** *(3.5배↑)* | 1.2078 |
| `pill` | v1: 초기 정적 뱅크 | 0.9670 | 30.8% | 2.1% | 1.4609 |
| | v2: +20% 시프트 정상 추가 갱신 | 0.9656 | **34.6%** | 2.1% | **1.4777** *(↑)* |
| | **v3: +라벨 없는 불량 2% 유입** | **0.9329** | 30.8% | **5.7%** *(2.7배↑)* | 1.4734 |

---

### 5.5 Tier 3. MVTec LOCO 논리적 이상(Logical Anomaly) 검증 (약점 #2)
> `MVTec LOCO AD`의 대표 논리 결함 카테고리 `screw_bag`(783장), `pushpins`(758장)에서 `Structural` vs `Logical` AUROC 분리 측정.

| 카테고리 | 모델 | Structural AUROC | **Logical AUROC** | Mean AUROC | 정상 평균 vs 논리불량 평균 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`screw_bag`** *(나사 개수·길이 조합)* | **PatchCore (WR50)** | **0.8336** | **0.5692** *(랜덤 수준)* | 0.7014 | 2.039 vs **2.057** |
| | **DINOv2 패치 토큰** | 0.7941 | **0.5695** *(개선 0)* | 0.6818 | 0.210 vs 0.220 |
| | **DINOv2 전역 `[CLS]`** | 0.6955 | **0.5877** *(여전히 붕괴)* | 0.6416 | 0.047 vs 0.052 |
| **`pushpins`** *(칸별 압정 개수·배치)* | **PatchCore (WR50)** | **0.7959** | **0.6844** | 0.7402 | 1.735 vs 1.860 |
| | **DINOv2 패치 토큰** | 0.6875 | **0.4919** *(랜덤 이하)* | 0.5897 | 0.163 vs **0.160** |
| | **DINOv2 전역 `[CLS]`** | 0.6287 | **0.5556** *(여전히 붕괴)* | 0.5921 | 0.015 vs 0.030 |

![MVTec LOCO Logical Anomaly Verification](./assets/c10_loco.png)

- **핵심 결론**: 위치 정보와 전역 관계가 없는 PatchCore는 논리적 이상에서 완전히 실패할 뿐만 아니라, **단순히 백본을 DINOv2(ViT)로 교체하거나 전역 `[CLS]` 토큰을 써도 이산적 개수·배치 규칙 위반은 전혀 해결되지 않음**을 직접 확인함.

---

### 5.6 종합 결론 및 후속 문헌 조사의 방향성
1. **실증된 베이스라인 병목(Verified Baseline Bottlenecks)**: 위 결과는 단일 변수 통제 실험을 통해 확인된 **표준 베이스라인(PatchCore) 자체의 원리적 병목**입니다. 특히 **(a) AUROC 착시와 고정 임계값 FPR 붕괴**, **(b) DINOv2의 시프트 강건성 대 미세결함·회전·논리 결함 한계**, **(c) 도메인별 상반된 최적 하이퍼파라미터·거리 척도**는 단순 파라미터 튜닝으로 해결되지 않음을 시사합니다.
2. **후속 최상위 문헌 서베이 동기**: 이러한 베이스라인 병목 중 어떤 문제들이 2023~2026년 최상위 학회 논문들(5대 계보: Adaptation, Unified/Efficiency, Logical AD, Foundation/Few-shot, Practical AD)에 의해 이미 해결되었고, **여전히 미해결 상태로 남아 있는 진짜 연구 공백(True Open Research Gaps)**이 무엇인지 규명하기 위해 후속 논문 리뷰를 진행합니다.

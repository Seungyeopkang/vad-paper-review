# PatchCore (CVPR 2022)

## 1. Paper Info
- **Title**: *Towards Total Recall in Industrial Anomaly Detection*
- **Authors**: Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler
- **Venue / Year**: CVPR 2022
- **Link**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | [Official Code](https://github.com/amazon-science/patchcore-inspection)
- **Lineage**: `0. Baseline`

---

## 2. 문제 정의 (Problem Statement)
- **해결하려는 핵심 문제**: 산업 현장의 콜드 스타트(Cold-Start) 환경에서 **정상 이미지만으로** 미세 결함까지 놓치지 않고(**Total Recall**) 탐지·위치화(Localization)하는 비지도 이상치 탐지(UAD).
- **기존 방법론의 한계**:
  - 재구성 기반(AE/VAE/GAN)은 정상 패턴 과일반화로 결함까지 복원해 버리는 문제 발생.
  - 기존 임베딩 기반(SPADE, PaDiM 등)은 ImageNet 분류에 편향된 깊은(Deep) 계층을 쓰거나, 전체 패치 전수 비교로 인해 메모리·속도 병목이 심각.
- **핵심 아이디어 요약**: 사전학습 CNN의 **중간 계층(`layer2+3`) 지역 패치 특징**으로 도메인 편향을 피하고, **Approximate Greedy Coreset**으로 정상 분포의 경계를 유지하며 메모리 뱅크를 압축한 뒤, **이웃 재가중치(Re-weighting)된 k-NN 거리**로 이상을 판별.

---

## 3. 핵심 방법론 (Method — 동작 원리)

### Step 1. Locally-Aware Patch Features (`layer2 + layer3` & Adaptive Avg Pooling)
- 사전학습 CNN(`WideResNet-50`)을 동결(Freeze)하고, 중간 계층인 **`layer2`(28×28)**와 **`layer3`(14×14)** 특징 맵을 추출.
  - 앞단(`layer1`)은 저수준 노이즈에 민감하고 의미 정보가 부족하며, 뒷단(`layer4`)은 ImageNet 분류 편향이 강하고 해상도가 낮아 국소 결함이 소실되기 때문.
- 각 패치에 $p \times p$ (`patchsize=3`) **Adaptive Average Pooling**을 적용해 해상도는 유지하면서 주변 국소 문맥(Local Neighborhood)을 반영.
- `layer3`를 `28×28`로 이중선형 보간(Bilinear Interpolation)해 `layer2`와 채널 결합(concat) 및 차원 정렬(`1024D`) 후, 모든 정상 이미지 패치를 flatten하여 메모리 뱅크 $\mathcal{M}$에 적재.

### Step 2. Approximate Greedy Coreset Subsampling (메모리 뱅크 압축)
- 전체 정상 패치(수십만 개)를 그대로 쓰면 추론 시 k-NN 연산이 과도하므로, **정상 특징 공간의 범위(커버리지)는 유지하되 패치 개수만 1~10%로 축소**.
- **이론적 목표 (Minimax $k$-Center)**: 모든 정상 패치를 덮는 최대 반지름을 최소화하는 대표 집합 $\mathcal{M}_C$ 탐색 (NP-hard):
  $$\mathcal{M}_C^* = \arg\min_{\mathcal{M}_C \subset \mathcal{M}} \max_{m \in \mathcal{M}} \min_{m_c \in \mathcal{M}_C} \| m - m_c \|_2$$
- **실제 근사 구현**:
  1. **Iterative Greedy Approximation**: 소수의 무작위 초기 앵커로 거리를 초기화한 뒤, 현재 대표 집합으로부터 가장 먼 패치 1개씩을 반복 추가.
  2. **Random Linear Projection**: Johnson–Lindenstrauss 정리에 따라 대표 인덱스 선택 과정에서만 차원을 축소(`1024 → 128D`)해 고속화 (최종 저장은 원본 `1024D`).

### Step 3. Anomaly Detection & Segmentation
- **최대 거리 패치 탐색(`max`)**: 테스트 이미지의 각 패치마다 메모리 뱅크 $\mathcal{M}_C$에서 가장 가까운 정상 패치 $m^*$와의 L2 거리를 구하고, 그중 거리가 가장 큰 패치 $m^{\text{test},*}$를 대표 이상 패치로 선정 ($s^* = \|m^{\text{test},*} - m^*\|_2$).
- **이웃 기반 점수 보정 (Re-weighting)**: $m^*$ 주변 $b=9$개 정상 이웃 $\mathcal{N}_b(m^*)$과의 거리를 함께 비교해, 다른 정상 이웃들과도 거리가 비슷하면 점수를 완화하고 나머지 이웃들과도 멀면 점수를 유지하여 노이즈 오탐을 억제:
  $$s = \left( 1 - \frac{\exp \| m^{\text{test},*} - m^* \|_2}{\sum_{m \in \mathcal{N}_b(m^*)} \exp \| m^{\text{test},*} - m \|_2} \right) \cdot s^*$$
- **위치 파악 (Segmentation)**: `28×28` 패치 거리 맵을 `224×224`로 이중선형 보간 후 가우시안 스무싱($\sigma=4$) 적용.

---

## 4. 깔고 있는 가정 & 원리적 한계 (Assumptions & Limitations)

1. **Bag-of-Patches (위치·관계 정보 배제)**: 패치 좌표를 버리고 독립 집합으로 취급 → 개수·배치·조합 규칙 위반(Logical Anomaly) 탐지 불가.
2. **학습셋 100% 무결성 & 정적 오프라인 가정**: Greedy k-Center는 아웃라이어를 우선 선택하므로 학습셋 오염(Noisy AD)이나 온라인 갱신 시 자기오염(Memory Poisoning)에 취약.
3. **도메인 정상성(Stationarity) & 고정 임계값 가정**: 조명·노이즈·블러 시프트 시 AUROC 순위는 유지되더라도 고정 운영 임계값 기준 오탐률(FPR)이 폭발.
4. **고정 자세(Pose Alignment) & 전경 분리 부재**: 회전 불변성이 없고 배경 패치까지 메모리에 저장해 회전 및 배경 변화에 취약.
5. **표현·거리·해상도·후처리의 고정성**: ImageNet 지도학습 백본, 등방성 L2 거리, `224×224` 리사이즈, `max` 스코어링, 과도한 보간 및 $\sigma=4$ 스무싱, 도메인별 고정 하이퍼파라미터(`layer`, `p`, `coreset`) 의존.
6. **k-NN 메모리/속도 확장성 한계**: 해상도·데이터 규모 증가 시 메모리 뱅크 크기와 k-NN 탐색 비용이 선형 폭증.

---

## 5. 메모 & 관련 실험 (Notes & Links)
- **주요 벤치마크 성능 (논문 기준)**: MVTec AD Image AUROC `99.1%`, Pixel AUROC `98.1%`, PRO `94.4%`
- **직접 수행한 로컬 재현 및 14대 약점 통제 실험**: 👉 [`experiments/patchcore/README.md`](../../experiments/patchcore/README.md)
- **후속 논문 연결**:
  - 메모리 뱅크/k-NN 병목 탈피 → `SimpleNet (CVPR'23)`, `EfficientAD (WACV'24)`, `GLASS (ECCV'24)`
  - 오염(Noisy) 대응 → `SoftPatch (NeurIPS'22)`, `FUN-AD (WACV'25)`, `TailedCore (CVPR'25)`
  - 다중 클래스 통합 & 복원 전환 → `UniAD (NeurIPS'22)`, `Dinomaly (CVPR'25)`, `INP-Former (CVPR'25)`
  - 논리적 이상(Logical AD) → `GCAD (IJCV'22)`, `PSAD (AAAI'24)`, `SALAD (ICCV'25)`, `LogiCo (ECCV'26)`

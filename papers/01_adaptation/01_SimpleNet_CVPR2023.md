# SimpleNet (CVPR 2023)

## 1. Paper Info
- **Title**: *SimpleNet: A Simple Network for Image Anomaly Detection and Localization*
- **Authors**: Zhikang Liu, Yiming Zhou, Yuansheng Xu, Zilei Wang
- **Venue / Year**: CVPR 2023
- **Link**: [arXiv / Paper](https://arxiv.org/abs/2303.15140) | [Official Code](https://github.com/DonaldRR/SimpleNet)
- **Lineage**: `1. Feature Adaptation, Synthesis & Cross-Domain`

---

## 2. 문제 정의 (Problem Statement)
- **해결하려는 핵심 문제**: 기존 UAD 방법론들의 구조적 한계(과일반화, 이미지 공간 합성의 도메인 갭, 메모리 뱅크의 속도·메모리 병목)를 단순하고 빠른 단일 네트워크로 해결.
- **기존 방법론의 한계**:
  - **재구성 기반(Reconstruction-based)**: 정상만 복원하도록 학습하지만 이상치까지 과하게 잘 복원(over-generalization)해 경계가 불명확함.
  - **합성 기반(Synthesizing-based)**: 정상 이미지(RGB)에 외부 텍스처를 합성하나 실제 결함을 대변하지 못하고 합성 패턴에 과적합됨.
  - **임베딩/메모리 뱅크(PatchCore 등)**: 높은 성능을 내지만 메모리 뱅크 유지 및 k-NN 검색으로 인한 속도·메모리 리소스 병목이 큼.
- **핵심 아이디어 요약**: 사전학습 피처를 얕은 **Feature Adaptor**로 타겟 분포에 맞게 재매핑한 뒤, 이미지 공간이 아닌 **Feature Space에 가우시안 노이즈를 주입**해 가짜 이상 특징을 생성하고, **경량 이진 판별기(Discriminator)**로 메모리 뱅크를 대체하여 속도와 성능을 동시에 확보.

---

## 3. 핵심 방법론 (Method — 동작 원리)

### Step 1. Feature Extractor (중간 계층 지역 패치 추출)
- PatchCore와 동일하게 동결(Frozen)된 사전학습 CNN(`WideResNet-50`)의 중간 계층(`layer2`, `layer3`)을 사용.
- 각 계층에 패치 단위 `Adaptive Average Pooling`($P_{\text{agg}}$)을 적용하고, 서로 다른 해상도를 `bilinear interpolation`으로 맞춘 뒤 채널 결합(concat)하여 로컬 특징 $o^i = F_\phi(x^i)$ 생성.

### Step 2. Feature Adaptor
- 고정된 사전학습 특징을 타겟 도메인 분포에 맞게 변환하기 위해 선형 계층 1개($W o_{h,w} + b$)를 추가:
  $$q^i_{h,w} = G_\theta(o^i_{h,w})$$

### Step 3. Anomalous Feature Generator (Feature-Level Noise Injection)
- RGB 이미지 공간에서의 결함 합성은 복잡하고 실제 결함과 괴리가 크므로, **특징 공간(Feature Space)**에서 정상 패치 벡터 $q^i_{h,w}$에 등방성 가우시안 노이즈 $\epsilon \sim \mathcal{N}(0, \sigma^2 I)$를 더해 가짜 이상 특징 생성:
  $$q^{i-}_{h,w} = q^i_{h,w} + \epsilon$$
- *(추론 시에는 제거되며 학습 시에만 동작)*

### Step 4. Discriminator & Truncated L1 Loss
- 정상 특징 $q^i_{h,w}$와 합성 이상 특징 $q^{i-}_{h,w}$를 입력받아, `Linear → BN → LeakyReLU → Linear` 구조의 경량 판별기 $D_\psi$로 패치별 **Normality Score**를 출력.
- **Truncated L1 Loss**로 학습 (정상 패치는 $\text{th}^+ = 0.5$ 이상, 합성 이상 패치는 $\text{th}^- = -0.5$ 이하로 밀어냄).

### Step 5. Inference & Scoring
- 추론 시에는 `Feature Extractor → Feature Adaptor → Discriminator`만 통과(메모리 뱅크 없음).
- 패치별 이상 점수: $s^i_{h,w} = -D_\psi(q^i_{h,w})$ (Normality score에 음수 부호).
- 세그멘테이션 맵 $S_{AL}(x_i) := \{s^i_{h,w} \mid (h,w) \in W_0 \times H_0\}$에 이중선형 보간 및 가우시안 스무싱($\sigma=4$) 적용.
- 이미지 최종 점수: $S_{AD}(x_i) := \max_{(h,w)} s^i_{h,w}$ (`max` 기반 집계).

---

## 4. 깔고 있는 가정 & 원리적 한계 (Assumptions & Limitations)

1. **`Domain Adaptor`의 실제 역할 한계**: 선형 계층 1개(`W o + b`)를 가우시안 판별 손실로만 학습하는 것은 진정한 의미의 도메인 적응(Domain Adaptation)이라기보다 **판별기 최적화를 돕는 선형 스케일링 보조층**에 가까움 → 도메인 갭이 큰 OOD(의료·반도체)에서는 사전학습 편향을 해소하기 어려움.
2. **가우시안 노이즈 ≠ 실제 결함 분포**: 등방성(isotropic) 가우시안 섭동이 실제 구조적·의미적 결함을 대변한다고 가정 → 노이즈 스케일 $\sigma$에 극도로 민감하며(작으면 정상 군집 내부 침범, 크면 경계 느슨해짐).
3. **현상 이해가 아닌 "가우시안 노이즈 검출기"**: 판별기가 정상 객체의 구조·규칙을 이해하는 것이 아니라 *"가우시안 노이즈가 더해졌는가"*만 구분하도록 학습됨 → 정상 분포가 복잡한 다중 클래스(예: Real-IAD)나 미세 결함에서 일반화 붕괴.
4. **PatchCore의 후처리 및 구조적 한계 답습**: 패치별 독립 판별 + `max` 집계 + 보간 + 가우시안 스무싱을 그대로 사용하여 **점 노이즈 오탐**, **배경 구분 불가**, **위치/전역 관계 부재(Logical Anomaly 불가)** 문제를 여전히 안고 있음.

---

## 5. 메모 & 관련 실험 (Notes & Links)
- **주요 벤치마크 성능 (논문 기준)**: MVTec AD Image AUROC `99.6%`, Pixel AUROC `98.1%`, 추론 속도 `~77 FPS` (PatchCore 대비 압도적 속도 개선)
- **후속 논문 계보 연결**:
  - *"얕은 선형 어댑터의 OOD 도메인 한계"* → **`ReContrast (NeurIPS 2023)`** (End-to-End 대조 재구성)
  - *"무작위 등방성 가우시안 노이즈의 방향/스케일 한계"* → **`GLASS (ECCV 2024)`** (Gradient Ascent 기반 경계 지향 합성)
  - *"학습 불안정성 및 비지도/지도 통합"* → **`SuperSimpleNet (ICPR 2024)`**

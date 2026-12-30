# Dinomaly (CVPR 2025)

## 1. Paper Info
- **Title**: *Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection*
- **Authors**: Jia Guo, Shuai Lu, Weihang Zhang, Fang Chen, Huiqi Li, Hongen Liao
- **Venue / Year**: CVPR 2025
- **Link**: [arXiv / Paper](https://arxiv.org/abs/2405.14325) | [Official Code](https://github.com/guojiajeremy/Dinomaly)
- **Lineage**: `2. Unified Multi-class, Reconstruction & Efficiency`

---

## 2. 문제 정의 (Problem Statement)
- **해결하려는 핵심 문제**: 기존 UAD는 클래스마다 별도 모델을 두는 `Class-per-model` 세팅에서는 고성능을 내지만, 단일 모델로 여러 클래스를 통합하는 `Multi-class UAD` 세팅에서는 성능이 크게 하락하는 문제를 해결.
- **핵심 원인 (`Identical Shortcuts`)**: 다중 클래스 환경에서 정상 패턴이 다양해질수록, 재구성(Reconstruction) 기반 모델이 정상 분포를 학습하는 대신 **입력 특징을 그대로 통과·복사하는 항등 지름길(Identical Shortcut)**을 학습해 새로운 이상치까지 그대로 복원해 버리는 현상 발생.
- **핵심 아이디어 요약**: 복잡한 전용 모듈 대신 **"Less Is More"** 철학으로 ① DINOv2 파운데이션 백본, ② **Noisy Bottleneck (Dropout)**, ③ **Unfocused Linear Attention**, ④ **Loose Reconstruction (그룹 복원 + Hard-Mining Cosine Loss)** 4가지 단순 요소를 결합해 Identical Shortcut을 억제하고, 단일 통합 모델로 개별 클래스 SOTA를 능가함.

---

## 3. 핵심 방법론 (Method — 동작 원리)

### Step 1. Dinomaly Framework (Encoder – Bottleneck – Decoder)
- **Encoder (고정, Frozen)**: 12개 Transformer 층으로 구성된 사전학습 `DINOv2` ViT 백본.
- **Bottleneck**: 인코더의 **중간 8개 층**에서 추출된 토큰을 모아 통과시키는 MLP 병목.
- **Decoder**: 8개 Transformer 층으로 구성. 인코더의 중간 8개 층 특징 맵을 복원하도록 학습하는 역방향 특징 재구성 구조.

### Step 2. Noisy Bottleneck (Dropout 기반 항등 복사 방지)
- 기존 방식은 입력 이미지에 합성 노이즈/이상치를 주입해 디노이징하도록 학습했으나, 가짜 이상 합성에 의존하고 일반화가 어려움.
- Dinomaly는 별도 이상 합성 없이 **Bottleneck MLP에 단순 `Dropout`**을 적용하여 입력 특징 일부를 무작위 차단 → 디코더가 단순 복사(Identical Shortcut)를 못 하고 정상 패턴의 문맥을 추론해 복원하도록 유도.

### Step 3. Unfocused Linear Attention (디코더 어텐션)
- 기존 Softmax Attention은 어텐션 가중치가 특정 토큰에 날카롭게 집중(focus)되므로 국소적 1:1 매핑(항등 복사)을 유발하기 쉬움.
- 디코더에서 Softmax를 제거하고 **Linear Attention**을 사용해 어텐션의 초점을 의도적으로 흐림(Unfocused)으로써 단일 패치 복사를 방지하고 연산 복잡도도 $O(N^2 d) \rightarrow O(N d^2)$로 절감:
  $$\text{LA}(Q, K, V) = \phi(Q)\big(\phi(K)^T V\big), \quad \phi(x) = \text{ELU}(x) + 1$$
  *(여기서 $\text{ELU}(x) = x\;(x>0),\;\alpha(e^x-1)\;(x \le 0)$)*

### Step 4. Loose Reconstruction (Loose Constraint & Loose Loss)
- **Loose Constraint (그룹 단위 복원)**: 기존 `layer-to-layer` 1:1 엄격 복원 대신, 여러 층의 특징 맵을 더해 그룹으로 묶어 복원함으로써 디코더에 자유도를 부여하고 이상 패턴에 민감하게 만듦.
  - `1-group`: 중간 8개 층을 모두 합산해 재구성
  - `2-group` *(기본)*: 저수준 4개 층 / 고수준 4개 층으로 나누어 2개 그룹 재구성
- **Loose Loss (`Hard-Mining Global Cosine Loss`, $L_{\text{global-hm}}$)**:
  - 인코더 그룹 특징맵 $f_E$와 디코더 출력 $f_D$를 `flatten`하여 전역 코사인 거리 $D_{\text{cos}}$ 계산.
  - 배치 내 코사인 거리가 하위 $k\%$인 영역(이미 잘 복원된 쉬운 정상 패치)은 기울기를 억제(`sg`/축소)해 어려운 영역 학습에 집중:
    $$L_{\text{global-hm}} = D_{\text{cos}}\big(\mathcal{F}(f_E), \mathcal{F}(\hat{f}_D)\big)$$
    $$\hat{f}_D(h,w) = \begin{cases} \text{sg}(f_D(h,w)), & \text{if } D_{\text{cos}}(f_D(h,w), f_E(h,w)) < k\%_{\text{batch}} \\ f_D(h,w), & \text{else} \end{cases}$$

---

## 4. 깔고 있는 가정 & 원리적 한계 (Assumptions & Limitations)

1. **거대 사전학습 백본 의존성**: DINOv2 자연 이미지 사전학습 표현 품질에 강하게 의존 → 자연 이미지와 분포가 먼 극단적 OOD(의료·현미경·반도체 등)에서는 백본 편향이 그대로 남음.
2. **ViT 패치 크기(`14×14`)의 물리적 해상도 한계**: `14×14` 픽셀이 단일 토큰으로 압축되어 초미세 결함 탐지와 경계 정밀도(`Pixel AP`)에서 경계 뭉개짐 발생.
3. **논리적 결함(Logical Anomaly) 취약**: 패치 단위 특징 복원 오차로 이상을 판별하므로, 개별 패치는 정상인데 개수·배치·조합 규칙이 틀린 논리적 결함(예: MVTec LOCO)에는 여전히 취약함.
4. **하이퍼파라미터 및 경험적 설계 의존**: Dropout 비율, 그룹 분할 방식, Hard-Mining 비율 $k\%$ 등 핵심 요소들이 엄밀한 이론적 근거보다 경험적·휴리스틱 튜닝에 의존함.
5. **추론 시 연산·메모리·속도 부담**: ViT 기반 백본 + 8층 디코더 구조로 인해 경량 CNN 기반 모델(예: EfficientAD) 대비 VRAM 점유와 추론 비용이 높아 저전력 엣지 배포에 제약 존재.

---

## 5. 메모 & 관련 실험 (Notes & Links)
- **주요 벤치마크 성능 (논문 기준, Multi-Class 통합)**:
  - MVTec AD: I-AUROC `99.6%` / P-AUROC `98.4%` / P-AP `69.3%` / PRO `94.8%`
  - VisA: I-AUROC `98.7%` / P-AUROC `98.7%` / PRO `94.5%`
  - Real-IAD: I-AUROC `89.3%` / P-AUROC `98.8%` / PRO `93.9%`
- **후속 논문 계보 연결**:
  - *"테스트 이미지 자체에서 정상 프로토타입 추출"* → **`INP-Former (CVPR 2025)`**
  - *"선형 복잡도 SSM 기반 경량 다중 클래스 복원"* → **`MambaAD (NeurIPS 2024)`**
  - *"다중 모달·다중 클래스 MoE 통합"* → **`UniMMAD (CVPR 2026)`**
  - *"Dinomaly가 못 푸는 논리적 이상(Logical AD)"* → **`SALAD (ICCV 2025)`**, **`LogiCo (ECCV 2026)`**

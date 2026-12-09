# Day 29 — 모의 구술: 예상 질문 은행 (Day 1–28 종합)

> **오늘의 한 줄**: 구술은 "아는 것"이 아니라 "**말로 꺼낼 수 있는 것**"을 본다. 오늘은 질문 은행에서 무작위로 뽑아 녹음하며 답하고, 다시 들으며 약한 곳을 찾는다. 같은 질문을 두 번째로 답할 때 30초 안에 핵심이 나오면 통과다.

| 항목 | 내용 |
|---|---|
| 범위 | Ch0–Ch5, ChA 전체 |
| 준비물 | 휴대폰 녹음 앱, 정리 노트(D17·D28), 타이머 |
| 예상 시간 | 1회전 2시간 + 듣고 보강 2시간 + 2회전 1.5시간 |
| 목표 | 질문 48개 중 **40개 이상**을 2회전에서 막힘 없이 |

---

## 진행 방법
1. **뽑기**: 아래 코드로 15문항을 무작위로 뽑습니다. 순서대로 하면 앞쪽만 연습하게 됩니다.
   ```python
   import random
   print(sorted(random.sample(range(1, 49), 15)))
   ```
2. **답하기**: 질문을 소리 내 읽고 **5초 생각 → 60초 이내 답변**. 녹음 켜 둔 채로. 정리 노트는 덮어 둡니다.
3. **채점**: 녹음을 들으며 문항마다 아래 4개 중 몇 개를 했는지 표시.

   | 기준 | 체크 |
   |---|---|
   | 정의·식을 정확히 말했나 | ☐ |
   | **왜**를 말했나 (직관 또는 유도) | ☐ |
   | 예시나 실험(내가 직접 본 것)을 넣었나 | ☐ |
   | 한계·반례·"아직 모른다"를 짚었나 | ☐ |

4. **보강**: 2개 이하인 문항은 "돌아갈 곳"의 해설을 다시 읽고 노트에 한 줄 추가.
5. **2회전**: 오후에 다른 15문항 + 1회전에서 약했던 문항.

> **모르는 질문을 받았을 때**: 아는 원리에서 출발해 추론 과정을 말하고, 확실하지 않은 부분은 "여기서부터는 추측입니다"라고 구분하세요. 아는 척보다 이쪽이 훨씬 좋은 인상을 줍니다. BN의 ICS 논쟁(D15)과 드롭아웃 앙상블 해석(D16)에서 강의자 본인이 보여 준 태도가 모범 답안입니다.

---

## 질문 은행
답은 접어 두었습니다. **먼저 말하고** 펼치세요. 답 키워드는 최소한이고, 실제 답변은 이보다 길어야 합니다.

### Ch1 최적화 (Day 1–3)
**1.** 경사하강법이 수렴하려면 학습률에 어떤 조건이 필요한가요? 그 이유는?
<details><summary>답 키워드 · Day 1</summary>기울기가 L-립시츠(L-매끄러움)일 때 $0<\alpha<2/L$. 하강 보조정리에서 한 스텝 감소량이 $\alpha(1-\alpha L/2)\|\nabla f\|^2$ 이상이라 양수여야 함. 곡률이 큰 곳에서 너무 크게 가면 튕김(ch1 셀 6: 2/L = 24 경계 실험).</details>

**2.** 볼록이 아닌 함수에서 경사하강법은 무엇을 보장하나요?
<details><summary>답 키워드 · Day 1</summary>전역 최소가 아니라 $\|\nabla f\|\to0$ (정상점). $\min_k\|\nabla f(\theta_k)\|^2=O(1/K)$.</details>

**3.** SGD의 확률적 기울기가 불편추정량인 이유는?
<details><summary>답 키워드 · Day 2</summary>인덱스를 균등하게 뽑으면 $\mathbb E[\nabla f_i]=\frac1N\sum\nabla f_i=\nabla F$.</details>

**4.** 복원 추출 미니배치와 셔플 순환(에폭마다 섞기)의 차이, 실무에서는?
<details><summary>답 키워드 · Day 2</summary>이론은 복원 추출이 깔끔(독립), 실무는 에폭마다 섞어서 한 바퀴씩(모든 데이터를 정확히 한 번씩). PyTorch `shuffle=True`.</details>

**5.** 미니배치 크기를 키우면 학습률은 어떻게 해야 하나요? (직접 본 것 포함)
<details><summary>답 키워드 · Day 2</summary>평균 기울기면 잡음이 $1/\sqrt B$로 줄어 학습률을 키울 여지(선형 스케일링 규칙). ch1 코드는 기울기를 **합**으로 써서 실효 학습률이 $\alpha B$였다는 실험.</details>

### Ch2 얕은 신경망 (Day 4–7)
**6.** 로지스틱 회귀의 손실을 KL 발산에서 유도하세요.
<details><summary>답 키워드 · Day 4</summary>정답 분포(원-핫)와 모델 분포의 KL = 크로스엔트로피 + 상수. 최소화 = 최대우도.</details>

**7.** 최대우도 추정과 KL 최소화가 같은 이유는?
<details><summary>답 키워드 · Day 4</summary>$D_{KL}(p_{data}\|p_\theta)=-H(p_{data})-\mathbb E_{data}[\log p_\theta]$, 첫 항은 $\theta$와 무관.</details>

**8.** SVM의 힌지 손실과 로지스틱 손실의 차이는?
<details><summary>답 키워드 · Day 4</summary>힌지 $\max(0,1-yf)$는 마진 밖에서 정확히 0(희소, 서포트 벡터), 로지스틱은 항상 양수이고 확률 해석 가능.</details>

**9.** 소프트맥스를 계산할 때 수치적으로 주의할 점은?
<details><summary>답 키워드 · Day 5, HW7 1</summary>최댓값을 빼고 계산(log-sum-exp). 지수가 넘침. PyTorch `CrossEntropyLoss`는 로짓을 받아 내부에서 안정적으로 처리 → 소프트맥스를 미리 씌우면 안 됨.</details>

**10.** 모든 가중치를 0으로 초기화하면 무슨 일이?
<details><summary>답 키워드 · Day 5</summary>같은 층의 뉴런이 모두 같은 기울기를 받아 영원히 같음(대칭). 무작위 초기화로 대칭을 깸.</details>

**11.** PyTorch 학습 루프의 순서와 각 단계의 이유를 말하세요.
<details><summary>답 키워드 · Day 5, 13</summary>`zero_grad`(기울기가 `+=`로 누적되므로) → 순전파(그래프 + 중간값 저장) → `backward`(역방향 모드) → `step`. `train()/eval()`과 `no_grad()`의 차이까지.</details>

**12.** ReLU가 시그모이드보다 깊은 망에 유리한 이유는?
<details><summary>답 키워드 · Day 5, HW5 2</summary>양수 쪽에서 기울기 1로 포화 없음. 시그모이드는 양쪽 끝에서 $\sigma'\to0$ → 기울기 소실.</details>

### Ch3 CNN (Day 8–17)
**13.** 합성곱 출력 크기와 파라미터 수 공식은?
<details><summary>답 키워드 · Day 8</summary>$\lfloor(W+2P-F)/S\rfloor+1$, $F^2C_{in}C_{out}+C_{out}$.</details>

**14.** 합성곱이 이미지에 유리한 이유 두 가지.
<details><summary>답 키워드 · Day 8</summary>가중치 공유(파라미터 절약), 이동 등변성(같은 패턴을 어디서나 탐지). 행렬로 보면 퇴플리츠 구조.</details>

**15.** 등변성과 불변성의 차이, 각각 어디서 생기나요?
<details><summary>답 키워드 · Day 8, 15</summary>합성곱은 등변(이동하면 출력도 이동), 풀링·전역 평균 풀링은 (근사적) 불변.</details>

**16.** 데이터 증강은 왜 정규화 효과가 있나요? 쓰면 안 되는 증강은?
<details><summary>답 키워드 · Day 9</summary>원하는 불변성을 데이터로 주입, 사실상 데이터 증가. 라벨을 바꾸는 증강(6↔9 회전, 좌우 반전된 글자) 금지.</details>

**17.** 가짜 상관(spurious correlation)의 예와 대처는?
<details><summary>답 키워드 · Day 9</summary>배경으로 분류(눈 = 늑대). 다양한 데이터, 증강, 평가 세트 설계.</details>

**18.** 이중 하강 현상을 설명하고, 피할 방법은?
<details><summary>답 키워드 · Day 10, 17</summary>파라미터 수 ≈ 데이터 수에서 테스트 오차 봉우리(보간 임계점의 큰 노름 해). 정규화를 조정하면 완화(HW6 5에서 직접 확인).</details>

**19.** 가중치 감쇠가 MAP 추정인 이유는?
<details><summary>답 키워드 · Day 10</summary>가우시안 사전분포의 음의 로그 = $\frac{\lambda}{2}\|\theta\|^2$.</details>

**20.** 드롭아웃에서 학습 때 $1/(1-p)$로 나누는 이유는?
<details><summary>답 키워드 · Day 10</summary>뉴런 기댓값을 테스트 때와 같게. 테스트 때는 드롭아웃 끔.</details>

**21.** 모멘텀, RMSProp, Adam을 한 문장씩.
<details><summary>답 키워드 · Day 11</summary>모멘텀: 기울기의 지수 이동 평균으로 관성. RMSProp: 제곱 기울기 이동 평균으로 좌표별 학습률 조정. Adam: 둘 다 + 편향 보정.</details>

**22.** Adam의 편향 보정은 왜 필요한가요?
<details><summary>답 키워드 · Day 11</summary>이동 평균을 0에서 시작해서 초반 추정이 0 쪽으로 치우침. $1-\beta^k$로 나눠 보정.</details>

**23.** LeCun 초기화를 유도하세요. ★
<details><summary>답 키워드 · Day 12</summary>독립·평균 0 가정에서 $\mathrm{Var}(\tilde y_i)=n_{in}\sigma_A^2+\sigma_b^2$ → 1로 → $\sigma_A^2=1/n_{in}$, $b=0$. 귀납법으로 모든 층.</details>

**24.** He 초기화가 LeCun의 2배인 이유는?
<details><summary>답 키워드 · Day 12</summary>ReLU가 대칭 입력의 절반을 0으로 → 이차 모멘트가 절반 → 2배로 보정.</details>

**25.** VGG가 3×3 합성곱만 쓰는 이유는?
<details><summary>답 키워드 · Day 12</summary>3×3 두 번 = 5×5 수용 영역, 파라미터 더 적고 비선형성 더 많음.</details>

**26.** 역전파와 수치 미분의 차이, 왜 역방향 모드인가요? ★
<details><summary>답 키워드 · Day 13</summary>정확한 기울기를 순전파 상수 배 비용으로. 손실이 스칼라라 출력 쪽부터 곱하면 행벡터-행렬 곱(VJP)만.</details>

**27.** 계산 그래프에서 한 노드가 두 곳에 쓰이면 역전파는?
<details><summary>답 키워드 · Day 13</summary>두 경로의 기울기를 더함(다변수 연쇄법칙).</details>

**28.** 1×1 합성곱과 전역 평균 풀링의 역할은?
<details><summary>답 키워드 · Day 15</summary>1×1: 위치별 선형층, 채널 조절(병목). GAP: 파라미터 0, 위치 불변, 선형층 대체.</details>

**29.** BN은 학습과 테스트 때 어떻게 다르고, 왜 잘 되나요? ★
<details><summary>답 키워드 · Day 15</summary>배치 통계 vs 이동 평균(`eval()` 필수). ICS 가설은 반박됨, 손실 지형 평활화가 더 근거 있지만 미결. 추론 때는 앞 층에 흡수 가능(HW7 3).</details>

**30.** ResNet의 잔차 연결이 효과적인 이유 두 가지. ★
<details><summary>답 키워드 · Day 16</summary>함수 공간: 0 가중치 = 항등, 깊은 망 ⊇ 얕은 망. 기울기: 야코비안에 $+I$ 경로(HW6 3).</details>

**31.** 앙상블과 테스트 시간 증강은 어떤 관계인가요?
<details><summary>답 키워드 · Day 16</summary>TTA = 한 모델 + 여러 증강의 앙상블(정규화 아님). 드롭아웃 = 가중치 공유 앙상블이라는 해석은 "대략적".</details>

### Ch4 다른 과제 (Day 18–19)
**32.** 딥러닝으로 역문제를 푸는 방법 세 가지(무엇을 아느냐에 따라).
<details><summary>답 키워드 · Day 18</summary>쌍 데이터만: $\|f(Y)-X\|$. $X$와 $\mathcal A$: $\|f(\mathcal A X)-X\|$. $Y$와 $\mathcal A$: $\|\mathcal A f(Y)-Y\|$(정답 없이).</details>

**33.** 전치 합성곱은 합성곱의 역인가요? ★
<details><summary>답 키워드 · Day 18</summary>아님. $A^\top$이지 $A^{-1}$이 아님. 수반 관계 $\langle Ax,y\rangle=\langle x,A^\top y\rangle$을 코드로 확인. 합성곱 역전파의 입력 기울기가 전치 합성곱.</details>

**34.** U-Net의 건너뛰기 연결은 ResNet의 잔차 연결과 무엇이 다른가요?
<details><summary>답 키워드 · Day 19</summary>이어 붙이기 vs 더하기. 목적: 공간 정보 복원 vs 최적화 용이.</details>

**35.** 분할 평가에 픽셀 정확도가 부족한 이유는?
<details><summary>답 키워드 · Day 19</summary>클래스 불균형(배경 다수). mIoU. (ch4 U-Net 69.9%가 변하지 않던 기록)</details>

### ChA 몬테카를로 (Day 20)
**36.** 몬테카를로 추정의 오차는 표본 수에 따라 어떻게 줄어드나요?
<details><summary>답 키워드 · Day 20</summary>표준편차 $\propto1/\sqrt N$.</details>

**37.** 중요도 샘플링의 원리와 최적 분포는?
<details><summary>답 키워드 · Day 20</summary>다른 분포에서 뽑고 $f/g$로 보정. 최적 $g\propto\phi f$, 정규화 상수가 답이라 직접 못 씀 → 학습으로 근사(→ VAE).</details>

**38.** log-derivative 트릭을 유도하세요. 어디에 쓰이나요? ★
<details><summary>답 키워드 · Day 20</summary>$\nabla f=f\nabla\log f$ → $\mathbb E[\phi\nabla\log f_\theta]$. 강화학습 정책 경사(REINFORCE), LLM RLHF. 이산 분포에서도 가능.</details>

**39.** 재매개변수화 트릭은 왜 분산이 작은가요?
<details><summary>답 키워드 · Day 20</summary>$\phi$의 기울기 정보를 직접 사용. 같은 예제에서 표본 하나 표준편차 약 57 대 2.</details>

### Ch5 비지도 학습 (Day 21–27)
**40.** 오토인코더로 이상탐지하는 원리와 한계는?
<details><summary>답 키워드 · Day 21, 25</summary>정상으로만 학습 → 재구성 오차 큰 것 = 이상. 임계값은 검증 세트. 한계: 강한 모델은 이상치도 복원, 우도 기반은 분포 밖에 높은 우도를 주기도.</details>

**41.** 흐름 모델의 변수 변환 공식에서 야코비안 행렬식이 필요한 이유는?
<details><summary>답 키워드 · Day 21–22</summary>확률 질량 보존. 변환이 부피를 바꾸는 만큼 밀도 보정. 고차원은 행렬식이 비싸서 커플링 층(블록 삼각).</details>

**42.** 커플링 층은 어떻게 행렬식과 역함수를 싸게 만드나요?
<details><summary>답 키워드 · Day 22</summary>절반은 그대로, 나머지를 그 절반에 의존해 변환 → 블록 하삼각 → 대각 곱. 역은 신경망을 순방향으로 다시 계산.</details>

**43.** ELBO를 유도하고, 로그 우도와의 차이를 말하세요. ★★
<details><summary>답 키워드 · Day 24</summary>$\log p(x)=\mathrm{ELBO}+D_{KL}(q_\phi(\cdot|x)\|p_\theta(\cdot|x))$. KL ≥ 0이라 하한. 인코더가 참 사후분포면 간격 0.</details>

**44.** VAE 손실의 두 항과, AE와의 차이는?
<details><summary>답 키워드 · Day 24</summary>재구성 + KL(잠재 분포를 사전분포 쪽으로). AE는 KL 없음 → 잠재 공간이 듬성듬성, 생성 불가. 재구성 가중치 = 디코더 분산 선택(CIFAR VAE의 5000).</details>

**45.** IWAE는 VAE보다 무엇이 좋은가요?
<details><summary>답 키워드 · Day 25</summary>$K$개 표본 평균 후 로그 → 하한이 $K$에 대해 단조 증가, 더 정확. 계산 $K$배.</details>

**46.** GAN의 목적함수와, 생성기 손실을 바꿔 쓰는 이유는? ★
<details><summary>답 키워드 · Day 26</summary>판별기는 진짜/가짜 BCE 최대화, 생성기는 최소화. 초반 $D(G(z))\approx0$에서 원래 손실은 로짓 기울기 $\approx0$ → $-\log D(G(z))$로 바꿔 강한 신호.</details>

**47.** GAN이 JS 발산을 최소화한다는 것을 보이세요.
<details><summary>답 키워드 · Day 27</summary>$D^\star=p/(p+q)$ 대입 → $-\log4+2D_{JS}$.</details>

**48.** WGAN은 왜 나왔고, 판별기에 어떤 제약이 붙나요?
<details><summary>답 키워드 · Day 27</summary>받침이 겹치지 않으면 JS는 상수라 기울기 없음, 바서슈타인은 연속. KR 쌍대 → 1-립시츠 판별기(클리핑, 기울기 벌점, 스펙트럼 정규화).</details>

---

## 종합 질문 (은행 밖, 마지막에 3개만)
정답이 없는 질문입니다. **나만의 답**을 미리 정리해 두세요.
- 이 과목에서 **예상과 달랐던 실험 결과**는? (후보: ch1 코드의 합 기울기 → 실효 학습률 $\alpha B$, GoogLeNet+BN이 더 낮았던 기록과 그 해석, SENet 코드 버그를 찾은 과정, 이중 하강 봉우리 재현)
- 수학과 경제학을 전공한 배경이 이 과목에서 어떻게 도움이 됐나? (후보: 확률·볼록성·쌍대성 = f-GAN·WGAN의 언어, 미니맥스 = 게임 이론)
- 앞으로 어떤 분야를 공부하고 싶고, 오늘 배운 것 중 무엇이 그 출발점인가? (트랜스포머 주간과 3월 분야 결정 뒤에 다시 다듬기)

## 마무리 (30분)
- 2회전에서도 막힌 문항 번호를 일정표 J39(D29 메모)에 적어 두세요. 트랜스포머 주간 휴식일(1/17)에 다시 봅니다.
- 녹음 파일은 지우지 말고 `01_dnn/notes/oral/`에 날짜와 함께 보관하세요(용량이 크면 `.gitignore`에 추가). 두 달 뒤에 다시 들으면 성장이 들립니다.

## 다음 시간 (Day 30)
버퍼: 밀린 것 처리 + GitHub README 정리 + 트랜스포머 주간 준비(데이터 받기, 환경 확인).

# Day 20 해설 — ChA 전체 (1–18쪽): 몬테카를로, 중요도 샘플링, 두 가지 기울기 트릭 ★

> **오늘의 한 줄**: "기댓값의 기울기"를 구해야 하는데, 기댓값을 내는 **분포 자체가 파라미터에 의존**하면 미분과 기댓값의 순서를 그냥 바꿀 수 없다. 해결책은 둘이다. **log-derivative 트릭**(분포 쪽을 미분, 어디서나 쓰이지만 분산이 큼)과 **재매개변수화 트릭**(무작위성을 밖으로 빼냄, 분산이 작음). VAE는 뒤의 것으로, 강화학습(LLM의 RLHF 포함)은 앞의 것으로 돌아간다.

| 항목 | 내용 |
|---|---|
| 범위 | `lectures/chA_monte_carlo.pdf` 1–18쪽 (전체) |
| 코드 | `chA_code` 전체 (0–10번 칸, 모두 맥북에서 몇 초) |
| 숙제 | HW10 1 (VAE용 log-derivative), HW10 5 (도박꾼의 파산: 중요도 샘플링), HW10 6 (두 트릭으로 최적화) |
| 예상 시간 | 읽기 2시간 + 코드 1시간 + HW10 1 1시간 + HW10 5 1.5시간 + HW10 6 2시간 |
| 목표 | 두 트릭의 기울기 식을 **백지에서 유도**하고, 왜 분산이 다른지 말할 수 있으면 성공 ★ |

> ⚠️ 🔒 표시는 숙제 풀이와 겹치는 부분입니다. ChA 12–18쪽은 식이 **그림으로** 들어 있어서 텍스트로 안 보일 수 있습니다. 아래에 같은 내용을 식으로 풀어 썼습니다.

---

## 1–4쪽: 몬테카를로 추정
$I=\mathbb E_{X\sim f}[\phi(X)]$를 표본 평균 $\hat I_N=\frac1N\sum\phi(X_i)$로 추정합니다.
- **불편(unbiased)**: $\mathbb E[\hat I_N]=I$
- **분산**: $\mathrm{Var}(\hat I_N)=\frac1N\mathrm{Var}_{X\sim f}(\phi(X))$ → 오차의 표준편차는 $1/\sqrt N$로 줄어듦

$1/\sqrt N$의 의미: 정확도를 10배 올리려면 표본이 **100배** 필요합니다. 그래서 "분산을 줄이는 방법"이 따로 중요합니다.

> 🔍 Day 2의 SGD가 바로 이것입니다. 미니배치 기울기 = 전체 기울기의 몬테카를로 추정. 배치를 4배로 키우면 기울기 잡음의 표준편차가 절반.

## 5–6쪽: 경험적 위험 최소화(ERM)
진짜 위험 $\mathcal L(\theta)=\mathbb E[\ell(f_\theta(X),f^\star(X))]$는 분포를 모르니 계산 불가 → 데이터 평균 $\mathcal L_N(\theta)$를 최소화. 6쪽 기술 노트: $\theta$ 하나에서 $\mathcal L_N\approx\mathcal L$인 것(대수의 법칙)만으로는 부족하고, **모든 $\theta$에서 동시에** 가까워야(균등 대수의 법칙) 최소점끼리도 가깝다고 말할 수 있습니다. 구술에서 "왜 훈련 손실을 줄이면 테스트 손실도 줄어드나?"의 엄밀한 버전입니다.

---

## 7–10쪽: 중요도 샘플링(IS) ★
$$I=\int\phi(x)f(x)\,dx=\int\phi(x)\frac{f(x)}{g(x)}g(x)\,dx=\mathbb E_{X\sim g}\!\left[\phi(X)\frac{f(X)}{g(X)}\right]$$
**다른 분포 $g$에서 뽑아서**, 가중치 $f/g$(우도비)를 곱해 보정합니다. 여전히 불편추정량이고, $g$를 잘 고르면 분산이 줄어듭니다.

### 8쪽 예제: $\mathbb P(X>3)$, $X\sim N(0,1)$ (참값 0.00135)
- 그냥 뽑으면 1024개 중 3을 넘는 게 거의 없어서 추정값이 0 (코드 3번 칸: `0.00000±0.00000`)
- $N(3,1)$에서 뽑고 가중치를 곱하면 절반이 3을 넘어서 정확 (코드 5번 칸: `0.00133±0.00008`)

**드문 사건일수록 IS가 강력합니다.** HW10 5(도박꾼의 파산, 확률 약 $10^{-6}$)가 이 상황입니다.

### 10쪽: 최적의 $g$
$g^\star(x)=\phi(x)f(x)/I$이면 분산이 **0**입니다. 문제: 정규화 상수 $I$가 바로 우리가 구하려는 답이라 $g^\star$에서 뽑을 수 없음.

### 11쪽: 그럼 $g$를 학습하자
$\min_{g\in\mathcal G}D_{KL}(g\,\|\,\phi f/I)$. 펼쳐 보면 $I$는 상수항으로만 남아서 **$I$를 몰라도 최적화 가능**합니다. 이 문장이 Ch5 VAE의 출발점입니다(D24: "근사 사후분포 $q_\phi$를 학습해서 중요도 샘플링한다").

남은 질문: **$g_\theta$에 대한 기댓값을 $\theta$로 어떻게 미분하나?** → 12쪽부터.

---

## 12–15쪽: log-derivative 트릭 ★
문제: $\min_\theta\ \mathbb E_{X\sim f_\theta}[\phi(X)]$ ($\phi$는 $\theta$와 무관)

**틀린 계산 (12쪽)**: $\nabla_\theta\mathbb E[\phi(X)]=\mathbb E[\nabla_\theta\phi(X)]=0$. ← $\phi$는 $\theta$에 의존하지 않으니 0이 나와 버림. 의존성은 **분포 $f_\theta$**에 숨어 있습니다.

**맞는 계산 (13쪽)**:
$$\nabla_\theta\int\phi(x)f_\theta(x)\,dx=\int\phi(x)\nabla_\theta f_\theta(x)\,dx=\int\phi(x)\big(\nabla_\theta\log f_\theta(x)\big)f_\theta(x)\,dx=\mathbb E_{X\sim f_\theta}\!\big[\phi(X)\nabla_\theta\log f_\theta(X)\big]$$
핵심 한 줄은 $\nabla f=f\,\nabla\log f$. 이렇게 다시 "기댓값" 꼴이 되니 **표본으로 추정**할 수 있습니다. 이름: log-derivative 트릭 = 우도비 기울기 = **REINFORCE**(Williams, 1992).

> 🔍 **RL-LLM과의 연결**: 처음에 받았던 RL-LLM 숙제의 정책 경사(policy gradient), PPO, GRPO가 전부 이 식에서 출발합니다. $f_\theta$ = 정책(언어 모델), $X$ = 생성한 답, $\phi$ = 보상. 오늘 식을 손으로 유도할 수 있으면 그 문제들의 첫 줄을 읽을 수 있습니다.

### 14쪽 예제 (코드 7번 칸)
$\min_\mu\ \mathbb E_{X\sim N(\mu,I)}\|X-c\|^2$, $c=(5,5)$. $\nabla_\mu\log f_\mu(x)=x-\mu$이므로 확률적 기울기는
$$g=\frac1B\sum_b\|X_b-c\|^2(X_b-\mu)$$
**분산이 큽니다.** 제가 $\mu=0$에서 표본 하나짜리 추정량의 표준편차를 계산해 보니 성분마다 약 **57**이었습니다(참 기울기는 $-10$).

## 16–18쪽: 재매개변수화 트릭(RT) ★
$X\sim N(\mu,I)$를 $X=\mu+Y$, $Y\sim N(0,I)$로 쓰면 **무작위성이 $\theta$와 무관한 $Y$로 빠집니다.**
$$\nabla_\mu\mathbb E_{X\sim N(\mu,I)}[\phi(X)]=\nabla_\mu\mathbb E_Y[\phi(\mu+Y)]=\mathbb E_Y[\nabla\phi(\mu+Y)]$$
이제 기댓값이 $\mu$와 무관한 분포에 대한 것이라 **순서를 바꿔도 됩니다.** 같은 예제에서 $\nabla_\mu\|\mu+Y-c\|^2=2(\mu+Y-c)$, 표본 하나의 표준편차는 성분마다 **2**. 57 대 2입니다.

| | log-derivative | 재매개변수화 |
|---|---|---|
| 필요 조건 | $\log f_\theta$를 미분할 수 있음 | $X=g_\theta(Y)$ 꼴로 쓸 수 있음 + $\phi$가 미분 가능 |
| 이산 분포 (토큰, 행동) | **됨** | 안 됨 |
| 분산 | 큼 | 보통 작음 |
| 쓰이는 곳 | 강화학습, LLM의 RLHF | VAE (D24) |

---

## 코드 실습: `chA_code`
| 칸 | 내용 | 기록값 | 관찰 |
|---|---|---|---|
| 1 | 원주율 추정 ($N=2^{20}$) | `3.1450±0.0016` | `±`는 표준오차 $\sqrt{s^2/N}$. $N$을 4배로 하면 절반? |
| 3 | 단순 MC로 $\mathbb P(X>3)$ | `0.00000±0.00000` | 표준오차까지 0 → **"오차 0"이 아니라 정보 0** |
| 5 | IS로 같은 확률 | `0.00133±0.00008` | 참값 0.00135와 비교 |
| 7 | log-derivative, 50번 반복 | `[4.51, 5.27]` | 목표 (5,5)에서 꽤 벗어남 |
| 9 | 재매개변수화, 50번 반복 | `[5.03, 4.95]` | 거의 정확 |
| 10 | 두 경로 그림 | | log-derivative 경로가 지그재그 |

**코드 읽을 때 주의 두 가지**
1. 7·9번 칸 모두 `torch.sum(..., dim=0)`으로 배치를 **더합니다**(평균이 아님). Day 2에서 본 것과 같은 습관이라 실제 학습률은 `lr × B`만큼 큽니다.
2. 9번 칸의 `g = torch.sum(Y+mu-c, dim=0)`에는 미분에서 나오는 **2가 빠져 있습니다**. 상수배라 학습률에 흡수될 뿐 방향은 같습니다. 7번과 9번의 학습률을 "같은 조건"으로 비교하려면 이 점을 기억하세요.

> ⚠️ 10번 칸의 `%matplotlib notebook`은 VS Code에서 그림이 안 나오거나 경고가 뜰 수 있습니다. `%matplotlib inline`으로 바꾸거나 그 줄을 지우세요.

**더 해 볼 것 (20분)**: 7번과 9번 칸에서 `iterations`를 500으로 늘리고, 마지막 50번의 `mu` 평균과 표준편차를 비교하세요. 분산 차이가 "최종 위치의 흔들림"으로 보입니다.

---

## HW10 1: VAE용 log-derivative 트릭
이번엔 $\log q_\phi$가 **기댓값 안에도** 들어 있습니다: $\nabla_\phi\mathbb E_{Z\sim q_\phi}\!\left[\log\frac{h(Z)}{q_\phi(Z)}\right]$.

<details>
<summary>🔒 힌트</summary>

적분으로 쓰면 $\int q_\phi(z)\log\frac{h(z)}{q_\phi(z)}dz$이고, $\phi$가 **두 곳**($q_\phi$ 자체와 로그 안의 $q_\phi$)에 있습니다. 곱의 미분으로 두 항을 만들고:
- 첫 항은 오늘 13쪽 계산 그대로.
- 둘째 항은 $q_\phi\cdot\nabla_\phi\log q_\phi=\nabla_\phi q_\phi$로 바꾼 뒤 문제의 Hint($\int\nabla_\phi q_\phi=0$)를 쓰면 사라집니다.
</details>

> Ch5 85쪽에 "cf. hw 8 problem 8"이라고 적힌 곳이 있는데, 2022년 판 번호입니다. 지금 숙제 번호로는 **이 HW10 1**입니다.

## HW10 5: 도박꾼의 파산
<details>
<summary>힌트 1: 구조</summary>

- 바깥 반복 $N=3000$, 안쪽은 Hint대로 **항상 600게임을 다 뽑습니다**(결과는 600게임 전에 정해져도).
- 게임 결과는 확률 $q=0.55$로 뽑습니다(이기는 쪽으로 기울인 분포 $g$). 원래 분포 $f$는 $p=18/37$.
- 잔고 경로는 `np.cumsum`으로 한 번에 계산하면 빠릅니다.
</details>

<details>
<summary>🔒 힌트 2: 가중치</summary>

- 200달러에 **먼저** 도달했는지(0달러보다 먼저, 600게임 안에) 판정해서 지시함수를 만듭니다.
- 가중치 $f/g$는 곱이 600개라 그대로 곱하면 언더플로가 납니다. **로그로 더한 뒤 `exp`**하세요: (이긴 횟수)$\cdot\log(p/q)$ + (진 횟수)$\cdot\log\frac{1-p}{1-q}$.
- 답은 PDF 말대로 $2\times10^{-6}$ 안팎입니다. 제가 같은 방식으로 몇 번 돌려 보니 $2.2\sim2.8\times10^{-6}$ 사이였습니다. 자릿수가 맞으면 됩니다.
</details>

> 🔍 그냥 $p$로 3000번 시뮬레이션하면 거의 확실히 **0**이 나옵니다(백만 번에 두 번 일어나는 사건이니까요). 8쪽 예제의 극단적 버전입니다.

## HW10 6: 두 트릭으로 직접 최적화
$\min_{\mu,\sigma>0}\ \mathbb E_{X\sim N(\mu,\sigma^2)}[X\sin X]+\frac12(\mu-1)^2+\sigma-\log\sigma$

<details>
<summary>힌트 1: 공통</summary>

$\sigma=e^\tau$로 바꾸면 제약이 사라집니다. 뒤의 두 항($\frac12(\mu-1)^2$, $\sigma-\log\sigma$)은 **기댓값이 아니라서** 보통 미분으로 처리합니다. 트릭이 필요한 건 첫 항뿐입니다.
</details>

<details>
<summary>🔒 힌트 2: (a) log-derivative</summary>

$\log$ 정규분포 밀도를 $\mu$와 $\tau$로 미분하세요. $\log p=-\frac{(x-\mu)^2}{2e^{2\tau}}-\tau+\text{상수}$. 각각의 미분에 $X\sin X$를 곱해서 표본 평균.
</details>

<details>
<summary>🔒 힌트 3: (b) 재매개변수화</summary>

$X=\mu+e^\tau Y$, $Y\sim N(0,1)$. $\frac{d}{dx}(x\sin x)$에 연쇄법칙으로 $\partial X/\partial\mu$, $\partial X/\partial\tau$를 곱하세요. PyTorch로 짜면 `X = mu + torch.exp(tau)*Y` 후 `.backward()`로 자동입니다. 이게 VAE 코드의 `reparametrization_trick` 함수(D24)와 같은 모양입니다.
</details>

검증: 두 방법이 **같은 $(\mu,\sigma)$ 근처로** 가야 합니다. 같은 학습률·반복 수에서 어느 쪽 경로가 더 매끄러운지 그래프로 비교해서 답안에 넣으세요.

---

## 구술고사 예상 질문 ★
1. **몬테카를로 추정의 오차는 표본 수에 따라 어떻게 줄어드나요?** → 표준편차 $\propto1/\sqrt N$.
2. **중요도 샘플링은 언제 유용한가요? 최적 분포는?** → 드문 사건. $g^\star\propto\phi f$, 하지만 정규화 상수가 답이라 직접 못 씀.
3. **log-derivative 트릭을 유도하세요.** → $\nabla f=f\nabla\log f$로 다시 기댓값 꼴로.
4. **재매개변수화 트릭이 왜 분산이 작은가요?** → $\phi$의 기울기 정보를 직접 쓰기 때문. log-derivative는 $\phi$ 값만 보고 "점수 함수"와 곱하므로 $\phi$ 크기에 따라 출렁임.
5. **이산 분포(토큰)에서는 어느 트릭을 쓰나요?** → log-derivative. 재매개변수화는 미분 가능한 변환이 필요해서 이산 샘플링엔 바로 못 씀. 그래서 LLM 강화학습은 정책 경사 계열.

## 셀프 체크
<details>
<summary>Q1. MC 추정의 표준오차를 0.01에서 0.001로 줄이려면 표본을 몇 배?</summary>

100배.
</details>

<details>
<summary>Q2. $\mathbb E_{X\sim f_\theta}[\nabla_\theta\log f_\theta(X)]$는?</summary>

0. $\int f\nabla\log f=\int\nabla f=\nabla\int f=\nabla1=0$. 이게 HW10 1 힌트의 핵심이고, 정책 경사에서 **기준값(baseline)**을 빼도 기울기가 편향되지 않는 이유입니다.
</details>

<details>
<summary>Q3. $X\sim N(\mu,\sigma^2)$를 재매개변수화하면?</summary>

$X=\mu+\sigma Y$, $Y\sim N(0,1)$.
</details>

---

## 다음 시간 (Day 21)
**Ch5 시작** 1–32쪽: 오토인코더, **이상탐지**, 1D 흐름 모델 + HW9 1(AE로 MNIST 대 KMNIST 이상탐지) + HW8 4(일반화 역CDF 샘플링).

---

# (휴식일) 1/3 일 — 3주 복습
1. **Ch3 정리 노트 다시 읽기 (40분)**: D17에 만든 한 장을 보고, 앞면 표를 가린 채 연도·모델·아이디어를 말로 복원.
2. **ChA 백지 유도 (40분)**: 오늘의 13쪽(log-derivative)과 16쪽(재매개변수화) 식을 해설 없이 유도. Q2(점수 함수의 기댓값 = 0)도 함께.
3. **밀린 숙제**: D14에서 고른 안 기준으로 처리. Ch5는 140쪽으로 가장 길고 수식이 많으니, Ch3·Ch4 숙제는 **오늘까지** 정리하고 넘어가는 걸 권합니다.

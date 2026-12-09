# Day 24 해설 — Ch5 (58–90쪽): VAE, ELBO, 재매개변수화 ★

> **오늘의 한 줄**: 잠재변수 모델의 우도 $p_\theta(x)=\mathbb E_{Z\sim p_Z}[p_\theta(x|Z)]$는 직접 계산할 수 없다. VAE는 이걸 **중요도 샘플링**(ChA)으로 추정하되, 데이터마다 최적 분포를 따로 구하는 대신 **인코더 신경망 $q_\phi(z|x)$가 한 번에 내놓게**(상각 추론) 하고, 로그를 기댓값 밖으로 꺼낸 **하한(ELBO)**을 최대화한다. 그 하한과 진짜 로그 우도의 차이가 정확히 **KL 발산**이다.

| 항목 | 내용 |
|---|---|
| 범위 | `lectures/ch5_unsupervised.pdf` 58–90쪽 |
| 코드 | 아래 "MNIST AE → VAE 바꾸기" 실습(맥북 권장) / `ch5_code` 37–45번 칸(CIFAR 말 VAE) 읽기 |
| 숙제 | HW9 4 (연속 KL ≥ 0, 독립이면 합), HW9 5 (가우시안 KL 공식), HW9 6 (하한 최대화가 정확해지는 조건) |
| 예상 시간 | 읽기 3시간 + 실습 1.5시간 + HW9 4 1시간 + HW9 5 1.5시간 + HW9 6 1시간 |
| 목표 | ELBO를 **두 가지 방법**(Jensen, KL)으로 유도하고, 표준 VAE 손실을 "재구성 + KL"로 쓸 수 있으면 성공 ★ 구술 최빈출 |

> ⚠️ 🔒 표시는 숙제 풀이와 겹치는 부분입니다. 63–90쪽의 핵심 식은 PDF에 **그림으로** 들어 있어 아래에 풀어 썼습니다. 강의록의 옛 숙제 번호: 78쪽 "hw6" → **HW9 5**, 85쪽 "hw 8 problem 8" → **HW10 1**, 90쪽 "hw 8 problem 2" → **HW9 6**, 69쪽 "hw 9" → **HW11 1**.

---

## 58–59쪽: 조건부 밀도 복습
$p(z|x)p_X(x)=p(x,z)$, 베이즈: $p(z|x)=\dfrac{p(x|z)p_Z(z)}{p_X(x)}$. 오늘 내내 쓰는 식입니다.

## 60–64쪽: 잠재변수 모델
**가정**: 데이터 $X$ 뒤에 "본질적인 구조"를 담은 잠재변수 $Z$가 있고, $X$는 $Z$가 정해지면 **조금만** 무작위로 생성된다. (예: $Z$ = 고양이의 자세·털 색·표정, $X$ = 사진)

- **생성**: $Z\sim p_Z$ (보통 $N(0,I)$), $X\sim p_\theta(x|Z)$ (신경망이 분포의 **파라미터**를 출력)
- **우도**: $p_\theta(x)=\int p_\theta(x|z)p_Z(z)\,dz=\mathbb E_{Z\sim p_Z}[p_\theta(x|Z)]$
- **학습**: $\max_\theta\sum_i\log p_\theta(X_i)$

82쪽 요약: 신경망은 무작위 값을 직접 내놓지 않고 **무작위 샘플링의 파라미터**를 내놓습니다.

## 65–67쪽: 기댓값을 어떻게 계산하나
$Z$가 이산이고 값이 몇 개 없으면 그냥 다 더함(가우시안 혼합, 66–67쪽). $Z$가 연속이거나 값이 많으면 → 몬테카를로.

## 70쪽: 왜 그냥 $Z\sim p_Z$로 뽑으면 안 되나
가우시안 혼합 예에서 $X_i$가 군집 A 근처에 있으면 $p_\theta(X_i|Z=B)\approx0$, $p_\theta(X_i|Z=C)\approx0$. 뽑은 $Z$의 2/3가 **쓸모없습니다**. 고차원에서는 거의 전부 쓸모없어집니다. → ChA 8쪽 "드문 사건"과 같은 상황 → **중요도 샘플링** 필요.

## 71–74쪽: 최적 분포는 사후분포, 그런데 못 쓴다
- $X_i$마다 최적의 중요도 분포는 $q_i^\star(z)=p_\theta(z|X_i)$ (**참 사후분포**). ChA 10쪽 $g^\star\propto\phi f$에서 $\phi=p_\theta(X_i|z)$, $f=p_Z$를 넣은 것.
- 그런데 정규화 상수가 $p_\theta(X_i)$ = 우리가 모르는 값 → ChA 11쪽처럼 **KL로 근사** 분포를 찾자.
- 데이터마다 따로 최적화하면 $N$개 문제(비상각 추론, 73쪽) → 너무 비쌈.
- **상각 추론(amortized inference, 74쪽)**: 신경망 $q_\phi(z|x)$ 하나가 모든 $x$에 대해 근사 사후분포를 출력. 개별 최적화보다 덜 정확하지만 훨씬 빠름. 이게 **인코더**입니다.

## 75–77쪽: 인코더와 디코더의 목적함수가 같다 ★
인코더 목적(75쪽): $\min_\phi D_{KL}\big(q_\phi(\cdot|X_i)\,\|\,p_\theta(\cdot|X_i)\big)$. 펼쳐서 $\phi$와 무관한 $\log p_\theta(X_i)$를 버리면
$$\max_\phi\ \mathbb E_{Z\sim q_\phi(\cdot|X_i)}\left[\log\frac{p_\theta(X_i|Z)p_Z(Z)}{q_\phi(Z|X_i)}\right]$$
디코더 목적(76쪽): 근사 최대우도. $\log p_\theta(X_i)=\log\mathbb E_q\big[\frac{p(X_i|Z)p(Z)}{q(Z|X_i)}\big]$에서 **로그를 기댓값 밖으로** 꺼내면 위와 **같은 식**.

→ 둘을 합쳐 동시에 최대화(77쪽):
$$\boxed{\mathrm{VLB}_{\theta,\phi}(X_i)=\mathbb E_{Z\sim q_\phi(\cdot|X_i)}\left[\log\frac{p_\theta(X_i|Z)\,p_Z(Z)}{q_\phi(Z|X_i)}\right]}$$
이름: 변분 하한(VLB) = **ELBO**(evidence lower bound).

## 78–81쪽: 표준 VAE
| 구성 | 선택 |
|---|---|
| 사전분포 $p_Z$ | $N(0,I)$ |
| 인코더 $q_\phi(z\mid x)$ | $N(\mu_\phi(x),\Sigma_\phi(x))$, $\Sigma_\phi$는 **대각** |
| 디코더 $p_\theta(x\mid z)$ | $N(f_\theta(z),\sigma^2I)$ |

VLB를 정리하면
$$\mathrm{VLB}=\underbrace{-\frac{1}{2\sigma^2}\mathbb E_q\|X_i-f_\theta(Z)\|^2}_{\text{재구성}}\ \underbrace{-\ D_{KL}\big(N(\mu_\phi,\Sigma_\phi)\,\|\,N(0,I)\big)}_{\text{잠재 분포 정규화}}+\text{상수}$$
KL 항은 닫힌 식이 있고(HW9 5), 대각 가우시안 대 표준정규면 차원마다
$$D_{KL}=\tfrac12\left(\sigma_j^2+\mu_j^2-1\right)-\log\sigma_j$$

**재매개변수화 (79쪽)**: $Z=\mu_\phi(X)+\Sigma_\phi^{1/2}(X)\,\varepsilon$, $\varepsilon\sim N(0,I)$. ChA 16쪽 그대로. 이제 기댓값이 $\phi$와 무관한 $\varepsilon$에 대한 것이라 미분과 순서를 바꿀 수 있습니다.

**생성 (81쪽)**: 인코더는 버리고 $Z\sim N(0,I)$ → 디코더.

## 83–85쪽: 학습
- 재매개변수화(83쪽): 데이터 $X_i$를 고르고 $\varepsilon_i$를 뽑아 VLB를 계산하고 역전파. 보통 배치로.
- log-derivative(84–85쪽): 재매개변수화 없이도 가능(HW10 1이 그 계산). 분산이 커서 잘 안 씀.

## 86쪽: 왜 "오토인코더"인가
VLB = 재구성 손실(AE와 같음) + **인코더 출력에 대한 정규화**(AE엔 없음). $\sigma$가 둘 사이 **가중치**를 정합니다. AE의 잠재 공간이 듬성듬성했던 문제(D21 13번 칸 보간)를 KL 항이 고칩니다. 잠재 분포를 $N(0,I)$ 근처로 모아 두니 **아무 데서나 뽑아도** 그럴듯한 출력이 나옵니다.

## 87–90쪽: 하한은 얼마나 정확한가 ★★
**유도 1: Jensen (88쪽)**
$$\log p_\theta(X)=\log\mathbb E_q\!\left[\frac{p_\theta(X|Z)p_Z(Z)}{q_\phi(Z|X)}\right]\ \ge\ \mathbb E_q\!\left[\log\frac{p_\theta(X|Z)p_Z(Z)}{q_\phi(Z|X)}\right]=\mathrm{VLB}$$
($\log$가 오목). 간격이 얼마인지는 알려 주지 않음.

**유도 2: KL (89쪽)** — $p_\theta(X|Z)p_Z(Z)=p_\theta(Z|X)p_\theta(X)$를 대입하면
$$\log p_\theta(X)=\mathrm{VLB}_{\theta,\phi}(X)+D_{KL}\big(q_\phi(\cdot|X)\,\|\,p_\theta(\cdot|X)\big)$$
**간격 = 근사 사후분포와 참 사후분포의 KL.** KL ≥ 0(HW9 4)이라 하한이고, 인코더가 참 사후분포를 정확히 맞히면 간격 0.

**90쪽**: 인코더가 충분히 강력하면 VLB 최대화 = 로그 우도 최대화. 그 추상적 증명이 **HW9 6**.

> 구술 팁: "ELBO를 유도해 보세요"라고 하면 **유도 2**로 답하세요. 간격의 정체까지 보여 주므로 한 단계 위의 답입니다.

---

## 코드 실습
### (권장) MNIST 오토인코더를 VAE로 바꾸기 (1.5시간)
D21의 `ch5_code` 0–13번 칸을 복사해서 고칩니다. 맥북에서 몇 분이면 학습됩니다.

| 바꿀 곳 | 방법 |
|---|---|
| 인코더 출력 | 마지막 층을 두 개로: `mu`, `log_std` (각 32차원). 마지막 ReLU 제거 |
| 재매개변수화 | `z = mu + torch.exp(log_std) * torch.randn_like(mu)` |
| 손실 | 재구성 + KL. 37번대 칸의 `kl_div` 함수를 그대로 가져와도 됨 |
| 보간 (12–13번 칸) | `z1`, `z2`로 `mu`를 쓰기 |

**관찰**: 4→1 보간의 중간 이미지가 AE보다 "숫자다운가"? `torch.randn(16, 32)`를 디코더에 넣었을 때 숫자가 나오는가(AE로 해 보면 대부분 잡음)? 이 두 장의 비교 그림은 README에 쓸 만합니다.

### `ch5_code` 37–45번 칸: CIFAR 말(horse) VAE 읽기
39번 칸에 `device = torch.device('cuda:2')`가 박혀 있습니다. 실행하려면 Day 6의 `mps` 코드로 바꾸세요. 말 사진 5,000장, 에폭당 20배치라 맥북으로도 돌릴 수는 있지만 200 에폭은 오래 걸릴 수 있으니 50 에폭으로 줄여서 시도하세요.

| 칸 | 볼 것 | 연결 |
|---|---|---|
| 43 | `reparametrization_trick`: `randn_like(mu)*log_std.exp()+mu` | 79쪽 |
| 43 | `kl_div`: `-log_std - 0.5 + (exp(2*log_std) + mu**2)*0.5` | 위의 차원별 KL 공식 그대로 |
| 45 | `loss = recon_loss*5000 + regularizer` | 아래 🔍 |

> 🔍 **5000은 어디서 왔나**: `recon_loss`는 `MSELoss`라 3072(=3×32×32)차원의 **평균** 제곱 오차입니다. 그러면 이미지 하나당 재구성 항은 $\frac{5000}{3072}\|x-f(z)\|^2\approx1.63\|x-f(z)\|^2$이고, 78쪽의 $\frac{1}{2\sigma^2}$와 맞추면 $\sigma^2\approx0.31$, $\sigma\approx0.55$입니다. 즉 5000은 **디코더 분산 $\sigma$를 고른 것**과 같습니다(86쪽). 이 숫자를 키우면 재구성은 선명해지고 생성 품질(사전분포와의 일치)은 나빠지는 쪽으로 균형이 움직입니다. 이 해석을 말할 수 있으면 VAE 코드를 "읽은" 것입니다.

---

## HW9 4: 연속 확률변수의 KL
<details>
<summary>🔒 힌트</summary>

(a) $-\log$가 볼록이라는 점과 Jensen. $D_{KL}=\mathbb E_{X\sim f}\!\left[-\log\frac{g(X)}{f(X)}\right]\ge-\log\mathbb E_f\!\left[\frac{g}{f}\right]$. 마지막 기댓값은? (D19 HW8 3 (a)와 같은 뼈대)
(b) 독립이면 밀도가 곱으로 쪼개지고, 로그가 곱을 합으로 바꿉니다. 그다음 각 항의 적분에서 **다른 변수들을 적분해 없애는** 단계(주변화)를 빠뜨리지 마세요.
</details>

## HW9 5: 가우시안 KL 공식
<details>
<summary>힌트 1: 구조</summary>

$D_{KL}=\mathbb E_{X\sim N_0}[\log p_0(X)-\log p_1(X)]$. 두 로그 밀도를 쓰면 (상수항) + (행렬식 항) + (이차형식 항 두 개)가 나옵니다. 행렬식 항에서 $\log\frac{\det\Sigma_1}{\det\Sigma_0}$이 나옵니다.
</details>

<details>
<summary>🔒 힌트 2: 이차형식의 기댓값 = 트레이스 트릭</summary>

$\mathbb E[v^\top Mv]=\mathbb E[\mathrm{tr}(Mvv^\top)]=\mathrm{tr}(M\,\mathbb E[vv^\top])$. 
- $\mathbb E_{X\sim N_0}[(X-\mu_0)^\top\Sigma_0^{-1}(X-\mu_0)]=\mathrm{tr}(I)=d$
- $\mathbb E_{X\sim N_0}[(X-\mu_1)^\top\Sigma_1^{-1}(X-\mu_1)]$은 $X-\mu_1=(X-\mu_0)+(\mu_0-\mu_1)$로 쪼개면 교차항이 0이 되고 트레이스 항과 평균 차이 항이 남습니다.

다 되면 $\Sigma_1=I,\mu_1=0$, $\Sigma_0$ 대각을 넣어서 위의 차원별 공식과 `kl_div` 함수가 나오는지 확인하세요.
</details>

## HW9 6: 하한 최대화가 정확해지는 조건
<details>
<summary>🔒 힌트</summary>

- 먼저 $f(\theta)=\max_\phi g(\theta,\phi)$를 보이세요: $g=f-h\le f$이고, $h(\theta,\phi)=0$인 $\phi$가 존재하니 최댓값이 $f(\theta)$로 **달성**됩니다.
- 그러면 Hint의 $\sup_{\theta,\phi}g=\sup_\theta\sup_\phi g=\sup_\theta f$.
- 집합의 등호는 양쪽 포함관계 두 개로: $\theta^\star\in\arg\max f$이면 짝이 되는 $\phi$가 있어서 $(\theta^\star,\phi)\in\arg\max g$; 역으로 $(\theta,\phi)\in\arg\max g$이면 $f(\theta)\ge g(\theta,\phi)=\max g=\max f$.
- Remark와 연결: $f=\log p_\theta$, $g=$VLB, $h=$KL 간격(89쪽).
</details>

---

## 구술고사 예상 질문 ★★
1. **ELBO를 유도하고, 로그 우도와의 차이가 무엇인지 말하세요.** → 유도 2. 차이 = $D_{KL}(q_\phi(\cdot|x)\|p_\theta(\cdot|x))$.
2. **VAE 손실의 두 항은 각각 무슨 역할인가요?** → 재구성(데이터 충실), KL(잠재 분포를 사전분포 근처로 → 생성 가능, 매끄러운 잠재 공간).
3. **재매개변수화 트릭은 왜 필요한가요?** → 샘플링 단계를 미분 가능하게 해서 인코더로 기울기를 흘림, 분산이 작음(ChA).
4. **AE와 VAE의 차이는?** → 결정론적 압축 vs 확률적 잠재변수 모델, KL 정규화 유무, 생성 가능 여부.
5. **상각 추론이란?** → 데이터마다 사후분포를 따로 최적화하지 않고, 신경망 하나가 모든 입력의 근사 사후분포를 출력.
6. **VAE 생성 이미지가 흐릿한 이유는?** (보충) → 가우시안 디코더 = 제곱 오차라서 여러 그럴듯한 출력의 **평균**을 내는 경향, KL과의 균형. GAN과 대비(D26).

## 셀프 체크
<details>
<summary>Q1. 인코더가 $\mu=0$, $\sigma=1$만 출력하면 KL 항은? 그게 좋은 상황인가요?</summary>

KL = 0. 하지만 잠재변수가 입력 정보를 전혀 담지 않아 재구성이 엉망입니다(사후분포 붕괴). 두 항의 줄다리기가 VAE의 본질입니다.
</details>

<details>
<summary>Q2. 1차원에서 $\mu=1,\sigma=1$인 근사 사후분포와 $N(0,1)$의 KL은?</summary>

$\frac12(1+1-1)-\log1=0.5$.
</details>

<details>
<summary>Q3. 생성할 때 인코더가 필요한가요?</summary>

아니요. $Z\sim N(0,I)$ → 디코더만. 인코더는 학습(그리고 인코딩)용입니다.
</details>

---

## 다음 시간 (Day 25)
Ch5 91–95쪽: VQ-VAE, β-VAE + VAE 복습 + HW11 1–2(IWAE 하한, 학습 가능한 사전분포) + HW11 3(흐름 모델로 이상탐지).

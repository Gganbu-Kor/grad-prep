# Day 27 해설 — Ch5 (116–140쪽): f-발산, GAN = JS 발산, f-GAN, WGAN

> **오늘의 한 줄**: 판별기가 무한히 강하다고 가정하면 GAN은 **JS 발산을 최소화**하는 것과 같다. 거꾸로, 아무 f-발산이나 **볼록 켤레**로 "최댓값 문제"로 바꾸면 그 최대화를 판별기에 맡길 수 있다(f-GAN). WGAN은 발산 대신 **흙을 옮기는 최소 비용(바서슈타인 거리)**을 쓰고, 그 쌍대 문제에서 판별기가 **1-립시츠**여야 한다는 조건이 나온다.

| 항목 | 내용 |
|---|---|
| 범위 | `lectures/ch5_unsupervised.pdf` 116–140쪽 (Ch5 끝) |
| 코드 | `hw12/swiss_roll.py` (VAE 버전) |
| 숙제 | HW12 2 (가중치가 다른 GAN = f-발산), HW12 3 (Swiss roll VAE) |
| 예상 시간 | 읽기 3시간 + HW12 2 1.5시간 + HW12 3 2.5시간 |
| 목표 | "최적 판별기 → JS 발산" 유도를 백지에서 할 수 있으면 성공 ★ |

> ⚠️ 🔒 표시는 숙제 풀이와 겹치는 부분입니다. 116–137쪽 식은 대부분 그림이라 아래에 풀어 썼습니다. 이 구간은 Ch5에서 수학이 가장 무겁습니다. D14에서 C안을 골랐다면 **118–120쪽(GAN = JS)과 135–139쪽(WGAN 개념)만** 하고 f-GAN은 표만 읽으세요.

---

## 116–117쪽: f-발산과 JS 발산
$$D_f(p\|q)=\int q(x)\,f\!\left(\frac{p(x)}{q(x)}\right)dx,\quad f\text{ 볼록},\ f(1)=0$$
- $f(u)=u\log u$ → $D_{KL}(p\|q)$, $f(u)=-\log u$ → $D_{KL}(q\|p)$ (D19 HW8 3에서 확인한 것)
- **JS 발산**: $m=\frac{p+q}2$일 때 $D_{JS}(p\|q)=\frac12D_{KL}(p\|m)+\frac12D_{KL}(q\|m)$. 대칭이고 $\log2$ 이하로 유계.

## 118–120쪽: GAN ≈ JS 발산 최소화 ★
생성기를 고정하고 판별기가 **아무 함수나** 될 수 있다고 하면, 판별기 목적은
$$\int\Big[p_{\text{true}}(x)\log D(x)+p_\theta(x)\log(1-D(x))\Big]dx$$
적분 안을 **$x$마다 따로** 최대화하면 됩니다. $a\log D+b\log(1-D)$를 $D$로 미분해 0으로 두면
$$D^\star(x)=\frac{p_{\text{true}}(x)}{p_{\text{true}}(x)+p_\theta(x)}$$
이걸 대입해서 정리하면
$$\max_D(\cdots)=-\log4+2\,D_{JS}(p_{\text{true}}\|p_\theta)$$
→ **생성기는 JS 발산을 최소화**합니다. 최솟값은 $p_\theta=p_{\text{true}}$일 때, 그때 $D^\star\equiv\frac12$ (HW11 4의 "50:50" Remark).

> 직접 해 보세요(20분): $-\log4$가 어디서 나오는지. $\log\frac{p}{p+q}=\log\frac{p}{(p+q)/2}-\log2$로 쓰면 보입니다. **HW12 2가 이 계산의 일반화**입니다.

## 121–134쪽: f-GAN
**방향을 뒤집기**: GAN은 미니맥스에서 출발해서 JS로 해석했는데, f-GAN은 f-발산에서 출발해서 미니맥스를 **만듭니다**.

### 볼록 켤레 (123–125쪽)
$$f^*(t)=\sup_u\{tu-f(u)\},\qquad f\text{가 좋은 볼록 함수면 }f^{**}=f,\ \text{즉 }f(u)=\sup_t\{tu-f^*(t)\}$$

### 변분 표현 (126쪽)
$f(p/q)$ 자리에 위의 sup을 넣고, $t$를 $x$마다 고를 수 있게 함수 $T(x)$로 바꾸면
$$D_f(p\|q)=\sup_T\ \mathbb E_{X\sim p}[T(X)]-\mathbb E_{X\sim q}[f^*(T(X))]$$
$T$를 신경망 $D_\phi$로 근사하면 하한, 그리고 **최대화 = 판별기 학습**.

### f-GAN 미니맥스 (127쪽)
$$\min_\theta\max_\phi\ \mathbb E_{X\sim p_{\text{true}}}[D_\phi(X)]-\mathbb E_{Z}[f^*(D_\phi(G_\theta(Z)))]$$

### 출력 활성화 $\rho$ (130–134쪽)
$f^*$가 어떤 $t$에서 $\infty$이면 판별기 출력을 그 구간 안에 가둬야 합니다. $D_\phi=\rho(\tilde D_\phi)$로 일대일 함수를 씌웁니다.

| 발산 | $f^*(t)$ | $\rho(r)$ | $f^*(\rho(r))$ |
|---|---|---|---|
| KL (128쪽) | $e^{t-1}$ | (없음, $D\mapsto D+1$ 치환) | — |
| 제곱 헬링거 (129, 132쪽) | $\frac{t}{1-t}$ ($t<1$) | $1-e^{-r}$ | $e^r-1$ |
| 역 KL (133쪽) | $-1-\log(-t)$ ($t<0$) | $-e^r$ | $-1-r$ |
| **표준 GAN** (134쪽) | — | $\log\sigma(r)$ | $-\log(1-\sigma(r))$ |

마지막 줄을 대입하면 $\mathbb E[\log\sigma(\tilde D(X))]+\mathbb E[\log(1-\sigma(\tilde D(G(Z))))]$, 즉 **원래 GAN이 f-GAN의 한 경우**입니다. 판별기 끝의 시그모이드가 바로 이 $\rho$입니다.

---

## 135–139쪽: WGAN ★
### 바서슈타인 거리 (135–136쪽)
$$W(p,q)=\inf_{\gamma:\ \text{주변분포가 }p,q}\ \mathbb E_{(X,Y)\sim\gamma}\|X-Y\|$$
"모래 더미 $p$를 $q$ 모양으로 옮기는 **최소 운반 비용**" (earth mover's distance). 136쪽 그림의 출처가 강의자 본인의 논문입니다.

> (보충, WGAN 논문의 동기) 두 분포의 **받침(support)이 겹치지 않으면** JS 발산은 거리와 상관없이 상수($\log2$)라서 생성기에 쓸모 있는 기울기를 주지 못합니다. 바서슈타인 거리는 분포가 얼마나 떨어져 있는지에 따라 **연속적으로** 변합니다. 고차원에서 생성 분포와 데이터 분포는 처음엔 거의 겹치지 않으니 이 차이가 중요합니다.

### 칸토로비치-루빈스타인 쌍대 (137쪽)
$$W(p,q)=\sup_{\|T\|_{\text{Lip}}\le1}\ \mathbb E_{p}[T(X)]-\mathbb E_{q}[T(X)]$$
→ WGAN: $\min_\theta\max_{\phi:\ D_\phi\text{ 1-립시츠}}\ \mathbb E[D_\phi(X)]-\mathbb E[D_\phi(G_\theta(Z))]$. 판별기 출력에 시그모이드가 없고(확률이 아니라 **점수**), 대신 **1-립시츠 제약**이 붙습니다.

### 스펙트럼 정규화 (138–139쪽)
MLP에서 각 층 가중치의 최대 특잇값 $\|A_i\|_{op}\le1$이고 활성화가 1-립시츠(ReLU, tanh)면 전체가 1-립시츠(충분조건). 상승 단계 뒤에 **근사 투영**(최대 특잇값을 거듭제곱법으로 추정해서 나눔)을 합니다. → D23의 투영 경사법이 여기서 다시 나옵니다.

> (보충) 원래 WGAN 논문은 가중치를 작은 구간으로 **자르는(clipping)** 방법을 썼고, 이후 판별기 기울기 노름에 벌점을 주는 WGAN-GP가 널리 쓰였습니다. 강의록은 스펙트럼 정규화를 소개합니다.

## 140쪽: 결론
AE, 흐름, VAE, GAN. "생성 모델은 수식에 수학을 더 많이 쓴다. 이 장은 그 수학적 기초의 가벼운 입문이었다." Ch5 끝.

---

## HW12 2: 두 오류에 가중치가 다른 GAN
$\max_\phi\ \mathbb E_{p_{\text{true}}}[\log D_\phi]+\lambda\,\mathbb E_{p_\theta}[\log(1-D_\phi)]$

<details>
<summary>힌트 1: 118–120쪽을 그대로 따라가기</summary>

판별기가 무한히 표현력이 있으면 $x$마다 따로 최대화. $a\log D+\lambda b\log(1-D)$의 최대점을 구하세요($a=p_{\text{true}}(x)$, $b=p_\theta(x)$).
</details>

<details>
<summary>🔒 힌트 2: f-발산 꼴로 만들기</summary>

최대점을 대입한 뒤, 적분을 $\int p_\theta(x)\,[\cdots]\,dx$ 꼴로 묶고 $u=p_{\text{true}}/p_\theta$로 치환하세요. 괄호 안이 $u\log\frac{u}{u+\lambda}+\lambda\log\frac{\lambda}{\lambda+u}$가 나옵니다. 문제의 $f$와 비교하면 **상수** $(1+\lambda)\log(1+\lambda)-\lambda\log\lambda$만 다른데, $\int p_\theta=1$이라 상수는 $\theta$ 최소화에 영향이 없습니다. 그 상수는 $f(1)=0$을 맞추려고 붙인 것입니다. $f$가 볼록인지도 2차 도함수로 확인하세요.
</details>

## HW12 3: Swiss roll VAE ★
2차원 데이터, **1차원 잠재변수**. 작은 모델이라 맥북 CPU로 충분합니다.

### 시작 코드에서 먼저 고칠 것
> ⚠️ `swiss_roll.py`는 그대로 실행하면 멈춥니다(코드를 읽고 확인한 문제들).
> 1. 위쪽의 그림 그리는 코드가 `data = make_swiss_roll()`보다 **먼저** `data`를 써서 `NameError`. `data = make_swiss_roll()`을 그 앞으로 옮기세요.
> 2. `SwissRollDataset`의 `torch.from_numpy(data)`는 **float64**라 float32 신경망과 곱할 때 dtype 에러가 납니다. `.float()`를 붙이세요. (MPS는 float64를 아예 지원하지 않습니다.)
> 3. 시작 코드의 `batch_size = 128`, `num_epochs = 5000`, `reg_coeff = 500`은 PDF와 다릅니다. **PDF 기준(배치 64, 2000 에폭, $\sigma=1/\sqrt{150}$)**으로 맞추세요.
> 4. `seaborn`이 없으면 `pip install seaborn`.

<details>
<summary>힌트 1: 모델</summary>

- 인코더: 2 → 128 → 128 → **2** (μ와 log σ, 각각 1차원). 첫 은닉층 뒤 `LeakyReLU(0.2)`, 둘째 뒤 `Tanh`, 출력층 뒤 없음.
- 디코더: 1 → 64 → 64 → 2, 같은 활성화 패턴.
- 옵티마이저 하나에 두 모델 파라미터를 같이(D24 `ch5_code` 43번 칸 방식).
</details>

<details>
<summary>🔒 힌트 2: 손실의 숫자</summary>

$-\log p_\theta(X|Z)=\frac{1}{2\sigma^2}\|X-f_\theta(Z)\|^2+\text{상수}$이고 $\sigma=1/\sqrt{150}$이면 $\frac{1}{2\sigma^2}=75$. KL은 1차원 공식 $\frac12(\sigma_\phi^2+\mu_\phi^2-1)-\log\sigma_\phi$. 배치에서는 표본마다 (재구성 + KL)을 계산해서 평균.
</details>

<details>
<summary>힌트 3: 결과 보기</summary>

학습 후 $Z\sim N(0,1)$을 2,000개 뽑아 디코더에 넣고 `show_data`로 그리세요. 소용돌이가 보이면 성공. 잠재변수가 1차원이라 **소용돌이를 따라가는 "위치"**를 $z$가 담게 됩니다. $z$를 −3부터 3까지 순서대로 넣고 출력 점을 선으로 이으면 그게 눈에 보입니다. 끊긴 부분이 있다면 VAE가 연속 곡선을 완벽히 펴지 못한 것입니다.
</details>

---

## 구술고사 예상 질문 ★
1. **GAN이 JS 발산을 최소화한다는 것을 보이세요.** → 최적 판별기 $D^\star=p/(p+q)$, 대입하면 $-\log4+2D_{JS}$.
2. **f-GAN의 핵심 아이디어는?** → 볼록 켤레로 f-발산을 sup 문제로 바꾸고 sup의 함수를 판별기로.
3. **WGAN이 기존 GAN보다 나은 점은?** → 받침이 겹치지 않아도 의미 있는 기울기(바서슈타인 거리는 연속적), 판별기 점수가 학습 진행 지표로 더 의미 있음.
4. **WGAN의 판별기에 왜 립시츠 제약이 필요한가?** → KR 쌍대 표현이 1-립시츠 함수 집합 위의 sup이라서. 없으면 값이 무한대로 발산 가능.
5. **스펙트럼 정규화는 무엇을 보장하나?** → 층마다 최대 특잇값 ≤ 1 + 1-립시츠 활성화 → 전체 1-립시츠(충분조건).

## 셀프 체크
<details>
<summary>Q1. $p_\theta=p_{\text{true}}$일 때 원래 GAN의 판별기 목적함수 최댓값은?</summary>

$D^\star=\frac12$, 값 $=\log\frac12+\log\frac12=-\log4$. JS = 0.
</details>

<details>
<summary>Q2. $f(u)=u\log u$의 볼록 켤레는?</summary>

$\frac{d}{du}(tu-u\log u)=t-\log u-1=0$ → $u=e^{t-1}$, 대입하면 $f^*(t)=e^{t-1}$. 128쪽 표와 일치.
</details>

---

## 다음 시간 (Day 28)
**전체 정리 노트 완성** + HW12 4(Swiss roll GAN). 오늘 만든 VAE 결과와 나란히 비교합니다.

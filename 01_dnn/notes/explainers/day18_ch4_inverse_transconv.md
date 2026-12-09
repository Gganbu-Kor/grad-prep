# Day 18 해설 — Ch4 (1–33쪽): 역문제, DnCNN, 초해상도, 전치 합성곱

> **오늘의 한 줄**: 분류는 공간을 **줄이는** 일이었다. 잡음 제거·초해상도·분할처럼 출력도 이미지인 문제는 공간을 다시 **늘려야** 한다. 그 도구가 **전치 합성곱**이고, 이름 그대로 합성곱 행렬 $A$의 **전치 $A^\top$**를 곱하는 연산이다.

| 항목 | 내용 |
|---|---|
| 범위 | `lectures/ch4_cnn_other_tasks.pdf` 1–33쪽 |
| 코드 | 강의록 32쪽 `trans_conv` 함수 + 아래 검증 실습. `ch4_code`는 **읽기만** (아래 이유) |
| 숙제 | HW7 4 (합성곱 신경망의 역전파), HW8 1 (평균 풀링의 전치), HW8 2 (최근접 업샘플링 = 전치 합성곱) |
| 예상 시간 | 읽기 2시간 + 검증 실습 1시간 + HW7 4 2시간 + HW8 1–2 1.5시간 |
| 목표 | "전치 합성곱은 합성곱의 **역**이 아니라 **전치**다"를 수식과 코드로 보여 줄 수 있으면 성공 ★ |

> ⚠️ 🔒 표시는 숙제 풀이와 겹치는 부분입니다.

> 📌 **일정표 정정**: 일정표에 "ch4_code 전치 합성곱"이라고 적었는데, `ch4_code`에는 전치 합성곱만 따로 다루는 칸이 없습니다. 들어 있는 것은 DnCNN(0–1번), SRCNN(2–3번), VDSR(4–5번), U-Net(6–8번), FCN(9–10번)이고, 기록된 학습 시간이 강의 측 GPU로도 **2시간~7시간대**입니다(데이터도 수 GB). 그래서 오늘 코드는 강의록 32쪽 함수로 대신합니다.

---

## 2–6쪽: 역문제
$$\mathcal A(X_{\text{true}})+\varepsilon=Y$$
- $X_{\text{true}}$: 알고 싶은 신호 (깨끗한 사진)
- $\mathcal A$: 측정 과정 (잡음, 흐림, 다운샘플링, MRI의 푸리에 측정…)
- $Y$: 실제로 얻은 측정값

목표는 $\mathcal A^{-1}$의 근사. $\mathcal A$가 역행렬이 없어도(정보가 손실돼도) "실용적으로 쓸 만한 역"을 찾습니다.

### 6쪽: 무엇을 아느냐에 따라 손실이 달라진다 ★
| 가진 것 | 손실 | 예 |
|---|---|---|
| $(X_i,Y_i)$ 쌍, $\mathcal A$ 모름 | $\sum\Vert f_\theta(Y_i)-X_i\Vert$ | 실제 잡음 사진과 깨끗한 사진 쌍 |
| $X_i$와 $\mathcal A$ | $\sum\Vert f_\theta(\mathcal A(X_i))-X_i\Vert$ | 깨끗한 사진에 잡음을 **직접 만들어** 넣기 |
| $Y_i$와 $\mathcal A$ | $\sum\Vert\mathcal A(f_\theta(Y_i))-Y_i\Vert$ | 정답 없이 "다시 측정하면 같아야" |

마지막 줄은 정답 이미지 없이 학습하는 방식이라 의료 영상처럼 정답을 얻기 어려운 분야에서 중요합니다. 구술에서 응용 분야 이야기가 나오면 꺼낼 만합니다.

## 3–5쪽: 가우시안 잡음 제거와 DnCNN
DnCNN(2017)은 17층 3×3 합성곱으로 **잡음 자체**를 예측합니다.
$$\mathcal L(\theta)=\sum_i\|f_\theta(Y_i)-(Y_i-X_i)\|^2,\qquad \text{복원}=Y_i-f_\theta(Y_i)$$
"처음부터 끝까지 잔차 연결"과 같습니다. 깨끗한 이미지를 통째로 만드는 것보다 **차이(잡음)**만 배우는 게 쉽다는 ResNet의 발상입니다.

> 🔍 `ch4_code` 1번 칸의 `forward` 마지막 줄 `return x - n`이 바로 이것입니다. 그리고 BN을 `nn.BatchNorm2d(channels, momentum=0.9, ...)`로 만드는데, Day 15에서 말했듯 PyTorch의 `momentum`은 "새 배치 반영 비율"이라 0.9면 저장 통계가 거의 마지막 배치 값이 됩니다. 다른 프레임워크의 관례를 옮긴 것으로 보입니다(추정).

## 7–11쪽: 초해상도 (SRCNN, VDSR)
- **SRCNN**(2015): 저해상도 이미지를 먼저 키워서(흐릿한 상태) 3층 CNN으로 선명하게.
- **VDSR**(2016): 20층 + **잔차 연결**. "잔차 연결이 훨씬 깊은 CNN 학습을 가능하게 한 핵심"(10쪽).

평가 지표는 보통 PSNR $=10\log_{10}(\text{MAX}^2/\text{MSE})$ (dB, 클수록 좋음)입니다. `ch4_code` 출력에 찍힌 `Val PSNR 27.4` 같은 숫자가 이것입니다.

## 12–18쪽: 다른 역문제들 (구경만)
SRGAN(초해상도에 GAN 손실), 흑백 → 컬러, 인페인팅(가려진 부분 채우기). "이 결과들은 훨씬 복잡한 구조와 손실을 썼다"는 문장만 기억하세요. 인페인팅은 D23 HW10 3에서 **흐름 모델로 직접** 해 봅니다.

---

## 19–24쪽: 선형 연산자와 전치 ★

### 19–21쪽: 선형 연산자 ≅ 행렬
모든 선형 함수 $f:\mathbb R^n\to\mathbb R^m$은 행렬로 쓸 수 있고, $A$의 $j$번째 열은 $f(e_j)$입니다. 그런데 합성곱처럼 **행렬을 실제로 만들면 낭비**인 경우가 많습니다(Day 8의 퇴플리츠 행렬, HW1 5). "행렬은 **생각의 도구**로 쓰고 실제로는 만들지 않는다"가 21쪽의 요점입니다.

### 22쪽: 전치를 이해하는 방법 = 수반(adjoint) 관점
$$y^\top(Ax)=(A^\top y)^\top x\quad\text{for all }x,y$$
"$y^\top Ax$를 $\sum_j(\text{무언가})_j\,x_j$ 꼴로 정리하면, 그 '무언가'가 $A^\top y$다." 행렬 원소를 뒤집는 것보다 이 방법이 복잡한 연산자에 훨씬 잘 통합니다. **HW8 1이 정확히 이 방법을 연습하는 문제**입니다.

### 23–24쪽: 1D 전치 합성곱
1D 합성곱 $A$ (크기 $(n-f+1)\times n$)에 위 방법을 적용하면 $A^\top$의 작용이 나오고, 행렬 원소를 직접 뒤집은 것과 일치합니다(PDF 그림 참고).

---

## 25–33쪽: 공간을 키우는 연산
### 26–27쪽: 업샘플링
- **최근접**(`nn.Upsample(mode='nearest')`): 픽셀을 r×r로 복제
- **쌍선형**(`mode='bilinear'`): 보간. 학습 파라미터 없음.

### 28–31쪽: 전치 합성곱
"입력 뉴런 하나하나가 **커널 모양으로 값을 뿌려서 출력에 더한다**." 합성곱이 "여러 입력을 모아 하나로"라면 전치 합성곱은 "하나를 여러 출력으로"입니다.

> 이름 주의 (28쪽 각주): 예전엔 *deconvolution*이라고 불렀지만 신호 처리에서 deconvolution은 합성곱의 **역(inverse)**을 뜻하므로 "특히 나쁜 이름"입니다. 구술에서 "deconvolution"이라는 말이 나오면 "정확히는 전치 합성곱"이라고 짚으세요.

### 32쪽: 정의와 코드
입력 $Y\in\mathbb R^{B\times C_{in}\times m\times n}$, 필터 $w\in\mathbb R^{C_{in}\times C_{out}\times f_1\times f_2}$ → 출력 $B\times C_{out}\times(m+f_1-1)\times(n+f_2-1)$.

**필터 모양 순서에 주의**: `nn.Conv2d`는 (출력, 입력, …)인데 `nn.ConvTranspose2d`는 **(입력, 출력, …)**입니다. 같은 텐서를 두 층이 공유하면 서로 전치가 되도록 일부러 그렇게 맞춘 것입니다.

### 33쪽: 희소 패턴
합성곱 행렬에서 $A_{ij}\ne0$이면 "입력 $j$가 출력 $i$에 영향". 전치에서는 방향이 뒤집힙니다. 한 그림이 두 연산의 의존 관계를 동시에 보여 줍니다.

---

## 코드 실습: 32쪽 함수 검증 (1시간)
새 노트북 `01_dnn/notes/day18_transconv.ipynb`를 만들고 아래를 실행하세요. 저는 미리 돌려서 두 검증 모두 오차 $10^{-6}$ 이하로 통과하는 것을 확인했습니다.

```python
import torch, torch.nn as nn

def trans_conv(Y, w, b):                       # 강의록 32쪽 그대로
    c_in, c_out, f1, f2 = w.shape
    batch, c_in, m, n = Y.shape
    X = torch.zeros(batch, c_out, m + f1 - 1, n + f2 - 1)
    for k in range(c_in):
        for i in range(Y.shape[2]):
            for j in range(Y.shape[3]):
                X[:, :, i:i+f1, j:j+f2] += Y[:, k, i, j].view(-1,1,1,1) * w[k, :, :, :].unsqueeze(0)
    return X + b.view(1,-1,1,1)

# 검증 1: 직접 만든 함수 = PyTorch 층
layer = nn.ConvTranspose2d(3, 2, 3)
Y = torch.randn(4, 3, 5, 6)
with torch.no_grad():
    print((trans_conv(Y, layer.weight, layer.bias) - layer(Y)).abs().max())

# 검증 2: 수반 관계 <conv(X), Y> = <X, convT(Y)>  (같은 가중치, 편향 없음)
conv = nn.Conv2d(2, 3, 3, bias=False)
ct = nn.ConvTranspose2d(3, 2, 3, bias=False)
with torch.no_grad():
    ct.weight.copy_(conv.weight)               # 모양이 (3,2,3,3)으로 같다!
    X, Yc = torch.randn(4, 2, 7, 8), torch.randn(4, 3, 5, 6)
    print((conv(X) * Yc).sum(), (X * ct(Yc)).sum())   # 두 숫자가 같아야 함
```

**더 해 볼 것**
| 실험 | 관찰 |
|---|---|
| 검증 2에서 `ct(conv(X))`와 `X` 비교 | **같지 않습니다.** 전치 ≠ 역 |
| `nn.ConvTranspose2d(1,1,3,stride=2,padding=1)`에 5×5 입력 | 출력 9×9. 공식 $(H-1)s-2p+f$ |
| `nn.ConvTranspose2d(C,C,2,stride=2)` | 크기 정확히 2배. D19 U-Net이 쓰는 설정 |

> (보충) 전치 합성곱은 stride와 커널 크기가 안 맞으면(예: 커널 3, stride 2) 출력에 **바둑판 무늬**가 생기기 쉽다고 알려져 있습니다(Odena et al., 2016). 그래서 "업샘플링 + 일반 합성곱"을 대신 쓰기도 합니다.

---

## HW7 4: 합성곱 신경망의 역전파
<details>
<summary>힌트 1: 구조는 HW4 6과 같다</summary>

$A_\ell$ 자리에 합성곱 행렬 $A_{w_\ell}$, 편향 벡터 자리에 $b_\ell\mathbf 1$이 들어갔을 뿐입니다. (a)의 첫 두 식(야코비안)은 HW4 6 (a)에서 바로 옵니다. $v_\ell$은 "위에서 내려온 기울기 × $\sigma'$", 즉 HW5 1 코드의 `db`에 해당하는 양입니다.
</details>

<details>
<summary>🔒 힌트 2: 필터와 편향의 기울기</summary>

- 편향: $b_\ell$ 하나가 출력의 **모든 칸**에 더해지니, 기울기는 $v_\ell$의 성분을 **모두 더한** 것입니다. $v_\ell\mathbf 1$을 그렇게 읽으세요.
- 필터: $(A_{w}y)_i=\sum_k w_k\,y_{i+k-1}$처럼 써 놓고 $w_k$로 미분하세요. 그러면 $\frac{\partial y_L}{\partial w_k}=\sum_i(v_\ell)_i\,(y_{\ell-1})_{i+k-1}$ 꼴이 나오는데, 이걸 "$y_{\ell-1}$에 $v_\ell$을 **필터로** 합성곱한 것"으로 읽으면 결론의 $C_{v_\ell^\top}$입니다.
- (b): 순전파는 $A_w y$ = 합성곱, 역전파의 $u^\top A_w=(A_w^\top u)^\top$ = **전치 합성곱**. 오늘 실습의 검증 2가 이걸 숫자로 보여 줍니다.
</details>

> 🔍 **핵심 결론**: "합성곱층의 역전파는 다시 합성곱(필터 기울기)과 전치 합성곱(입력 기울기)으로 계산된다." PyTorch가 합성곱층의 `backward`를 따로 만들 필요 없이 같은 연산 커널을 재사용하는 이유입니다.

## HW8 1: 평균 풀링의 전치
<details>
<summary>힌트 1: 선형인 이유</summary>

$T(X)_{ij}$는 $X$의 2×2 블록 4개 값의 평균입니다. 평균은 덧셈과 상수배로만 이루어지니 선형입니다. 이것도 답안에 한 줄 쓰세요(문제가 "why?"라고 물음).
</details>

<details>
<summary>🔒 힌트 2: 22쪽 방법 그대로</summary>

$\sum_{i,j}Y_{ij}T(X)_{ij}$에 평균의 정의를 넣고, 합의 순서를 바꿔서 **$X_{kl}$ 하나하나에 무엇이 곱해지는지** 정리하세요. $X_{kl}$은 정확히 한 블록에만 속하고, 그 블록의 $Y$ 값과 상수가 곱해집니다. 그 결과를 "최근접 업샘플링"과 비교하면 Hint의 "상수 × 최근접 업샘플링"이 보입니다.
</details>

## HW8 2: 최근접 업샘플링 = 전치 합성곱
<details>
<summary>🔒 힌트</summary>

- 입력 픽셀 하나가 출력의 $r\times r$ 블록에 **같은 값으로** 복사됩니다. 전치 합성곱은 "커널 모양으로 뿌리기"였으니 커널 크기와 stride를 몇으로 하면 블록이 겹치지 않고 딱 맞게 깔릴까요?
- 커널 값은 전부 1이면 "복사"가 됩니다.
- **채널이 섞이면 안 됩니다.** 입력 채널 $c$의 값은 출력 채널 $c$로만 가야 합니다. 그러면 `weight[c_in, c_out, :, :]`는 $c_{in}\ne c_{out}$일 때 무엇이어야 할까요? (또는 `groups=` 인자를 써도 됩니다.)
- `bias=False`. 다 만든 뒤 `nn.Upsample` 결과와 차이를 출력해서 0인지 확인하세요.
</details>

---

## 구술고사 예상 질문 ★
1. **역문제란? 딥러닝으로 어떻게 푸나요?** → $\mathcal A(X)+\varepsilon=Y$에서 $X$ 복원. 쌍 데이터로 $f_\theta\approx\mathcal A^{-1}$ 학습. 정답이 없으면 $\mathcal A(f_\theta(Y))\approx Y$로 학습하기도.
2. **DnCNN은 왜 잡음을 예측하나요?** → 잔차 학습. 차이만 배우는 게 쉽다.
3. **전치 합성곱과 deconvolution의 차이는?** → 전치 합성곱은 $A^\top$, deconvolution(신호 처리)은 $A^{-1}$. $A^\top A\ne I$.
4. **합성곱층의 역전파에서 전치 합성곱이 왜 나오나요?** → 입력에 대한 기울기가 $u^\top A=(A^\top u)^\top$ 꼴이라서.
5. **업샘플링 방법 세 가지와 차이는?** → 최근접·쌍선형(학습 파라미터 없음), 전치 합성곱(학습 가능).

## 셀프 체크
<details>
<summary>Q1. <code>nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1)</code>에 16×10×10 입력을 넣으면 출력 모양은?</summary>

$(10-1)\cdot2-2\cdot1+4=20$ → 8×20×20. 크기 정확히 2배(DCGAN 생성기가 자주 쓰는 설정, D26).
</details>

<details>
<summary>Q2. 같은 가중치를 공유하는 <code>Conv2d</code>와 <code>ConvTranspose2d</code>에서 가중치 텐서 모양이 같은 이유는?</summary>

`Conv2d`는 (출력, 입력, …), `ConvTranspose2d`는 (입력, 출력, …)로 저장합니다. 합성곱 (3←2)의 전치는 (2←3)이니, 전치 쪽에서 "입력 3, 출력 2"라 같은 (3, 2, …) 텐서가 됩니다.
</details>

---

## 다음 시간 (Day 19)
Ch4 34–44쪽: **의미론적 분할, U-Net**, MRI·CT + HW8 3(f-발산 ≥ 0) + HW8 6–7(역순열, 순열 행렬).

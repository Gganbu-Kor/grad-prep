# Day 13 해설 — Ch3 (85–96쪽): 역전파와 자동미분

> **오늘의 한 줄**: 역전파는 "연쇄법칙을 **출력 쪽부터** 곱해 나가는 순서"일 뿐이다. 순전파 때 계산해 둔 중간값을 다시 쓰기 때문에, 기울기 전체를 순전파의 몇 배 정도 비용으로 한 번에 얻는다.

| 항목 | 내용 |
|---|---|
| 범위 | `lectures/ch3_cnn.pdf` 85–96쪽 |
| 코드 | `ch3_code` 23번 칸 (자동미분 예제) + 아래 "손계산 대조" 실습 |
| 숙제 | HW4 6 (MLP 역전파 유도), HW5 2 (기울기 소실) |
| 예상 시간 | 읽기 2시간 + 손계산 1시간 + HW4 6 2.5시간 + HW5 2 1시간 |
| 목표 | 계산 그래프를 그리고 **순방향 모드와 역방향 모드를 손으로** 돌릴 수 있으면 성공 ★ 구술고사 단골 |

> ⚠️ 🔒 표시는 숙제 풀이와 겹치는 부분입니다.

---

## 85쪽: 역전파 ⊆ 자동미분
세 가지를 구분하세요. 구술에서 "역전파가 뭐예요?"라고 물으면 여기서부터 답합니다.

| 방법 | 하는 일 | 문제점 |
|---|---|---|
| 유한 차분 | $\frac{f(x+h)-f(x)}{h}$ | 변수 $n$개면 $n$번 계산, 오차 |
| 기호 미분 | 식 자체를 미분 (Mathematica) | 식이 폭발적으로 길어짐 |
| **자동미분** | 계산 과정의 각 단계 미분값을 연쇄법칙으로 조립 | (거의) 없음 |

역전파는 자동미분 중 **역방향 모드**입니다. "기울기 계산이 순전파의 약 5배 비용"이라는 문장은 각주처럼 **신경망 구조에서 대체로 맞는 경험치**입니다. 이론적으로 알려진 것은 "역방향 모드로 스칼라 함수의 기울기 전체를 구하는 비용이 함숫값 계산의 **상수 배**"라는 점이고, 이게 핵심입니다. 파라미터가 1억 개여도 기울기 한 번에 1억 번 계산할 필요가 없다는 뜻입니다.

---

## 86–87쪽: 자동미분 예제 → 코드 23번 칸
$$f=\frac{\sin(\cosh(y^2+x/z)+\tanh(xyz))}{\log(1+e^x)}$$
이걸 손으로 미분하라면 끔찍합니다. 23번 칸은 `fn.backward()` 한 줄로 끝냅니다. 기록된 값은 `fn=0.2924`, `x.grad=-0.2853`, `y.grad=-1.0158`, `z.grad=0.2880`.

**실습**: 유한 차분으로 맞는지 확인해 보세요(제가 미리 돌려 본 결과 소수 넷째 자리까지 일치합니다).
```python
import math
def F(x, y, z):
    return math.sin(math.cosh(y*y + x/z) + math.tanh(x*y*z)) / math.log(1 + math.exp(x))
h = 1e-6
print((F(3.3+h, 1.1, 2.3) - F(3.3-h, 1.1, 2.3)) / (2*h))   # x.grad와 비교
```
유한 차분은 **검증용**으로는 좋지만 학습용으로는 못 씁니다. 변수 하나당 두 번씩 함수를 계산해야 하니까요.

---

## 88쪽: 야코비안 곱셈으로 보는 자동미분 ★
$g=f_L\circ\cdots\circ f_1$이면 연쇄법칙은 야코비안 행렬의 곱입니다.
$$Dg=\underbrace{Df_L}_{n_L\times n_{L-1}}\;\underbrace{Df_{L-1}}_{n_{L-1}\times n_{L-2}}\cdots\underbrace{Df_1}_{n_1\times n_0}$$

곱셈 결과는 같지만 **괄호 치는 순서**에 따라 계산량이 다릅니다.
- 순방향 모드: 오른쪽부터 $Df_L(\cdots(Df_2Df_1))$
- 역방향 모드: 왼쪽부터 $((Df_LDf_{L-1})Df_{L-2})\cdots$

**왜 딥러닝은 역방향인가?** 손실은 스칼라라서 $n_L=1$입니다. 왼쪽부터 곱하면 계속 **1×(무엇) 행벡터**만 들고 다닙니다. 행벡터 × 행렬은 싸지만, 오른쪽부터 곱하면 $n_k\times n_0$ 크기의 **행렬**을 들고 다녀야 합니다. 예를 들어 입력이 784차원이면 784열짜리 행렬을 매 층마다 곱하는 셈이죠.

> (보충) 이 "행벡터 × 야코비안"을 **VJP**(vector-Jacobian product)라고 부릅니다. PyTorch의 `backward()`가 하는 일이 정확히 VJP의 연쇄입니다. 야코비안 행렬 자체는 한 번도 만들지 않습니다(Day 8에서 합성곱 행렬을 실제로 만들지 않는 것과 같은 이유).

각주의 "행렬 연쇄 곱셈(matrix chain multiplication)"은 알고리즘 수업의 동적 계획법 예제입니다. 폭이 점점 줄어드는 구조면 왼쪽부터가 최적이라는 정도만 기억하면 됩니다.

---

## 89–91쪽: 계산 그래프와 위상 정렬
PyTorch가 실제로 하는 일:
1. 손실을 계산하는 동안 **계산 그래프**(DAG: 방향이 있고 순환이 없는 그래프)를 만든다.
2. 노드를 **위상 정렬**(topological sort)한다. "내가 의존하는 노드는 나보다 앞에" 오는 순서.
3. 그 순서를 **거꾸로** 돌면서 기울기를 누적한다.

예제 $f(x,y)=y\log x+\sqrt{y\log x}$를 그래프로 그리면:
```
x ──► a = log x ──► b = a·y ──► c = √b ──► f = c + b
                      ▲           │                ▲
y ────────────────────┘           └────────────────┘
```
$b$가 **두 갈래**($c$로, $f$로 직접)로 쓰인다는 게 포인트입니다. 갈래가 갈라지면 역전파에서 **기울기를 더합니다**. 이게 바로 다변수 연쇄법칙의 합 기호입니다.

---

## 92–95쪽: 순방향 모드 vs 역방향 모드 (손으로 대조) ★
$x=3,\ y=2$에서 계산해 봅니다. 숫자는 제가 PyTorch로 확인했습니다.

**순전파 값**: $a=\log 3\approx1.0986$, $b=2\log3\approx2.1972$, $c=\sqrt b\approx1.4823$, $f\approx3.6795$

### 순방향 모드 (93쪽)
**입력 하나**를 정해서($\partial/\partial x$) 앞으로 같이 밀고 갑니다.
- $\partial a/\partial x=1/x=1/3$
- $\partial b/\partial x=y\cdot\partial a/\partial x=2/3$
- $\partial c/\partial x=\frac{1}{2\sqrt b}\cdot\partial b/\partial x$
- $\partial f/\partial x=\partial c/\partial x+\partial b/\partial x\approx0.8915$

$\partial f/\partial y$도 원하면 **처음부터 한 번 더** 돌려야 합니다. 입력 $n$개면 $n$번.

### 역방향 모드 (95쪽)
**출력에서 시작**($\partial f/\partial f=1$)해서 거꾸로 갑니다.
- $\partial f/\partial c=1$
- $\partial f/\partial b=\partial f/\partial c\cdot\frac{1}{2\sqrt b}+1\approx1.3373$ ← 두 갈래를 **더함**
- $\partial f/\partial a=\partial f/\partial b\cdot y$, $\partial f/\partial y=\partial f/\partial b\cdot a\approx1.4692$
- $\partial f/\partial x=\partial f/\partial a\cdot\frac1x\approx0.8915$

**한 번의 역방향 패스로 $x$와 $y$ 기울기가 둘 다** 나왔습니다. 또 역방향 계산에 $b$, $a$ 같은 **순전파 값이 필요**하다는 점도 확인하세요(95쪽 "Backward pass depends on node values computed in forward pass").

### 94쪽 의사 코드
```
g[:] = 0          # .zero_grad()
g[L] = 1          # dL/dL = 1
for l = L, ..., 2:
    for i such that (i -> l):
        g[i] += g[l] * f[l].grad(i)   # 갈래마다 '더하기'
```
`+=`가 갈래 합이고, 맨 앞 `g[:]=0`이 `optimizer.zero_grad()`입니다. **zero_grad를 빼먹으면 이전 배치 기울기에 계속 더해지는** 이유가 바로 이 `+=`입니다(Day 5에서 외운 순서의 이유).

**실습 (15분)**: 위 계산을 PyTorch로 확인하세요.
```python
import torch
x = torch.tensor(3., requires_grad=True); y = torch.tensor(2., requires_grad=True)
a = torch.log(x); b = y*a; c = torch.sqrt(b); f = b + c
f.backward()
print(f.item(), x.grad.item(), y.grad.item())   # 3.6795, 0.8915, 1.4692
```
그다음 `f.backward()`를 **한 번 더** 실행해 보세요. 에러가 납니다(그래프가 해제됨). `f.backward(retain_graph=True)`로 두 번 돌리면 `x.grad`가 **두 배**가 되는 것도 확인하세요. `+=` 누적을 눈으로 보는 실험입니다.

---

## 96쪽: PyTorch의 역전파와 `torch.no_grad()`
- 학습: `zero_grad()` → 순전파(그래프 + 중간값 저장) → `backward()`
- 테스트: 기울기가 필요 없으니 중간값을 저장할 이유가 없음 → `with torch.no_grad():` 로 **메모리 절약 + 속도 향상**

> Day 5·6에서 테스트 루프에 `no_grad`를 썼던 이유가 이제 설명됩니다. 구술에서 "`model.eval()`과 `torch.no_grad()`의 차이는?"도 자주 나옵니다. `eval()`은 **층의 동작**(드롭아웃 끄기, BN이 저장된 평균 쓰기)을 바꾸고, `no_grad()`는 **그래프 저장**을 끕니다. 둘은 별개입니다.

---

## HW4 6: MLP 역전파 유도
$y_\ell=\sigma(A_\ell y_{\ell-1}+b_\ell)$, 마지막 층만 선형, $n_L=1$.

<details>
<summary>힌트 1: (a) 성분부터</summary>

문제의 힌트대로 **한 성분씩** 미분하세요. $(y_\ell)_i=\sigma\big(\sum_k (A_\ell)_{ik}(y_{\ell-1})_k+(b_\ell)_i\big)$이니
- $\partial(y_\ell)_i/\partial(b_\ell)_j$: $i\ne j$면 0입니다. 그래서 **대각 행렬**이 나옵니다.
- $\partial(y_\ell)_i/\partial(y_{\ell-1})_j$: 바깥 $\sigma'$ 하나 × 안쪽 계수 하나.

다 구한 뒤 행렬로 묶으면 $\mathrm{diag}(\cdot)$ 꼴이 보입니다.
</details>

<details>
<summary>🔒 힌트 2: (b) 행렬 꼴로 묶기</summary>

$\frac{\partial y_L}{\partial(A_\ell)_{ij}}=\frac{\partial y_L}{\partial y_\ell}\frac{\partial y_\ell}{\partial(A_\ell)_{ij}}$에서
- $\frac{\partial y_L}{\partial y_\ell}$는 $1\times n_\ell$ **행벡터**,
- $\frac{\partial y_\ell}{\partial(A_\ell)_{ij}}$는 $i$번째 성분만 0이 아닌 **열벡터**입니다(그 값에 $(y_{\ell-1})_j$가 들어감).

그래서 곱은 "(행벡터의 $i$번째 성분과 $\sigma'$의 $i$번째 성분의 곱) × $(y_{\ell-1})_j$"입니다. $i$와 $j$로 인덱스된 값이 **(벡터 $u$의 $i$성분)×(벡터 $v$의 $j$성분)** 꼴이면 행렬로는 $uv^\top$, 즉 **외적**입니다. 이게 결론의 $(\cdot)^\top y_{\ell-1}^\top$ 모양의 정체입니다.
</details>

> 🔍 **이 숙제가 왜 중요한가**: 결론을 말로 하면 "가중치의 기울기 = (출력 쪽에서 내려온 오차 신호) ⊗ (입력 쪽 활성값)"입니다. 내일 HW5 1에서 이 식을 그대로 코드로 옮깁니다.

## HW5 2: 기울기 소실
<details>
<summary>🔒 힌트</summary>

HW4 6의 Remark를 쓰세요. $\frac{\partial y_L}{\partial y_\ell}=\frac{\partial y_L}{\partial y_{L-1}}\cdots\frac{\partial y_{\ell+1}}{\partial y_\ell}$이고 각 인수는 $\mathrm{diag}(\sigma'(\tilde y_j))A_j$입니다.
- **$A_j$가 작으면**: 곱 안에 작은 인수가 하나 들어가니 전체가 작아집니다(문제의 약속: 크지 않은 것 × 작은 것 = 작은 것).
- **$|\tilde y_j|$가 크면**: 시그모이드의 $\sigma'(z)=\sigma(z)(1-\sigma(z))$가 0에 가까워집니다. 그래프를 그려 보면 바로 보입니다.

그다음 $\frac{\partial y_L}{\partial b_i}$, $\frac{\partial y_L}{\partial A_i}$가 모두 $\frac{\partial y_L}{\partial y_i}$를 **인수로 포함**한다는 것(HW4 6 (b)의 식)을 연결하면 됩니다. $i\le\ell$이면 $\frac{\partial y_L}{\partial y_i}$ 안에 $j$번째 인수가 들어 있습니다.
</details>

> (보충) Remark의 ReLU 이야기: ReLU는 $z>0$이면 기울기가 정확히 1이라 양수 쪽에서는 포화가 없습니다. 이게 Day 5에서 "요즘은 ReLU가 기본"이라고 한 이유 중 하나이고, D16의 잔차 연결이 이 문제를 **구조로** 해결합니다(HW6 3).

---

## 구술고사 예상 질문 ★
1. **역전파와 수치 미분의 차이는?** → 수치 미분은 변수마다 함수를 다시 계산하고 근사 오차가 있다. 역전파는 연쇄법칙으로 정확한 기울기를 순전파의 상수 배 비용으로 한 번에 구한다.
2. **딥러닝에서 왜 역방향 모드를 쓰나요?** → 손실이 스칼라(출력 1차원)라서 출력 쪽부터 곱하면 행벡터-행렬 곱만 하면 된다. 순방향은 입력 차원 수만큼 반복해야 한다.
3. **계산 그래프에서 한 노드가 두 곳에 쓰이면?** → 역전파 때 두 경로의 기울기를 더한다(다변수 연쇄법칙).
4. **역전파에 메모리가 많이 드는 이유는?** → 역방향 계산에 순전파 중간값이 필요해서 저장해 둬야 한다. 그래서 테스트 때는 `no_grad`로 저장을 끈다.
5. **`zero_grad()`를 안 하면?** → `+=`로 누적되므로 이전 배치 기울기가 더해진 채로 업데이트된다.

## 셀프 체크
<details>
<summary>Q1. 입력 1000차원, 출력 1차원 함수의 기울기를 순방향 모드로 구하려면 패스를 몇 번 돌려야 하나요? 역방향 모드는요?</summary>

순방향: 입력 방향마다 한 번씩 1000번. 역방향: 1번.
</details>

<details>
<summary>Q2. 반대로 입력 1차원, 출력 1000차원(예: 시간 t에 따른 1000개 물리량)의 야코비안 전체를 구할 땐 어느 쪽이 유리한가요?</summary>

순방향 모드(1번). 역방향은 출력마다 한 번씩 1000번 돌아야 합니다. "어느 모드가 좋은가"는 입출력 차원에 달렸다는 게 88쪽의 요점입니다.
</details>

<details>
<summary>Q3. <code>b = y*a</code>에서 역전파 때 <code>a</code>의 기울기를 구하려면 무슨 값이 필요한가요?</summary>

$y$의 값(그리고 위에서 내려온 $\partial f/\partial b$). 곱셈 노드는 "상대방 값"을 기울기로 넘깁니다. 이 값을 순전파 때 저장해 둡니다.
</details>

---

## (선택) 함께 보면 좋은 영상
Karpathy의 *The spelled-out intro to neural networks and backpropagation: building micrograd* ([YouTube](https://www.youtube.com/watch?v=VMj-3S1tku0)). 오늘 배운 계산 그래프와 역전파를 파이썬 클래스 하나로 직접 만듭니다. 길어서 오늘 다 볼 필요는 없고, 12/27 휴식일이나 트랜스포머 주간 전에 보면 T1부터 훨씬 편합니다.

## 다음 시간 (Day 14) ⚑ 체크포인트
HW5 1 (역전파 직접 구현 → autograd와 비교) + HW5 6 시작(무작위 라벨 암기, 오래 걸림) + Ch3 1–96쪽 구술 질문 정리. 그리고 **지금까지 진도를 보고 남은 일정을 압축할지 결정**합니다.

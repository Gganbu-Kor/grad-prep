# Day 30 — 버퍼: 밀린 것 정리 + GitHub README + 트랜스포머 주간 준비

> **오늘의 한 줄**: 30일 과정의 마지막 날은 새로 배우는 날이 아니라 **남기는 날**이다. 밀린 숙제를 정리하고, 저장소를 남이 봐도 이해되게 다듬고, 내일부터 시작할 트랜스포머 주간의 환경을 미리 확인한다.

| 항목 | 내용 |
|---|---|
| 할 일 | ① 밀린 숙제 ② 저장소 정리(공개 범위 점검 포함) ③ README ④ T1–T6 준비 |
| 예상 시간 | 밀린 것 3시간 + 저장소·README 2시간 + 준비 1시간 |
| 목표 | `git push` 후 GitHub에서 README가 깔끔하게 보이고, `names.txt`·`input.txt`가 준비된 상태 |

---

## 1. 밀린 숙제 정리 (3시간)
다 끝내려 하지 말고 **우선순위대로** 3시간만 쓰세요. 남은 건 "안 한 것"으로 README에 정직하게 표시합니다.

| 우선순위 | 숙제 | 이유 |
|---|---|---|
| 1 | HW5 1, HW7 3, HW9 1 | 역전파·BN·이상탐지: 구술과 응용에 바로 쓰임 |
| 2 | HW10 5·6, HW9 5, HW12 3–4 | 몬테카를로·VAE·GAN의 손 감각 |
| 3 | 나머지 증명 문제 | 풀이 방향을 한두 줄로 메모만 해 둬도 구술 대비로는 충분 |

---

## 2. 저장소 공개 범위 점검 ⚠️ (30분)
지금 저장소에는 강의자의 **강의록 PDF 7개, 숙제 PDF 12개, 강의 코드, RL-LLM 문제 PDF**가 커밋되어 있습니다(`git ls-files`로 확인). 저장소가 공개 상태라면 두 가지가 걸립니다.

1. **저작권**: 원 자료가 어딘가에 공개돼 있더라도 재배포는 저작권자가 허락한 범위 밖일 수 있습니다.
2. **숙제 풀이 공개**: 같은 숙제를 쓰는 수강생이 있을 수 있어 강의 측이 원치 않을 수 있습니다. 방침은 제가 알 수 없습니다.

**선택지** (제 권장은 A):
- **A. 저장소를 비공개로 전환** (GitHub 웹: Settings → General → 맨 아래 Danger Zone → Change visibility). 가장 간단하고, 과거 커밋 기록까지 한 번에 가려집니다. 포트폴리오로 보여 줄 때는 해설·실험·그림만 따로 공개 저장소로 옮기면 됩니다.
- **B. 공개 유지 + 강의 자료만 추적 해제**: 터미널에서 `grad-prep` 폴더로 이동한 뒤
  ```bash
  git rm -r --cached 01_dnn/lectures 01_dnn/code "resources/RL-LLM Exercises.pdf"
  git rm --cached 01_dnn/homework/hw*/hw*.pdf
  ```
  그리고 `.gitignore`에 같은 경로를 추가하세요. `--cached`라 **내 컴퓨터의 파일은 그대로** 남습니다. 단, 이미 올라간 **과거 커밋에는 남아 있으니** 완전히 지우려면 기록 재작성이 필요하고, 그건 A보다 번거롭습니다.

어느 쪽이든 README에는 원 자료 대신 **출처**(강의명, 강의자, 학기)만 적으세요.

---

## 3. README (1.5시간)
저장소 첫 화면은 면접관이나 교수님이 30초 안에 훑어보는 곳입니다. 아래를 `grad-prep/README.md`로 바꾸고 **[ ] 칸을 본인 결과로** 채우세요. 해 보지 않은 것은 쓰지 마세요.

```markdown
# grad-prep — AI 대학원 준비 기록

수학·경제학 전공(서울대 자유전공학부)에서 딥러닝으로 넘어오는 과정의 학습·실험 기록입니다.

## 1. 딥러닝의 수학적 기초 (2026.12 – 2027.01, 30일)
교재: E. Ryu, *Mathematical Foundations of Deep Neural Networks* (서울대 M1407.001200, 2024 봄)
강의 영상 없이 강의록·코드·숙제로 학습하고, 날마다 해설 노트를 작성했습니다.

| 범위 | 내용 | 해설 |
|---|---|---|
| Ch1 | 경사하강·SGD 수렴 | `01_dnn/notes/explainers/day01–03` |
| Ch2 | 로지스틱 회귀, MLP, 소프트맥스 | `day04–07` |
| Ch3 | CNN, 정규화, 옵티마이저, 초기화, 역전파, BN, ResNet | `day08–17` |
| Ch4 | 역문제, 전치 합성곱, U-Net | `day18–19` |
| ChA | 몬테카를로, 중요도 샘플링, 기울기 트릭 | `day20` |
| Ch5 | AE, 흐름 모델, VAE, GAN, WGAN | `day21–27` |

### 직접 확인한 것
- [ ] 강의 코드의 SGD가 미니배치 기울기를 평균이 아닌 합으로 써서 실효 학습률이 αB가 됨을 실험으로 확인
- [ ] 학습된 BN을 앞 층에 접어 넣어 출력 차이 < 1e-8 (HW7 3)
- [ ] 정규화로 이중 하강 봉우리 제거 (HW6 5) — 그림
- [ ] 오토인코더 vs 흐름 모델 이상탐지 오류율 비교 (MNIST 대 KMNIST) — 표
- [ ] 같은 Swiss roll 데이터에 VAE와 GAN — 비교 그림
- [ ] 강의 코드에서 찾은 문제: SENet 모듈의 return 누락, GAN 로그 출력의 TypeError

## 2. 트랜스포머 (2027.01)
Karpathy *Neural Networks: Zero to Hero* + RL-LLM 연습문제 20, 21, 24–27 → `02_genai/`

## 환경
MacBook Air (Apple Silicon, MPS), Python 3, PyTorch. 오래 걸리는 학습은 Kaggle GPU.
```

> 팁: "직접 확인한 것"은 **본인이 실제로 돌려 본 것만** 체크해서 남기세요. 구술에서 README 항목을 짚어 질문받을 수 있습니다. 그림은 `docs/` 폴더를 만들어 PNG로 넣으면 됩니다(지금 `.gitignore`가 `*.png`를 막고 있으니 `!docs/*.png` 한 줄을 추가하세요).

### 커밋
VS Code 터미널에서(`grad-prep` 폴더):
```bash
git add -A
git status          # 강의 자료가 다시 올라가지 않는지 확인
git commit -m "DNN 30일 과정 해설 Day 13-30 추가, README 정리"
git push
```

---

## 4. 트랜스포머 주간 준비 (1시간)
### 폴더와 데이터
```bash
mkdir -p ~/Desktop/grad-prep/02_genai/zero_to_hero
cd ~/Desktop/grad-prep/02_genai/zero_to_hero
git clone https://github.com/karpathy/makemore.git        # names.txt 포함
git clone https://github.com/karpathy/ng-video-lecture.git # input.txt, bigram.py, gpt.py
```
다른 사람의 저장소를 내 저장소 안에 받았으니 `.gitignore`에 `02_genai/zero_to_hero/makemore/`, `02_genai/zero_to_hero/ng-video-lecture/`를 추가하세요. 내 코드는 그 옆에 새 파일로 씁니다.

### 확인할 것
| 확인 | 방법 |
|---|---|
| `names.txt` | `wc -l makemore/names.txt` (약 3만 줄의 이름) |
| `input.txt` | `head -5 ng-video-lecture/input.txt` (셰익스피어) |
| PyTorch + MPS | `python -c "import torch; print(torch.backends.mps.is_available())"` → `True` |
| matplotlib | T1에서 27×27 빈도표를 그림으로 그림 |
| Kaggle | 로그인, GPU 사용 시간 남았는지 (T4 큰 모델용) |

### 마음가짐
트랜스포머 주간은 **영상이 강의, 해설이 노트**입니다. 해설을 먼저 15분 읽고 → 영상을 보며 코드를 **직접 따라 치고** → 해설의 "멈춤 지점"에서 영상을 멈추고 예측해 본 뒤 → 숙제(RL-LLM)로 마무리합니다.

---

## 30일 회고 (15분, 일정표 J40 메모에)
- 가장 오래 걸린 장과 이유 한 줄
- 다시 한다면 줄일 것 하나, 늘릴 것 하나
- D14 체크포인트에서 고른 안이 맞았는지

## 다음 시간 (T1)
Karpathy makemore 1편: **bigram 언어 모델**. Ch2의 소프트맥스·크로스엔트로피가 그대로 언어 모델의 손실이 됩니다.

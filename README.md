# 태권도 발차기 분류 (MediaPipe 3D 키포인트 + PyTorch)

AI & Machine Learning 기말 프로젝트 · 20236743 이지민

MediaPipe로 뽑은 3D 키포인트(33개 관절 × xyz)를 입력으로 받아, 태권도 발차기 3종을 분류합니다.

| 클래스 | label |
|---|---|
| 앞차기 | `front_kick` (0) |
| 돌려차기 | `roundhouse_kick` (1) |
| 옆차기 | `side_kick` (2) |

최종 모델은 **E3**입니다. 구조는 제공된 베이스라인 MLP를 그대로 쓰고, 다음 두 가지 전처리를 더했습니다.
- 몸 정규화
- 발을 든 창만 사용

---

## 1. 환경 설치

- Python **3.9** (3.9.25, CPU에서 테스트)

```bash
conda create -n ai_ml python=3.9
conda activate ai_ml
pip install -r requirements.txt
```

Windows 콘솔에서 한글이나 이모지 파일 이름이 깨지면 다음을 먼저 실행하세요.
- cmd: `set PYTHONIOENCODING=utf-8`
- PowerShell: `$env:PYTHONIOENCODING="utf-8"`

## 2. 재실행 순서

모든 명령은 `final_project/` 폴더에서 실행합니다.

```bash
cd final_project
python scripts/p1_create_raw_keypoints.py   # (선택) YouTube 학습 영상 → data/raw_keypoints/*.npz
python scripts/p1_2_post_processing.py      # (선택) 키포인트 후처리 → data/processed/
python scripts/p2_create_dataset.py         # 30프레임 창 만들기, 영상 단위 train/val 분할 → data/dataset/
python scripts/p3_train_mlp.py              # 학습 (5분할) → checkpoints/best_mlp.pth, results/
python scripts/p4_predict.py                # 테스트 영상 예측 + 데모 영상 → results/, data/output/
```

- **p1, p1_2는 다시 실행하지 않아도 됩니다.** 레포에 키포인트(`data/raw_keypoints/<클래스>/*.npz`)가 들어 있어서 **p2부터 실행해도 결과가 똑같이 재현됩니다.**
- p1은 키포인트를 `data/raw_keypoints/`에 바로 저장합니다. 그 파일들을 영상 제목을 보고 클래스 폴더(`front_kick/`, `roundhouse_kick/`, `side_kick/`)로 직접 나눴습니다. p2는 이 클래스 폴더만 읽습니다.
- p2와 p3는 seed를 고정했습니다(`SEED = 42`, `torch.manual_seed`). 같은 환경이면 아래 표와 같은 숫자가 나옵니다.

### 학습 (p3)
```bash
python scripts/p3_train_mlp.py
```
- 영상 단위 분할 5가지(seed 42, 0, 8, 12, 18)로 각각 학습하고 평균 ± 표준편차를 출력합니다. 이 5개 seed에서 모든 학습 영상이 검증에 정확히 한 번씩 들어갑니다.
- seed 42 분할은 템플릿 p2의 분할과 같습니다. 이 분할의 best 모델을 `checkpoints/best_mlp.pth`로 저장합니다.
- 결과 파일: `results/<실험>_confusion_matrix.png`, `results/<실험>_result.json`

### 데모 (p4)
```bash
python scripts/p4_predict.py
```
p4가 하는 일:
1. `TEST_URLS`의 YouTube 테스트 영상을 `data/test_videos/`에 받습니다.
2. 영상마다 p1의 `extract_3d_keypoints`로 `data/test_keypoints/<클래스>/*.npz`를 만듭니다.
   - 학습 데이터와 MediaPipe 설정이 같습니다.
   - 휴대폰 영상의 회전 정보는 자동으로 바로잡습니다.
   - 키포인트가 이미 있으면 이 단계를 건너뜁니다.
3. p2와 **같은 전처리**를 거친 뒤(p2 함수를 import해서 사용), 30프레임 창마다 예측합니다.
   - 발을 들지 않은 창은 `no kick`으로 표시하고 예측에서 뺍니다.
   - 영상 예측은 발 든 창의 확률을 평균해서 정합니다(템플릿과 같은 방식).
4. 다음 파일을 저장합니다.
   - 데모 영상 `data/output/<영상>_pred.mp4`: 정답, 예측, CORRECT/WRONG, 클래스별 확신도 막대 표시
   - Unity CSV `data/output/<영상>_<예측>.csv`
   - 테스트 평가: `results/test_report.txt`, `results/test_*_confusion_matrix.png`, `results/test_windows.csv`

**다른 영상으로 테스트하려면** `scripts/p4_predict.py` 위쪽의 `TEST_VIDEOS`(로컬 파일)나 `TEST_URLS`(YouTube)에 클래스별로 추가하세요.

**템플릿 3D 뷰어(viser)를 보려면** `SHOW_VISER = True`로 바꾸세요. 영상마다 Ctrl+C로 넘어가야 합니다.

## 3. 데이터

### 학습/검증 데이터: YouTube Shorts 15개 (클래스당 5개)
URL은 `scripts/p1_create_raw_keypoints.py`의 `url_list`에 있습니다.

| 클래스 | 영상 (YouTube 제목, 누르면 영상으로 이동) | 채널 | 발 든 창 수 |
|---|---|---|---|
| front_kick | [태권도 기본 발차기 앞차기 편!](https://www.youtube.com/shorts/uPqFLEKxEgI) | Mirme Jaguar | 24 |
| front_kick | [품새선수단 앞차기](https://www.youtube.com/shorts/jZCnt0ySNu0) | 한울효태권도 | 13 |
| front_kick | [유연성 진짜 끝판왕 태권도 앞차기](https://www.youtube.com/shorts/yrPtfeECYsk) | 국가대표 메카태권도 | 32 |
| front_kick | [꽃미녀가 알려주는 30초만에 앞차기 1자 차기](https://www.youtube.com/shorts/pCMl7d_QHx4) | 호랑이체육관 | 55 |
| front_kick | [한국체대 꿈나무 태권도 품새팀 앞차기](https://www.youtube.com/shorts/lcnBya481A0) | 탄현 한국체대꿈나무태권도 품새선수단 | 7 |
| roundhouse_kick | [Roundhouse kick](https://www.youtube.com/shorts/mUNVY56Rbr8) | ts_park coach | 21 |
| roundhouse_kick | [돌려차기💥🔥](https://www.youtube.com/shorts/rVPD5iIg1PY) | 마스터팍 l Master PARK | 17 |
| roundhouse_kick | [돌려차기🔥🔥](https://www.youtube.com/shorts/4jieqKRz7rk) | 마스터팍 l Master PARK | 9 |
| roundhouse_kick | [태극 6장 돌려차기연습](https://www.youtube.com/shorts/sSOXiFPOKLA) | 한울효태권도 | 11 |
| roundhouse_kick | [뒤돌려차기 회축 태권도 발차기 진회축](https://www.youtube.com/shorts/uyCFFx91bAc) | 김성환 | 4 |
| side_kick | [하늘옆차기](https://www.youtube.com/shorts/2oNoWiAXGiY) | 미르메 TV | 15 |
| side_kick | [200도 옆차기](https://www.youtube.com/shorts/tN0mGDTnxZw) | Korean Taekwondo | 4 |
| side_kick | [TBT, Side Kick, 옆차기 격파](https://www.youtube.com/shorts/H_yHmtCza0E) | Do With Martial Arts | 2 |
| side_kick | [태백품새옆차기🔥🔥](https://www.youtube.com/shorts/52_LY0jbPkk) | 영웅품새선수단 | 20 |
| side_kick | [강하고 낮게 차는 옆차기](https://www.youtube.com/shorts/Xa_Ug5aI4lE) | 품고 PoomGO | 6 |

- 창: 30프레임, stride 15. 입력 크기는 (30, 99)입니다.
- 전체 창 363개 중 발을 든 창 240개를 사용했습니다.
- **분할은 영상 단위입니다.** 한 영상의 창은 학습과 검증 중 한쪽에만 들어갑니다.

### 테스트 데이터 (학습·검증에 쓰지 않음)
| 클래스 | 직접 촬영 | YouTube |
|---|---|---|
| front_kick | `태권도_앞차기1.mp4` | [기본 발차기 앞차기 훈련](https://www.youtube.com/shorts/Psnh8ok9oMc) (tj_na coach) |
| side_kick | `태권도_옆차기1.mp4` | [고려 거듭옆차기 훈련](https://www.youtube.com/shorts/JQVJLFRtoY0) (ts_park coach) |
| roundhouse_kick | (없음) | [태권도 돌려차기 한 방!](https://www.youtube.com/shorts/4GOuk_QSC28) (태권SHIN킥), [돌려차기 쉽게 배우기!](https://www.youtube.com/shorts/GFLzacfEmpM) (성주TV) |

**직접 촬영 영상만으로는 부족해서 YouTube 영상을 함께 썼습니다.**
- 돌려차기는 직접 찍은 영상이 없습니다.
- 클래스당 1개로는 테스트 결과를 해석하기 어렵습니다.

**YouTube 테스트 영상이 학습 데이터와 독립적인 근거**
- 학습 URL 15개와 겹치지 않습니다.
- 직접 촬영 영상 2개는 학습 영상과 사람, 장소, 촬영 세션이 모두 다릅니다.
- YouTube 테스트 영상 3개(기본 발차기 앞차기 훈련, 태권도 돌려차기 한 방!, 돌려차기 쉽게 배우기!)는 학습 영상 15개와 채널이 모두 다릅니다.
- **예외:** YouTube 옆차기 '고려 거듭옆차기 훈련'은 학습 돌려차기 영상 'Roundhouse kick'과 **같은 채널(ts_park coach)**입니다. 같은 도장일 가능성이 있어 장소 면에서 완전히 독립적이지 않습니다. 모델은 이 영상을 돌려차기로 예측했습니다(6장 실패 원인 참고).

**영상 파일은 레포에 올리지 않았습니다**(`.gitignore`). 대신 키포인트를 넣었습니다.
- 학습: `data/raw_keypoints/`
- 테스트: `data/test_keypoints/`

## 4. 모델

| | 구조 |
|---|---|
| 베이스라인 / 최종 (E0~E4) | 템플릿 `ActionMLP`: Flatten → Linear(2970→128) → ReLU → Linear(128→64) → ReLU → Linear(64→3) (E4는 입력이 30×198이라 첫 층이 5940→128) |
| 비교 실험 (E5) | `ActionLSTM`(10주차): LSTM(hidden 64) → 마지막 은닉 상태 → Linear(64→3) |

공통 학습 설정 (템플릿 그대로):
- Adam, lr 0.001
- CrossEntropyLoss
- batch 16, 30 epoch
- 검증 정확도가 가장 높은 epoch의 모델 저장

## 5. 실험 결과 (검증, 5분할 평균 ± 표준편차)

**한 번에 한 가지만 바꿨습니다.** 아래 표의 E1~E5는 5분할 평균입니다. E0만 템플릿 분할 1개(seed 42)의 결과입니다.

| 실험 | 바꾼 것 | 모델 | 입력 | val acc | macro F1 |
|---|---|---|---|---|---|
| E0 | 템플릿 베이스라인 (분할 1개) | MLP | 30×99 | 0.211 | 0.315 |
| E1 | 분할 5개 평균으로 평가 | MLP | 30×99 | 0.532 ± 0.179 | 0.520 ± 0.123 |
| E2 | 몸 정규화 (골반 중심 원점, 방향 회전, 몸통 길이로 크기 맞춤) | MLP | 30×99 | 0.582 ± 0.187 | 0.523 ± 0.087 |
| **E3 (최종)** | **발 든 창만 사용** (발목 높이 ≥ −0.25 m) | **MLP** | **30×99** | **0.779 ± 0.180** | **0.671 ± 0.159** |
| E4 | 관절 속도 추가 | MLP | 30×198 | 0.724 ± 0.192 | 0.647 ± 0.230 |
| E5 | MLP → LSTM | LSTM | 30×198 | 0.745 ± 0.188 | 0.664 ± 0.248 |

**각 실험 재현 방법:** 아래 스위치를 바꾼 뒤 p2 → p3 순서로 실행합니다. 현재 코드는 E3로 맞춰져 있습니다.

| 실험 | p2 `NORMALIZE` | p2 `ACTIVE_ONLY` | p2 `VELOCITY` | p3 `MODEL` | p3 `EXP_NAME` |
|---|---|---|---|---|---|
| E0, E1 | False | False | False | `"mlp"` | `"E1"` (E0 결과도 함께 출력) |
| E2 | True | False | False | `"mlp"` | `"E2"` |
| **E3 (최종)** | **True** | **True** | **False** | **`"mlp"`** | **`"E3"`** |
| E4 | True | True | True | `"mlp"` | `"E4"` |
| E5 | True | True | True | `"lstm"` | `"E5"` |

E0~E2, E4를 다시 돌리면 `checkpoints/best_mlp.pth`가 그 실험의 모델로 바뀝니다. **p4 전에는 E3로 되돌려 다시 실행하세요.**

**E3를 최종 모델로 고른 이유**
- macro F1 평균이 가장 높습니다.
- 분할 간 편차가 가장 작습니다.
- 제공된 베이스라인 구조를 그대로 씁니다.

E5(LSTM)는 돌려차기 F1을 0.661에서 0.814로 크게 올렸지만, 분할 간 편차가 가장 컸습니다.

**E3의 5분할 합산 결과**
- 정확도 0.812
- 클래스별 F1: 앞차기 0.854, 돌려차기 0.661, 옆차기 0.889
- 가장 많이 헷갈린 쌍: 앞차기 ↔ 돌려차기 (앞차기 → 돌려차기 18개, 돌려차기 → 앞차기 16개)

## 6. 테스트 결과 (최종 모델 E3, 처음 보는 영상 6개)

| 영상 | 정답 | 예측 | 확신도 |
|---|---|---|---|
| 기본 발차기 앞차기 훈련 | front_kick | front_kick ✅ | 0.99 |
| 태권도_앞차기1 | front_kick | front_kick ✅ | 0.94 |
| 태권도 돌려차기 한 방! | roundhouse_kick | front_kick ❌ | 0.93 |
| 돌려차기 쉽게 배우기! | roundhouse_kick | front_kick ❌ | 0.45 |
| 고려 거듭옆차기 훈련 | side_kick | roundhouse_kick ❌ | 0.91 |
| 태권도_옆차기1 | side_kick | roundhouse_kick ❌ | 0.66 |

- **영상 정확도 0.333 (2/6)**, 발 든 창 정확도 0.188 (80개 중)
- 검증(0.779)보다 크게 낮습니다. 새로운 사람, 카메라 각도, 동작 스타일에는 일반화되지 않았습니다.

**실패 원인** (데모 영상에서 틀린 장면을 직접 확인)
- **태권도 돌려차기 한 방!:** 정면에서 카메라 쪽으로 찹니다. 돌려차기의 도는 궤적이 안 보여 앞차기로 예측했습니다. 검증에서 가장 많이 헷갈린 쌍과 같습니다.
- **돌려차기 쉽게 배우기!:** 동작을 단계별로 나눠 설명하는 강의 영상입니다. 학습 데이터에 없는 동작입니다.
- **고려 거듭옆차기 훈련:** 차는 동작이 아니라 다리를 높이 든 채 버티는 스트레칭이고, 여러 명이 나옵니다. 또 학습 돌려차기 영상 하나와 같은 채널(같은 도장으로 보임)입니다. 모델은 키포인트만 보므로 배경을 쓰지는 않지만, 비슷한 촬영 각도와 연습 방식(봉을 잡고 다리를 높이 드는 자세)을 돌려차기와 연결했을 가능성이 있습니다.
- **태권도_옆차기1:** 무릎을 접고 몸을 돌려 낮게 차는 옆차기입니다. 학습한 옆차기(높고 곧게 뻗는 품새·시범 동작)와 달라 돌려차기로 예측했습니다.

**개선 방안**
- 클래스마다 여러 각도와 여러 사람의 영상을 추가합니다.
- 설명·스트레칭 구간을 거르거나 `no kick` 클래스를 학습시킵니다.
- 직접 촬영한 영상을 학습에도 추가합니다.

## 7. 폴더 구조

```
final_project/
├─ scripts/
│  ├─ p1_create_raw_keypoints.py   # YouTube 다운로드 + MediaPipe 3D 키포인트 (과제 2)
│  ├─ p1_2_post_processing.py      # 키포인트 후처리 (과제 2)
│  ├─ p2_create_dataset.py         # 정규화, 발 든 창 선택, 창 만들기, 영상 단위 분할
│  ├─ p3_train_mlp.py              # MLP/LSTM 학습, 5분할 평가, 혼동 행렬
│  └─ p4_predict.py                # 테스트 영상 예측, 테스트 평가, 데모 영상, Unity CSV
├─ utils/viser_test.py             # 템플릿 3D 뷰어
├─ checkpoints/best_mlp.pth        # 최종 모델 (E3, seed 42 분할)
├─ data/
│  ├─ raw_keypoints/<클래스>/      # 학습 키포인트
│  ├─ test_keypoints/<클래스>/     # 테스트 키포인트
│  └─ dataset/                     # p2 출력 (X/y_train, X/y_val, labels.json, windows.npz, videos.json)
└─ results/                        # 실험·테스트 결과 (혼동 행렬, json, report)
```

# 모바일 지표 측정 방법

[MOBILE_RESULTS.md](MOBILE_RESULTS.md)의 지표를 어떻게 쟀는지 정리한 문서다.
측정 스크립트는 [pipeline/scripts/mobile_benchmark.py](../pipeline/scripts/mobile_benchmark.py)이고, 폰에서 실행하는 순서는 [MOBILE_BENCHMARK.md](MOBILE_BENCHMARK.md)에 있다.

## 전체 흐름

```
부모 프로세스: 기기 정보 기록
 ├─ 자식 프로세스 1: 모델 A 측정 ─┐
 │      (30초 대기)                │  모델마다 새 프로세스라서
 ├─ 자식 프로세스 2: 모델 B 측정   │  메모리 측정이 서로 섞이지 않는다
 │      (30초 대기)                │
 └─ 자식 프로세스 3: 모델 C 측정 ─┘
부모 프로세스: 결과표 출력, JSON(지표)과 NPZ(logits) 저장
```

자식 프로세스 하나는 아래 순서로 측정한다([mobile_benchmark.py:268](../pipeline/scripts/mobile_benchmark.py#L268) `run_child`).

| 순서 | 단계 | 만드는 지표 |
|---|---|---|
| 1 | 평가 데이터 읽기, 로드 전 메모리 기록 | — |
| 2 | 토크나이저와 모델 로드 | 모델 로드 시간, 로드 후 메모리 |
| 3 | 첫 문장 1개 추론 | 첫 추론 시간 |
| 4 | 예열 10회 | (기록 안 함) |
| 5 | 문장 100개 추론 | 지연시간 (토크나이저, 추론, 전체) |
| 6 | 120초 연속 추론 | 지속 부하 타임라인, 느려짐 |
| 7 | test 셋 1,037개 추론 | 정확도 지표, 평가 처리량, logits |
| 8 | 프로세스 최대 메모리 기록 | 최대 메모리 |

## 공통 조건

| 항목 | 값 | 코드 |
|---|---|---|
| 런타임 | ONNX Runtime, `CPUExecutionProvider` | [L245-257](../pipeline/scripts/mobile_benchmark.py#L245-L257) |
| 그래프 최적화 | `ORT_ENABLE_ALL` | 〃 |
| 스레드 | 연산 내부 스레드(`intra_op_num_threads`) = `--threads` 값(4 또는 1), 연산 간 스레드(`inter_op_num_threads`) = 1 | 〃 |
| 토크나이저 | `tokenizers` 라이브러리, 각 모델 폴더의 `tokenizer.json` | [L247-251](../pipeline/scripts/mobile_benchmark.py#L247-L251) |
| 입력 형식 | `[CLS] 맥락 [SEP] 응답 [SEP]`, 최대 256 토큰(긴 쪽부터 자르기), 패딩 없음, `token_type_ids` 없음 | 〃 |
| 입력 텐서 | `input_ids`, `attention_mask` (int64, 모양 `[1, 토큰 수]`) | |
| 시간 측정 | `time.perf_counter()` (벽시계 시간, ms) | |

모든 추론은 **batch 1**(문장 1개씩)이다. 실제 앱에서 문장을 하나씩 판단하는 조건과 같다.

## 지표별 측정 방법

### 파일 크기 (MB)

`model.onnx` 파일 크기(외부 가중치 파일 `model.onnx.data`가 있으면 합산)를 1024²로 나눈 값이다([L311](../pipeline/scripts/mobile_benchmark.py#L311)). 폰에서 재도 PC와 같다.

### 모델 로드 (초)

토크나이저를 읽고 ONNX Runtime 세션을 만드는 데 걸린 시간이다([L276-278](../pipeline/scripts/mobile_benchmark.py#L276-L278)). 세션 생성에는 모델 파일 읽기와 그래프 최적화가 들어 있다.

- **onnxruntime과 tokenizers 라이브러리를 처음 불러오는 시간도 포함된다.** 라이브러리를 이 단계에서 처음 import하기 때문이다. 모든 모델에 똑같이 들어가는 시간이라 모델 간 비교에는 영향이 없지만, 실제 앱에서 모델만 로드하는 시간보다 조금 길게 나온다.

### 첫 추론 (ms)

로드 직후 예열 없이 첫 문장 1개를 토큰화하고 추론한 시간이다([L281-284](../pipeline/scripts/mobile_benchmark.py#L281-L284)). 앱을 켜고 처음 문장을 넣었을 때의 체감 시간에 해당한다. 한 번만 재므로 편차가 크다(예: ② 33 ms / 41 ms).

### 지연시간 (ms): 추론, 토크나이저, 전체

[L286-301](../pipeline/scripts/mobile_benchmark.py#L286-L301)

1. test 셋 **앞쪽 32개 문장**을 고른다(평균 103.3 토큰, 최대 155 토큰). 모든 모델이 같은 문장을 쓴다.
2. 예열: 이 문장들로 **10번** 추론하고 버린다. 첫 실행에서만 생기는 메모리 할당과 캐시 비용을 빼기 위해서다.
3. 측정: 32개 문장을 돌아가며 **100번** 반복한다. 한 번마다 두 구간을 따로 잰다.
   - **토크나이저**: 문장 → `input_ids`, `attention_mask` 변환
   - **추론**: `session.run()` 호출 (입력 전달, 모델 계산, `logits` 반환)
   - **전체(end-to-end)** = 토크나이저 + 추론
4. 100개 값으로 평균, 중앙값, p90, p99, 최소, 최대, 표준편차를 낸다([L232](../pipeline/scripts/mobile_benchmark.py#L232) `stats_ms`).

문서의 "지연시간 평균"은 **추론** 구간의 평균이다. 문장 길이가 다른 32개를 돌아가며 쓰므로 최소~최대 차이에는 문장 길이 차이도 들어 있다.

### 지속 부하와 느려짐 (배)

[L321-351](../pipeline/scripts/mobile_benchmark.py#L321-L351)

1. 위의 32개 문장(이미 토큰화한 것)으로 **120초 동안 쉬지 않고** 추론한다.
2. **10초마다** 그 구간 추론 시간들의 중앙값과 온도, 코어별 CPU 클럭을 기록한다. 이 기기는 온도와 클럭을 읽을 수 없어서 `null`로 기록되었다.
3. **느려짐 = 마지막 10초 구간 중앙값 ÷ 첫 10초 구간 중앙값.** 1.0이면 그대로, 1.25면 25% 느려진 것이다.

모델 사이 대기(30초)로는 앞 모델의 열이 다 빠지지 않았다. 그래서 이번 측정에서는 느려짐이 모델보다 측정 순서에 따라 정해졌다([MOBILE_RESULTS.md](MOBILE_RESULTS.md#지속-부하-스레드-4-2분-연속-추론) 참고).

### 정확도 지표 (BA, M-F1, W-F1, F1(S), Acc, Precision, Recall)

[L354-366](../pipeline/scripts/mobile_benchmark.py#L354-L366), 지표 계산은 [L209](../pipeline/scripts/mobile_benchmark.py#L209) `compute_metrics`

1. test 셋 **1,037개 전체**를 한 문장씩(batch 1) 토큰화하고 추론한다.
2. 두 logit 중 큰 쪽을 예측으로 쓴다(Non-Sarcasm = 0, Sarcasm = 1).
3. 정답과 비교해 지표를 계산한다. 정답은 PC에서 HuggingFace `YuminKim/KoCoSa`를 `data/kocosa_test.jsonl`로 저장한 것이다.

| 지표 | 계산 |
|---|---|
| Acc | 맞힌 개수 ÷ 전체 |
| Precision-S / Recall-S | Sarcasm을 양성으로 본 정밀도 / 재현율 |
| Precision-N / Recall-N | Non-Sarcasm을 양성으로 본 정밀도 / 재현율 |
| F1(S) | Sarcasm 기준 이진 F1 (학습 때 쓴 F1) |
| BA (Balanced Accuracy) | (Recall-S + Recall-N) ÷ 2 |
| M-F1 (Macro F1) | (Sarcasm F1 + Non-Sarcasm F1) ÷ 2 |
| W-F1 (Weighted F1) | 클래스별 F1을 정답 개수로 가중 평균 |
| Sarcasm 예측 비율 | Sarcasm으로 예측한 개수 ÷ 전체 |

논문(arXiv:2402.14428) Table 8과 같은 지표다. 같은 기기에서 두 번 잰 logits가 완전히 같았으므로 정확도는 한 번 값을 쓴다.

### 예측 일치율 (① 대비)

결과 파일(`.npz`)에 저장된 모델별 logits로 계산한다. 같은 1,037개 문장에서 ①과 예측(큰 logit 쪽)이 같은 비율이다. 문서에 적은 값은 측정 후 PC에서 npz 파일로 계산했다.

스크립트의 `--reference` 옵션을 쓰면 다른 실행(예: PC)의 npz와 같은 이름의 모델끼리 일치율과 최대 logit 차이를 계산한다. 이번 측정에서는 쓰지 않았다.

### 평가 처리량 (개/초)

정확도 평가 1,037개를 처리한 시간으로 나눈 값이다(토크나이저 포함). 지속 부하 직후에 재기 때문에 발열의 영향을 크게 받아 **모델 비교에는 쓰지 않았다.**

### 메모리 (MB)

[L94-108](../pipeline/scripts/mobile_benchmark.py#L94-L108)

| 지표 | 계산 | 출처 |
|---|---|---|
| 로드로 늘어난 메모리 | (로드 직후 RSS) − (로드 직전 RSS) | Linux `/proc/self/status`의 `VmRSS` |
| 프로세스 최대 메모리 | 자식 프로세스가 시작된 뒤 RSS의 최대값 | Linux `/proc/self/status`의 `VmHWM` |

- **RSS**는 프로세스가 실제로 물리 메모리에 올려 둔 크기다. 공유 라이브러리도 전부 포함한다. Android가 쓰는 PSS(`dumpsys meminfo`)와는 기준이 다르므로 그 값과 직접 비교하지 않는다.
- 로드로 늘어난 메모리에는 모델 가중치 외에 **onnxruntime과 tokenizers 라이브러리를 불러온 메모리**도 들어 있다(모델 로드 시간과 같은 이유).
- 최대 메모리는 Python, numpy, 평가 데이터, 라이브러리, 모델, 추론 중 임시 메모리를 모두 합친 값이다. 이 스크립트는 transformers와 datasets를 쓰지 않아서 PC 측정(`benchmark.py`, 로드 전부터 약 494 MB)보다 기본 메모리가 훨씬 작다.

## 문서 숫자를 만든 방법

| 문서 값 | 만든 방법 |
|---|---|
| 요약표의 속도·메모리·로드·첫 추론 | 정순(①→②→③)과 역순(③→②→①) 두 측정의 평균 |
| ① 대비 배수 (속도) | ①의 평균 지연시간 ÷ 해당 모델의 평균 지연시간 |
| ① 대비 % (크기, 메모리) | (해당 모델 값 ÷ ①의 값 − 1) × 100 |
| 정확도 지표, 일치율 | 한 번 값 (두 측정 결과가 같음) |
| 스레드 1 지연시간 | 정순 한 번 측정 (`--no-eval`) |

## PC 측정(VARIANT_COMPARISON.md)과 다른 점

| 항목 | PC (`benchmark.py`) | 모바일 (`mobile_benchmark.py`) |
|---|---|---|
| 토크나이저 | transformers `AutoTokenizer` | tokenizers `Tokenizer` (같은 토큰이 나오는 것을 확인함) |
| 정확도 평가 | batch 8 (패딩 있음) | batch 1 (패딩 없음) |
| 지연시간 | 예열 5회, 측정 50회 | 예열 10회, 측정 100회 |
| 지연시간 구간 | 추론만 | 추론, 토크나이저, 전체를 따로 |
| 기본 메모리 | 큼 (transformers, datasets 포함) | 작음 |
| 모델 사이 대기 | 10초 | 30초 |

그래서 PC와 모바일의 숫자는 직접 비교하지 않고, 각 환경 안에서 **① 대비 변화**로 비교한다.

## 한계

- **proot 환경이다.** 실제 Android 앱(ONNX Runtime Android)이 아니라 Termux 안의 Ubuntu에서 Python으로 실행했다. 파일·시스템 호출에 약간의 오버헤드가 있지만 모든 모델이 같은 환경이라 상대 비교에는 충분하다.
- **CPU만 썼다.** NNAPI, XNNPACK 같은 가속기는 측정하지 않았다.
- **스레드 배치를 고정하지 않았다.** 스레드가 빠른 코어와 저전력 코어 중 어디에 배정될지는 운영체제가 정한다. 지연시간의 최소~최대 차이가 큰 원인으로 보인다.
- **온도, 배터리, 전력은 측정하지 못했다.** Android 16에서 센서 읽기가 막혀 있고, 전력은 루트 권한 없이 정확히 잴 수 없다.

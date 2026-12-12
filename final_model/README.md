# 최종 모델: Pruning(60%) + Dynamic INT8 ONNX

KoCoSa 비꼼 탐지 모델(klue/roberta-base 파인튜닝)을 경량화한 최종 모델이다.
가중치의 60%를 0으로 만드는 비구조적 pruning과 회복학습(5 epoch)을 한 뒤, ONNX로 변환하고 동적 INT8로 양자화했다.

맥락(context)과 응답(response) 문장쌍을 넣으면 응답이 비꼼(Sarcasm)인지 아닌지(Non-Sarcasm)를 판별한다.

## 성능 (test 셋 1,037개)

기준은 경량화 전 모델(ONNX fp32)이다. 폰 측정값은 Galaxy S23 FE(Exynos 2200), 스레드 4, batch 1이다.

| 항목 | 경량화 전 (ONNX fp32) | 최종 모델 | 변화 |
|---|---|---|---|
| 파일 크기 | 422.2 MB | 106.3 MB | −75% |
| BA | 72.8 | 74.2 | +1.4 |
| Macro-F1 | 72.5 | 74.2 | +1.7 |
| F1 (Sarcasm) | 81.0 | 81.5 | +0.5 |
| 폰 지연시간 (평균) | 174.1 ms | 51.7 ms | 3.4배 빠름 |
| 폰 최대 메모리 | 578 MB | 211 MB | −64% |
| 폰 모델 로드 | 1.56초 | 0.65초 | −58% |

## 파일

| 파일 | 내용 |
|---|---|
| `model.onnx` | 모델 (Git LFS) |
| `tokenizer.json`, `vocab.txt`, `tokenizer_config.json`, `special_tokens_map.json` | 토크나이저 |
| `config.json` | 모델 설정 (라벨: 0 = Non-Sarcasm, 1 = Sarcasm) |
| `ort_config.json` | 양자화 설정 (Optimum, arm64 동적 INT8) |
| `predict.py` | 실행 스크립트 |
| `requirements.txt` | 필요한 패키지: onnxruntime, tokenizers, numpy |

PyTorch와 transformers 없이 실행된다.

## PC에서 실행

```bash
git lfs install
git clone https://github.com/JuneYeong-Son/Lightweight-sarcasm-detection-model.git
cd Lightweight-sarcasm-detection-model/final_model
pip install -r requirements.txt

# 문장 하나
python predict.py --context "오늘 시험 망쳤어" --response "와 정말 잘했네 축하해"
#   결과: Sarcasm  (비꼼 확률 84.7%, 추론 14.7 ms)

# 대화형: 맥락과 응답을 번갈아 입력, 빈 줄이면 종료
python predict.py

# 파일: 한 줄에 {"context": "...", "response": "..."} 하나인 JSONL
python predict.py --file input.jsonl > output.jsonl
```

`--threads`로 추론 스레드 수를 바꿀 수 있다(기본 4).

다른 코드에서 쓸 때:

```python
from predict import SarcasmDetector

detector = SarcasmDetector()  # 기본값: predict.py가 있는 폴더의 모델
print(detector.predict("오늘 시험 망쳤어", "와 정말 잘했네 축하해"))
# {'label': 'Sarcasm', 'sarcasm_prob': 0.847..., 'latency_ms': 14.7...}
```

## 모바일(Android)에서 실행

폰에서 Linux 환경(Termux + Ubuntu)을 만들고 같은 스크립트를 실행한다.

### 1. Termux 설치

Termux를 **F-Droid**나 **GitHub Releases**에서 설치한다. Play 스토어 버전은 업데이트가 멈춰 있어서 쓰지 않는다.

### 2. Ubuntu와 Python 준비 (처음 한 번)

```bash
# Termux에서
pkg update && pkg upgrade -y
pkg install -y proot-distro
proot-distro install ubuntu
proot-distro login ubuntu

# 여기부터 Ubuntu 안에서
apt update && apt install -y python3 python3-venv git git-lfs
python3 -m venv ~/venv
source ~/venv/bin/activate
pip install --upgrade pip
```

### 3. 모델 받기 (처음 한 번)

저장소에는 경량화 전 모델(`.safetensors`, 각 442 MB)도 있으므로, LFS 파일을 처음에는 받지 않고 최종 모델만 따로 받는다.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/JuneYeong-Son/Lightweight-sarcasm-detection-model.git ~/sarcasm
cd ~/sarcasm
git lfs pull --include="final_model/*"
pip install -r final_model/requirements.txt

ls -lh final_model/model.onnx   # 약 106M이면 정상. 수백 바이트면 git lfs pull이 안 된 것이다
```

### 4. 실행

Termux를 다시 열 때마다 아래 순서로 들어가서 실행한다.

```bash
proot-distro login ubuntu
source ~/venv/bin/activate
cd ~/sarcasm/final_model

python predict.py --context "오늘 시험 망쳤어" --response "와 정말 잘했네 축하해"
python predict.py   # 대화형
```

참고:
- Galaxy S23 FE에서 추론은 문장 하나에 평균 약 50 ms(스레드 4), 모델 로드는 약 0.65초 걸린다.
- 폰(ARM)과 PC(x86)는 INT8 연산 방식이 조금 달라서, 경계에 있는 몇 개 문장은 확률이나 결과가 PC와 다를 수 있다(test 셋 1,037개 중 약 1%).
- 측정 중 화면이 꺼져 멈추면 Termux 알림에서 **Acquire wakelock**을 누른다.

## 입력 처리

학습 때와 같은 방식으로 입력을 만든다.

- `[CLS] 맥락 [SEP] 응답 [SEP]` 형태의 문장쌍
- 최대 256 토큰, 넘으면 긴 문장부터 자른다
- `token_type_ids`는 쓰지 않는다(모델 입력은 `input_ids`, `attention_mask`)

## 라이선스

이 모델은 klue/roberta-base(CC BY-SA 4.0)를 KoCoSa 데이터셋으로 파인튜닝하고 경량화한 모델이다. 사용한 모델, 데이터셋, 라이브러리의 라이선스는 [저장소 README](../README.md#라이선스와-출처)에 정리했다.

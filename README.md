# 경량화 비꼼 탐지 모델 (KoCoSa)

맥락(context)과 응답(response) 문장쌍을 보고 응답이 비꼼(Sarcasm)인지 판별하는 한국어 모델이다.
klue/roberta-base를 [KoCoSa](https://huggingface.co/datasets/YuminKim/KoCoSa) 데이터셋으로 파인튜닝한 뒤, 모바일에서 돌릴 수 있도록 경량화했다.

최종 모델은 **Pruning(60%) + Dynamic INT8 ONNX**이고 [final_model/](final_model/)에 있다.

| 항목 | 경량화 전 (ONNX fp32) | 최종 모델 |
|---|---|---|
| 파일 크기 | 422.2 MB | 106.3 MB (−75%) |
| BA / Macro-F1 (test 셋) | 72.8 / 72.5 | 74.2 / 74.2 |
| 폰 지연시간 (Galaxy S23 FE, 스레드 4) | 174.1 ms | 51.7 ms (3.4배 빠름) |
| 폰 최대 메모리 | 578 MB | 211 MB (−64%) |

## 폴더 구성

| 경로 | 내용 |
|---|---|
| [final_model/](final_model/) | **최종 모델**, 실행 스크립트 `predict.py`, 상세 설명 |
| `코드.py` | 파인튜닝 코드 (klue/roberta-base + KoCoSa, 5 epoch) |
| `결과.txt` | 파인튜닝 실행 로그 |
| `model.safetensors`, `config.json`, `tokenizer*.json` | 파인튜닝한 모델 (PyTorch, 경량화 전) |
| `project/prune_sweep.py` | 프루닝 비율 10~90% 비교 (회복학습 없음) |
| `project/prune_recover.py` | 프루닝 + 회복학습 비율별 비교 |
| `project/models/` | 프루닝에 쓴 파인튜닝 모델과 비율별 결과(`prune_results.json`, `final/prune_recover_results.json`) |

`.safetensors`와 `.onnx` 파일은 Git LFS로 관리한다.

## 1. 최종 모델 실행 (PC)

### 환경 설정

- Python 3.10 이상 (3.13에서 확인)
- 패키지: `onnxruntime`, `tokenizers`, `numpy` (PyTorch와 transformers는 필요 없다)

```bash
git lfs install
git clone https://github.com/JuneYeong-Son/Lightweight-sarcasm-detection-model.git
cd Lightweight-sarcasm-detection-model

python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r final_model/requirements.txt
```

최종 모델만 필요하면 경량화 전 모델(각 442 MB)을 받지 않도록 clone할 때 LFS를 건너뛰고 최종 모델만 받는다.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/JuneYeong-Son/Lightweight-sarcasm-detection-model.git
cd Lightweight-sarcasm-detection-model
git lfs pull --include="final_model/*"
```

(Windows PowerShell에서는 `$env:GIT_LFS_SKIP_SMUDGE=1` 을 먼저 실행한 뒤 `git clone ...`)

### 실행

```bash
cd final_model

# 문장 하나
python predict.py --context "오늘 시험 망쳤어" --response "와 정말 잘했네 축하해"
#   결과: Sarcasm  (비꼼 확률 84.7%, 추론 9.8 ms)

# 대화형: 맥락과 응답을 번갈아 입력, 빈 줄이면 종료
python predict.py

# 파일: 한 줄에 {"context": "...", "response": "..."} 하나인 JSONL
python predict.py --file input.jsonl > output.jsonl
```

| 옵션 | 설명 |
|---|---|
| `--context`, `--response` | 판별할 문장쌍 |
| `--file` | JSONL 파일 입력. 결과는 한 줄에 하나씩 JSON으로 출력 |
| `--threads` | 추론 스레드 수 (기본 4) |
| `--model-dir` | 모델 폴더 (기본: `predict.py`가 있는 폴더) |

## 2. 최종 모델 실행 (Android)

폰에 Linux 환경(Termux + Ubuntu)을 만들고 PC와 같은 스크립트를 실행한다.

### 환경 설정 (처음 한 번)

1. Termux를 **F-Droid**나 **GitHub Releases**에서 설치한다. Play 스토어 버전은 업데이트가 멈춰 있어서 쓰지 않는다.
2. Termux에서 Ubuntu와 Python을 준비한다.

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

# 최종 모델만 받기
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/JuneYeong-Son/Lightweight-sarcasm-detection-model.git ~/sarcasm
cd ~/sarcasm
git lfs pull --include="final_model/*"
pip install -r final_model/requirements.txt

ls -lh final_model/model.onnx   # 약 106M이면 정상. 수백 바이트면 git lfs pull이 안 된 것이다
```

### 실행

Termux를 열 때마다 아래 순서로 들어가서 실행한다.

```bash
proot-distro login ubuntu
source ~/venv/bin/activate
cd ~/sarcasm/final_model

python predict.py --context "오늘 시험 망쳤어" --response "와 정말 잘했네 축하해"
python predict.py   # 대화형
```

- Galaxy S23 FE에서 문장 하나에 평균 약 50 ms(스레드 4), 모델 로드는 약 0.65초 걸린다.
- 폰(ARM)과 PC(x86)는 INT8 연산이 조금 달라서, 경계에 있는 일부 문장(test 셋의 약 1%)은 결과가 PC와 다를 수 있다.
- 실행 중 화면이 꺼져 멈추면 Termux 알림에서 **Acquire wakelock**을 누른다.

## 3. 파인튜닝·프루닝 코드 실행 (선택)

최종 모델을 쓰기만 할 때는 필요 없다. 모델을 다시 학습하거나 프루닝 실험을 재현할 때 쓴다.

### 환경 설정

```bash
pip install torch transformers datasets scikit-learn
```

- KoCoSa 데이터셋은 처음 실행할 때 Hugging Face에서 자동으로 받는다.
- 코드는 CPU로 학습하도록 되어 있다(`device = torch.device("cpu")`).

### 실행

```bash
# 파인튜닝: 결과 모델은 ~/kocosa_full_model 에 저장된다
python 코드.py

# 프루닝: project/models/ 의 파인튜닝 모델을 불러온다
python project/prune_sweep.py     # 비율별 프루닝만 → project/models/pruned/
python project/prune_recover.py   # 비율별 프루닝 + 회복학습 → project/models/pruned_recovered/
```

ONNX 변환과 INT8 양자화 과정, 다른 경량화 방법(Dynamic INT8 단독, QAT 등)과의 비교는 `feature/qat-onnx` 브랜치의 `docs/VARIANT_COMPARISON.md`에 있다.

## 라이선스와 출처

이 프로젝트에서 사용한 모델, 데이터셋, 라이브러리와 각각의 라이선스다. 각 라이선스의 조건은 원 저작물의 안내를 따른다.

### 사전학습 모델과 데이터셋

| 이름 | 용도 | 라이선스 | 출처 |
|---|---|---|---|
| klue/roberta-base | 파인튜닝의 바탕 모델 | CC BY-SA 4.0 (KLUE 프로젝트 라이선스) | [Hugging Face](https://huggingface.co/klue/roberta-base), [KLUE GitHub](https://github.com/KLUE-benchmark/KLUE) |
| KoCoSa | 학습·평가 데이터셋 | 명시된 라이선스 없음 (데이터셋 카드에 논문 인용 요청) | [Hugging Face](https://huggingface.co/datasets/YuminKim/KoCoSa) |

- 이 저장소의 모델(`model.safetensors`, `final_model/model.onnx`)은 klue/roberta-base를 파인튜닝하고 경량화한 2차 저작물이다. KLUE의 CC BY-SA 4.0은 출처 표시와 같은 조건(동일조건변경허락)으로의 공유를 요구한다.
- KoCoSa는 라이선스가 명시되어 있지 않아, 연구 목적 외 사용이나 재배포 전에는 저자에게 확인하는 것이 안전하다.

**KLUE 인용**
> Sungjoon Park, Jihyung Moon, Sungdong Kim, et al. 2021. KLUE: Korean Language Understanding Evaluation. arXiv:2105.09680.

**KoCoSa 인용**
> Yumin Kim, Heejae Suh, Mingi Kim, Dongyeon Won, and Hwanhee Lee. 2024. KoCoSa: Korean Context-aware Sarcasm Detection Dataset. In Proceedings of LREC-COLING 2024, pages 9890–9904.

### 라이브러리

| 라이브러리 | 사용한 곳 | 라이선스 |
|---|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 최종 모델 실행 | MIT |
| [Tokenizers](https://github.com/huggingface/tokenizers) | 최종 모델 실행 (토큰화) | Apache-2.0 |
| [NumPy](https://github.com/numpy/numpy) | 최종 모델 실행, 학습 | BSD-3-Clause |
| [PyTorch](https://github.com/pytorch/pytorch) | 파인튜닝, 프루닝 | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) | 파인튜닝, 프루닝 | Apache-2.0 |
| [Datasets](https://github.com/huggingface/datasets) | 데이터셋 불러오기 | Apache-2.0 |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | 평가 지표 계산 | BSD-3-Clause |
| [ONNX](https://github.com/onnx/onnx) | ONNX 변환 | Apache-2.0 |
| [Optimum](https://github.com/huggingface/optimum) | ONNX 변환, INT8 양자화 | Apache-2.0 |

### 실행 환경 도구 (Android)

| 도구 | 라이선스 |
|---|---|
| [Termux](https://github.com/termux/termux-app) | GPL-3.0 (일부 구성요소는 MIT, Apache-2.0) |
| [proot-distro](https://github.com/termux/proot-distro) | GPL-3.0 |

이 도구들은 폰에서 실행 환경을 만드는 데만 쓰며, 이 저장소에 포함되어 있지 않다.

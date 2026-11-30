# QAT 비꼼 탐지 모델 (INT8 ONNX)

KoCoSa 비꼼 탐지 모델(klue/roberta-base 파인튜닝)을 QAT(양자화 인식 학습)로 다시 학습한 두 모델을
ONNX로 변환하고 **동적 INT8**(가중치 채널별 + `reduce_range`)로 양자화한 결과물이다.
모바일(Android)에서 다른 변형과 같은 조건으로 측정하기 위한 브랜치다.

| # | 변형 | 폴더 | 크기 | Test BA (PC, batch 1) |
|---|---|---|---|---|
| ④ | Pruning(60%) + QAT | `onnx-pruned-qat-int8/` | 106.7 MB | 74.1 |
| ⑤ | QAT | `onnx-qat-int8/` | 106.7 MB | 74.4 |
| (참고) ③ | Pruning(60%) + Dynamic INT8 | `onnx-pruned-int8/` | 106.3 MB | 73.7 |

## 구성

```
onnx-pruned-qat-int8/  ④ INT8 ONNX (model.onnx + config, tokenizer)
onnx-qat-int8/         ⑤ INT8 ONNX
onnx-pruned-int8/      ③ INT8 ONNX (폰에서 ④와 함께 측정하는 비교 대상)
pipeline/scripts/      QAT 변환 (extract_qat_weights.py → export_onnx.py → quantize_onnx.py)
                       모바일 측정 (mobile_benchmark.py)
pipeline/1_finetuned_model/  변환에 쓰는 모델 구조와 토크나이저
data/                  평가 데이터 (KoCoSa validation/test)
results/benchmark/     PC 측정 결과 (①~⑤)
results/mobile/        폰 측정 결과
docs/                  문서 (아래)
```

## 문서

| 문서 | 내용 |
|---|---|
| [docs/QAT_ONNX.md](docs/QAT_ONNX.md) | ④⑤ 변환 과정, `reduce_range`가 필요한 이유, PC 정확도, 폰 측정 명령 |
| [docs/VARIANT_COMPARISON.md](docs/VARIANT_COMPARISON.md) | 경량화 변형 5종 비교 (PC, 모바일) |
| [docs/MOBILE_RESULTS.md](docs/MOBILE_RESULTS.md) | 모바일 측정 결과 |
| [docs/MOBILE_BENCHMARK.md](docs/MOBILE_BENCHMARK.md) | 폰 환경 준비와 측정 방법 |
| [docs/MOBILE_METRICS.md](docs/MOBILE_METRICS.md) | 지표별 측정 방법 |

## 다른 브랜치

| 브랜치 | 내용 |
|---|---|
| `qat_int8_model` | ④⑤ QAT 학습 결과(PyTorch `.pt`). 이 브랜치 모델의 원본 |
| `feature/qat` | QAT 학습·평가 코드(`train_qat.py`, `evaluate_qat.py`) |
| `feature/prunning_o_DynINT8` | ③ 제작 과정(프루닝, fp32 ONNX, 평가)과 PC 측정 결과 |
| `feature/prunning_x_DynInt8` | ① ONNX fp32, ② Dynamic INT8, PC 측정 스크립트 |

## 다시 만들기

Optimum은 transformers 4.x가 필요하므로 별도 가상환경에서 실행한다. 자세한 내용은 [docs/QAT_ONNX.md](docs/QAT_ONNX.md)를 본다.

```bash
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -r pipeline/requirements-quant.txt
.venv/Scripts/python pipeline/scripts/extract_qat_weights.py --checkpoint <qat .pt> --output-dir <torch 폴더>
.venv/Scripts/python pipeline/scripts/export_onnx.py --model-dir <torch 폴더> --output-dir <fp32 ONNX 폴더>
.venv/Scripts/python pipeline/scripts/quantize_onnx.py --input-dir <fp32 ONNX 폴더> --output-dir onnx-qat-int8 --per-channel --reduce-range
```

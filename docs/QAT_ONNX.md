# ④⑤ QAT 모델의 INT8 ONNX 변환

④ Pruning + QAT와 ⑤ QAT를 ①~③과 같은 조건(ONNX Runtime, CPU)에서 측정할 수 있도록 INT8 ONNX로 변환한 과정과 결과다.

| # | 변형 | 원본 | 결과 폴더 |
|---|---|---|---|
| ④ | Pruning + QAT | `qat_int8_model` 브랜치 `project/qat_int8_model_pruned60/pruned60_qat_int8_model.pt` | `onnx-pruned-qat-int8/` (106.7 MB) |
| ⑤ | QAT | `qat_int8_model` 브랜치 `project/qat_int8_model/qat_int8_model.pt` | `onnx-qat-int8/` (106.7 MB) |

## QAT 체크포인트

- QAT 설정(`feature/qat` 브랜치 `train_qat.py`, torchao): 가중치 INT8 **채널별**(per-channel) 대칭, 활성값 INT8 **토큰별**(per-token) 비대칭.
- 활성값을 추론할 때마다 토큰별로 양자화하므로 **동적 양자화 방식**이다. 처음 계획의 "정적 INT8"이 아니다.
- `.pt` 파일은 가짜 양자화 계층이 빠진 일반 `RobertaForSequenceClassification` 객체 전체다(fp32 가중치, 442 MB). 실제 INT8 모델이 아니므로 아래처럼 변환한다.
- ④의 Linear 가중치는 59.6%가 0이다. ③과 같은 60% pruning 모델에서 출발했다(`qat_int8_model` 브랜치의 pruning 모델은 ③을 만든 `feature/prunning_o_DynINT8` 브랜치의 `pipeline/2_pruning/models/`와 같은 파일이다).

## 변환 과정

```powershell
# 1) .pt에서 QAT 학습 가중치를 꺼내 일반 PyTorch 모델 폴더로 저장
.venv/Scripts/python pipeline/scripts/extract_qat_weights.py --checkpoint <pruned60_qat_int8_model.pt> --output-dir <④_torch>
# 2) fp32 ONNX 변환 (PyTorch와 logit 차이 1e-6 수준 확인)
.venv/Scripts/python pipeline/scripts/export_onnx.py --model-dir <④_torch> --output-dir <④_onnx_fp32>
# 3) 동적 INT8 양자화: 채널별 + reduce_range
.venv/Scripts/python pipeline/scripts/quantize_onnx.py --input-dir <④_onnx_fp32> --output-dir onnx-pruned-qat-int8 --per-channel --reduce-range
```

⑤도 같은 명령으로 `onnx-qat-int8/`을 만든다. 토크나이저는 ①~③과 같은 `pipeline/1_finetuned_model/tokenizer.json`을 쓴다(QAT 브랜치의 토크나이저와 단어 사전·규칙이 같다).

- **`.pt` 안전하게 열기.** 모델 객체 전체가 pickle된 파일은 `weights_only=False`로 열면 파일 안의 코드가 실행될 수 있다. 파일이 참조하는 클래스를 실행 없이 확인한 뒤(torch·transformers 표준 클래스뿐), 그 클래스만 허용 목록에 넣고 `weights_only=True`로 연다(`extract_qat_weights.py`의 `load_checkpoint`).
- **양자화 방식.** 가중치는 QAT 학습과 같은 채널별 INT8, 활성값은 ONNX Runtime 동적 양자화(텐서 전체 기준 u8, 추론마다 계산)다. ONNX Runtime CPU는 토큰별 활성값 양자화를 지원하지 않아서 이 부분은 학습 때와 다르다. ②③은 가중치도 텐서별이다.

## `--reduce-range`가 필요한 이유

처음에는 ③과 같은 arm64 설정(`reduce_range` 없음)에 채널별만 켜서 변환했는데, PC에서 정확도가 크게 떨어졌다.

| 설정 (test 셋, PC) | ⑤ BA | ④ BA |
|---|---|---|
| fp32 ONNX (기준) | 74.3 | 74.9 |
| 채널별, reduce_range 없음 | 68.5 | **55.7** |
| **채널별 + reduce_range (채택)** | **74.4** | **74.1** |
| 텐서별 (②③과 같은 방식, 참고) | 75.2 | 74.7 |

- 원인은 **x86 CPU의 INT8 포화(saturation)**다. VNNI가 없는 x86 CPU(이 PC: Ryzen 5 5600X)는 u8×s8 곱 두 개를 16비트로 더하는데, 값이 크면 잘린다. 채널별 양자화는 채널마다 int8 범위를 꽉 채워 써서 큰 값이 많아 포화가 자주 생긴다. ②③은 텐서별이라 대부분의 값이 작아 문제가 없었다.
- `reduce_range`는 가중치를 7비트 범위로 줄여 포화를 막는다. ARM(폰)은 32비트로 더하는 명령어를 써서 원래 포화가 없지만, PC와 폰 모두에서 같은 모델로 믿을 수 있게 이 설정을 채택했다.

## PC 확인 결과 (test 셋 1,037개, batch 1, 단위 %)

`mobile_benchmark.py`로 fp32 ONNX와 INT8 ONNX를 함께 평가했다.

| Model | BA | M-F1 | W-F1 | Precision-S | Recall-S | Precision-N | Recall-N | Acc | F1(S) | fp32와 일치율 |
|---|---|---|---|---|---|---|---|---|---|---|
| ④ fp32 ONNX | 74.9 | 75.1 | 75.7 | 73.0 | 90.9 | 84.1 | 58.9 | 76.5 | 80.9 | 100 |
| **④ INT8 (onnx-pruned-qat-int8)** | **74.1** | **74.3** | **74.9** | 72.3 | 90.4 | 83.1 | 57.8 | 75.7 | 80.3 | 98.5 |
| ⑤ fp32 ONNX | 74.3 | 74.6 | 75.0 | 74.0 | 85.3 | 77.9 | 63.4 | 75.4 | 79.2 | 100 |
| **⑤ INT8 (onnx-qat-int8)** | **74.4** | **74.6** | **75.1** | 73.8 | 86.0 | 78.6 | 62.7 | 75.5 | 79.4 | 98.4 |

- ⑤ fp32 결과는 `feature/qat` 브랜치에 기록된 PyTorch 평가("QAT 학습 가중치 FP32": Acc 75.41, BA 74.32, M-F1 74.56, F1(S) 79.22)와 같다. 가중치 추출과 ONNX 변환이 정확하다는 뜻이다.
- INT8 양자화 뒤 fp32와 예측 일치율은 98.4~98.5%로 ②③(98.4~99.2%)과 비슷하다.
- ④⑤는 ①(BA 72.8)보다 BA가 1.3~1.6 높다. QAT 학습 과정의 추가 학습 효과로 보인다.
- 크기는 106.7 MB로 ②③(106.2~106.3 MB)과 거의 같다(채널별 scale만큼 조금 크다).

## 폰에서 측정하기

①과 같은 실행에서 함께 재야 ① 대비 속도를 비교할 수 있다. ③도 함께 재면 같은 pruning 모델에서 QAT 유무에 따른 차이(③ vs ④)를 바로 볼 수 있다.

```bash
proot-distro login ubuntu
source ~/venv/bin/activate
cd ~/sarcasm
export GIT_LFS_SKIP_SMUDGE=1
git fetch origin
git switch feature/qat-onnx
git lfs pull --include="onnx-qat-int8/model.onnx,onnx-pruned-qat-int8/model.onnx"
ls -lh onnx-qat-int8/model.onnx onnx-pruned-qat-int8/model.onnx      # 각각 약 107M

DEV=galaxy-se3
M="onnx=../sarcasm-x/onnx pruned-int8=onnx-pruned-int8 pruned-qat-int8=onnx-pruned-qat-int8 qat-int8=onnx-qat-int8"
M2="qat-int8=onnx-qat-int8 pruned-qat-int8=onnx-pruned-qat-int8 pruned-int8=onnx-pruned-int8 onnx=../sarcasm-x/onnx"

python pipeline/scripts/mobile_benchmark.py run --models $M --device-name $DEV --sustained-seconds 120    # 정순 (약 25분)
# 폰을 5~10분 식힌 뒤
python pipeline/scripts/mobile_benchmark.py run --models $M2 --device-name $DEV --sustained-seconds 120   # 역순 (약 25분)
python pipeline/scripts/mobile_benchmark.py run --models $M --device-name $DEV --no-eval --threads 1      # 스레드 1 (약 5분)

git add results/mobile && git commit -m "Add mobile benchmark results for QAT variants ($DEV)" && git push
```

결과는 [MOBILE_RESULTS.md](MOBILE_RESULTS.md)의 ④⑤ 칸에 같은 방식(정순·역순 평균, ① 대비)으로 채운다.

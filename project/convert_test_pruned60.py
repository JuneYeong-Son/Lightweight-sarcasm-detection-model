import torch
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from torchao.quantization import quantize_
from torchao.quantization.qat import (
    QATConfig,
    IntxFakeQuantizeConfig,
    FakeQuantizedLinear
)

# ============================
# 진단용 스크립트
# 공식 문서(torchao QAT)가 activation_config/weight_config로 직접 설정하는
# 수동 레시피의 "convert" 방법을 명확히 문서화해두지 않아서,
# 유력한 후보 2가지를 순서대로 시도해서 실제로 되는 방법을 확인하기 위한 코드.
# 여기서 확인된 방법을 나중에 최종 변환 스크립트에 그대로 반영하면 됨.
# ============================

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_NAME = SCRIPT_DIR / "models" / "pruned_recovered" / "pruned_recovered_60"
QAT_CHECKPOINT = SCRIPT_DIR / "qat_model_pruned60" / "best_qat_prepared.pt"
ONNX_TEST_PATH = SCRIPT_DIR / "qat_model_pruned60" / "convert_test.onnx"

MAX_LENGTH = 256
device = torch.device("cpu")

if not QAT_CHECKPOINT.is_file():
    raise FileNotFoundError(
        f"QAT 체크포인트가 없습니다: {QAT_CHECKPOINT}\n"
        "train_qat_pruned60.py 학습을 먼저 완료하세요."
    )


# ============================
# 1. prepare 상태로 모델 구조 복원 (학습 때와 동일한 설정)
# ============================

print("===== 1. 모델 구조 복원 (prepare 상태) =====", flush=True)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_NAME), local_files_only=True
)
tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_NAME), local_files_only=True
)
model.to(device)

# train_qat_pruned60.py의 prepare 설정과 반드시 동일해야 함
activation_config = IntxFakeQuantizeConfig(
    torch.int8, "per_token", is_symmetric=False
)
weight_config = IntxFakeQuantizeConfig(
    torch.int8, "per_channel", is_symmetric=True
)

quantize_(
    model,
    QATConfig(
        activation_config=activation_config,
        weight_config=weight_config,
        step="prepare"
    ),
    filter_fn=lambda module, name: isinstance(module, torch.nn.Linear)
)

state = torch.load(QAT_CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)

print("QAT 학습된 가중치 복원 완료", flush=True)


# ============================
# 2. convert 시도 (후보 2가지 순서대로)
# ============================

print("\n===== 2. convert 시도 =====", flush=True)

converted = False

print("\n[시도 1] base_config 없이 QATConfig(step='convert')")
try:
    quantize_(model, QATConfig(step="convert"))
    remaining_fake = sum(
        isinstance(m, FakeQuantizedLinear) for m in model.modules()
    )
    print(f"-> 에러 없이 끝남. 남은 FakeQuantizedLinear 개수: {remaining_fake}", flush=True)
    converted = True
except Exception as e:
    print("-> 실패:", repr(e), flush=True)

if not converted:
    print("\n[시도 2] Int8DynamicActivationIntxWeightConfig를 base_config로 지정")
    try:
        from torchao.quantization import Int8DynamicActivationIntxWeightConfig
        base_config = Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8)
        quantize_(model, QATConfig(base_config, step="convert"))
        remaining_fake = sum(
            isinstance(m, FakeQuantizedLinear) for m in model.modules()
        )
        print(f"-> 에러 없이 끝남. 남은 FakeQuantizedLinear 개수: {remaining_fake}", flush=True)
        converted = True
    except Exception as e:
        print("-> 실패:", repr(e), flush=True)


# ============================
# 3. convert 성공 시 ONNX export까지 테스트
# ============================

if not converted:
    print("\n두 방법 다 실패했습니다. 위에 찍힌 에러 메시지를 그대로 공유해주세요.")
else:
    print("\n===== 3. ONNX export 시도 =====", flush=True)

    model.eval()

    dummy = tokenizer(
        "테스트 문장입니다.", "두 번째 문장입니다.",
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )
    dummy.pop("token_type_ids", None)

    try:
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(ONNX_TEST_PATH),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"}
            },
            opset_version=17
        )
        print(f"-> ONNX export 성공: {ONNX_TEST_PATH}", flush=True)
    except Exception as e:
        print("-> ONNX export 실패:", repr(e), flush=True)

print("\n===== 진단 스크립트 종료 =====")

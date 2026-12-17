from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score

from torchao.quantization import quantize_
from torchao.quantization.qat import (
    QATConfig,
    IntxFakeQuantizeConfig,
    FakeQuantizedLinear
)


# ============================
# 1. 경로 설정
# ============================

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_NAME = SCRIPT_DIR / "models" / "pruned_recovered" / "pruned_recovered_60"
QAT_DIR = SCRIPT_DIR / "qat_model_pruned60"
QAT_CHECKPOINT = QAT_DIR / "best_qat_prepared.pt"

# ONNX 변환은 다른 팀원 담당 - 여기서는 INT8로 convert된 모델 객체만 저장
INT8_SAVE_PATH = QAT_DIR / "pruned60_qat_int8_model.pt"

MAX_LENGTH = 256
device = torch.device("cpu")

if not QAT_CHECKPOINT.is_file():
    raise FileNotFoundError(
        f"QAT 체크포인트가 없습니다: {QAT_CHECKPOINT}\n"
        "train_qat_pruned60.py 학습을 먼저 완료하세요."
    )


# ============================
# 2. 모델/토크나이저 로딩 및 prepare 상태 복원
#    (train_qat_pruned60.py의 prepare 설정과 반드시 동일해야 함)
# ============================

print("===== 1. 모델 구조 복원 (prepare 상태) =====", flush=True)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_NAME), local_files_only=True
)
tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_NAME), local_files_only=True
)
model.to(device)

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
# 3. convert (진단 스크립트로 확인된 방법: base_config 없이)
# ============================

print("\n===== 2. INT8 convert =====", flush=True)

quantize_(model, QATConfig(step="convert"))

remaining_fake = sum(
    isinstance(m, FakeQuantizedLinear) for m in model.modules()
)
print(f"convert 완료. 남은 FakeQuantizedLinear 개수: {remaining_fake}", flush=True)

if remaining_fake != 0:
    raise RuntimeError("convert가 제대로 되지 않았습니다 (FakeQuantizedLinear가 남아있음).")

model.eval()


# ============================
# 4. convert 직후 정확도 간단 확인
#    (ONNX 변환은 하지 않지만, convert 자체가 모델을 망가뜨리지 않았는지는
#     여기서 바로 확인하는 게 안전함)
# ============================

print("\nKoCoSa validation 데이터셋 로딩 중...", flush=True)

dataset = load_dataset("YuminKim/KoCoSa")
val_data = dataset["validation"]

label_map = {"Non-Sarcasm": 0, "Sarcasm": 1}

def preprocess(examples):
    result = tokenizer(
        examples["context"],
        examples["response"],
        truncation=True,
        max_length=MAX_LENGTH
    )
    result.pop("token_type_ids", None)
    result["labels"] = [label_map[label] for label in examples["label"]]
    return result

val_data = val_data.map(
    preprocess,
    batched=True,
    remove_columns=val_data.column_names
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

val_loader = DataLoader(
    val_data,
    batch_size=8,
    shuffle=False,
    collate_fn=collator
)

def evaluate(model):
    predictions, true_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=1)
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(batch["labels"].cpu().tolist())
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average="binary", zero_division=0)
    return accuracy, f1

print("\n===== 3. convert된 INT8 모델 평가 =====", flush=True)
accuracy, f1 = evaluate(model)
print(f"INT8 Accuracy: {accuracy:.4f} | F1: {f1:.4f}", flush=True)


# ============================
# 5. 모델 저장 (ONNX 변환 담당 팀원에게 그대로 넘길 수 있도록)
#    주의: convert된 모델은 torchao 전용 양자화 모듈/텐서를 포함하고 있어서
#    일반 save_pretrained()로는 제대로 저장되지 않을 수 있음.
#    그래서 모델 객체 자체를 통째로 저장함 (state_dict가 아니라 모델 전체).
#    불러올 때는: model = torch.load(경로, weights_only=False)
#    (ONNX 변환 담당 팀원 컴퓨터에도 torchao가 설치돼 있어야 불러올 수 있음)
# ============================

torch.save(model, INT8_SAVE_PATH)

size_mb = INT8_SAVE_PATH.stat().st_size / (1024 * 1024)

print(f"\n===== 4. INT8 모델 저장 완료 =====")
print(f"저장 위치: {INT8_SAVE_PATH}")
print(f"파일 크기: {size_mb:.2f} MB")
print("\n불러올 때(ONNX 변환 담당 팀원): ")
print("  model = torch.load('pruned60_qat_int8_model.pt', weights_only=False)")
print("  (이 컴퓨터에도 torchao가 설치돼 있어야 함)")

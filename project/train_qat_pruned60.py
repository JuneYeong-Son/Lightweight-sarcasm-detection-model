import argparse
import time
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
# 1. 학습 설정
# ============================

parser = argparse.ArgumentParser()
parser.add_argument("--smoke-test", action="store_true")
args = parser.parse_args()

SMOKE_TEST = args.smoke_test

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"

# 60% 프루닝 + 회복학습이 끝난 모델 (prune_recover.py가 저장한 위치)
MODEL_NAME = MODELS_DIR / "pruned_recovered" / "pruned_recovered_60"

# 프루닝 모델용 QAT 결과는 팀원의 베이스라인 QAT 결과와 겹치지 않게 별도 폴더에 저장
SAVE_DIR = SCRIPT_DIR / "qat_model_pruned60"

# 팀원의 베이스라인 QAT 스크립트(train_qat.py)와 동일하게 유지
# (프루닝 O/X 두 arm을 공정하게 비교하려면 QAT 설정 자체는 바꾸지 않아야 함)
EPOCHS = 1
BATCH_SIZE = 8
LEARNING_RATE = 2e-6
MAX_LENGTH = 256

torch.manual_seed(42)
device = torch.device("cpu")

print("학습 장치:", device, flush=True)
print("기존 모델 경로:", MODEL_NAME, flush=True)
print("결과 저장 경로:", SAVE_DIR, flush=True)
print("시험 학습 모드:", SMOKE_TEST, flush=True)


# ============================
# 2. 기존 모델 불러오기 (60% 프루닝 + 회복학습 모델)
# ============================

print("\n60% 프루닝 모델 로딩 중...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_NAME),
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_NAME),
    local_files_only=True
)

model.to(device)

print("모델 로딩 완료!", flush=True)

label_map = {
    "Non-Sarcasm": 0,
    "Sarcasm": 1
}


# ============================
# 3. 프루닝 대상 모듈 / 밀도 확인 함수
#    prune_recover.py와 동일한 정의.
#    QAT 재학습 중에도 60% 프루닝으로 0이 된 자리를 계속 추적하기 위해 필요.
# ============================

def get_prunable_modules(model):
    modules = []
    modules.append((model.roberta.embeddings.word_embeddings, "weight"))
    for layer in model.roberta.encoder.layer:
        modules.append((layer.attention.self.query, "weight"))
        modules.append((layer.attention.self.key, "weight"))
        modules.append((layer.attention.self.value, "weight"))
        modules.append((layer.attention.output.dense, "weight"))
        modules.append((layer.intermediate.dense, "weight"))
        modules.append((layer.output.dense, "weight"))
    return modules

def density(model):
    total, nonzero = 0, 0
    for module, param_name in get_prunable_modules(model):
        w = getattr(module, param_name)
        total += w.numel()
        nonzero += (w != 0).sum().item()
    return nonzero / total

# 로딩 직후 밀도 확인 (60% 프루닝 모델이면 약 0.40 근처가 나와야 정상)
loaded_density = density(model)
print(f"로딩된 모델 밀도(0이 아닌 비율): {loaded_density:.4f} (약 0.40이면 정상)", flush=True)


# ============================
# 4. 데이터셋 불러오기
# ============================

print("\nKoCoSa 데이터셋 로딩 중...", flush=True)

dataset = load_dataset("YuminKim/KoCoSa")

train_data = dataset["train"]
val_data = dataset["validation"]

# 시험 학습에서는 데이터 32개씩만 사용
if SMOKE_TEST:
    train_data = train_data.shuffle(seed=42).select(range(32))
    val_data = val_data.shuffle(seed=42).select(range(32))

print("학습 데이터 수:", len(train_data))
print("검증 데이터 수:", len(val_data))


# ============================
# 5. 데이터 전처리
# ============================

def preprocess(examples):
    result = tokenizer(
        examples["context"],
        examples["response"],
        truncation=True,
        max_length=MAX_LENGTH
    )

    result.pop("token_type_ids", None)

    result["labels"] = [
        label_map[label] for label in examples["label"]
    ]

    return result


train_data = train_data.map(
    preprocess,
    batched=True,
    remove_columns=train_data.column_names
)

val_data = val_data.map(
    preprocess,
    batched=True,
    remove_columns=val_data.column_names
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator
)

val_loader = DataLoader(
    val_data,
    batch_size=8,
    shuffle=False,
    collate_fn=collator
)


# ============================
# 6. 성능 평가 함수
# ============================

def evaluate(model):

    model.eval()

    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in val_loader:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=1)

            predictions.extend(preds.cpu().tolist())
            true_labels.extend(batch["labels"].cpu().tolist())

    accuracy = accuracy_score(true_labels, predictions)

    f1 = f1_score(
        true_labels,
        predictions,
        average="binary",
        zero_division=0
    )

    return accuracy, f1


# 기존 FP32(60% 프루닝) 모델 성능 확인
print("\n기존 FP32(60% 프루닝) 모델 평가 중...", flush=True)

base_accuracy, base_f1 = evaluate(model)

print(f"FP32 Accuracy: {base_accuracy:.4f}")
print(f"FP32 F1-score: {base_f1:.4f}")


# ============================
# 7. INT8 Fake Quantization 설정
#    팀원의 베이스라인 QAT와 동일한 스킴 사용
#    (가중치: per-channel symmetric, 활성값: per-token asymmetric)
#    -> 나중에 convert 단계도 반드시 이 스킴 그대로 적용해야
#       학습 때 흉내낸 양자화와 실제 변환이 일치함
# ============================

print("\nQAT 준비 중...", flush=True)

activation_config = IntxFakeQuantizeConfig(
    torch.int8,
    "per_token",
    is_symmetric=False
)

weight_config = IntxFakeQuantizeConfig(
    torch.int8,
    "per_channel",
    is_symmetric=True
)

qat_config = QATConfig(
    activation_config=activation_config,
    weight_config=weight_config,
    step="prepare"
)

quantize_(
    model,
    qat_config,
    filter_fn=lambda module, name: isinstance(
        module, torch.nn.Linear
    )
)

qat_layer_count = sum(
    isinstance(module, FakeQuantizedLinear)
    for module in model.modules()
)

print("Fake Quantization 적용 계층 수:", qat_layer_count)

if qat_layer_count == 0:
    raise RuntimeError("Fake Quantization이 적용되지 않았습니다.")

print("QAT 준비 완료!", flush=True)


# ============================
# 8. 프루닝 마스크(0이었던 자리) 기록  <- 베이스라인 QAT에는 없던 부분
#    반드시 quantize_() 호출 "직후", 학습 시작 "전"에 기록해야 함.
#    prune.remove()로 이미 마스크가 영구 반영된 모델이라 자체적인
#    마스크 유지 장치가 없으므로, 여기서 직접 기록해서 학습 내내 재적용한다.
# ============================

zero_masks = []
for module, param_name in get_prunable_modules(model):
    w = getattr(module, param_name)
    zero_masks.append((module, param_name, (w == 0).clone()))

print(f"\n프루닝 마스크 기록 완료 (대상 모듈 {len(zero_masks)}개)", flush=True)


# ============================
# 9. QAT 학습 전 성능 평가
# ============================

print("\nQAT 학습 전 모델 평가 중...", flush=True)

before_accuracy, before_f1 = evaluate(model)

print(f"Before QAT Accuracy: {before_accuracy:.4f}")
print(f"Before QAT F1-score: {before_f1:.4f}")


# ============================
# 10. Optimizer 설정
# ============================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================
# 11. QAT 추가 학습 (+ 프루닝 마스크 유지)
# ============================

best_f1 = -1.0

for epoch in range(EPOCHS):

    print(f"\n===== QAT Epoch {epoch+1}/{EPOCHS} =====", flush=True)

    start_time = time.perf_counter()

    model.train()
    total_loss = 0.0

    for step, batch in enumerate(train_loader, start=1):

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError("Loss가 NaN 또는 Inf입니다.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        # <- 베이스라인 QAT에는 없던 부분
        # 60% 프루닝으로 0이었던 자리를 매 step마다 다시 0으로 고정.
        # 없으면 이 자리들이 학습 중 그래디언트를 받아 서서히 0이 아닌
        # 값으로 바뀌면서 프루닝 효과가 희석된다.
        with torch.no_grad():
            for module, param_name, mask in zero_masks:
                w = getattr(module, param_name)
                w[mask] = 0

        total_loss += loss.item()

        if SMOKE_TEST or step == 1 or step % 20 == 0:

            print(
                f"Step {step}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    avg_loss = total_loss / len(train_loader)


    # ============================
    # 12. Validation 평가
    # ============================

    accuracy, f1 = evaluate(model)

    elapsed = time.perf_counter() - start_time

    # <- 베이스라인 QAT에는 없던 부분: 마스크가 잘 유지되고 있는지 확인용
    current_density = density(model)

    print(f"\nQAT Epoch {epoch+1} 결과")
    print(f"Train Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation F1-score: {f1:.4f}")
    print(f"현재 밀도: {current_density:.4f} (0.40 근처로 유지되어야 정상)")
    print(f"소요 시간: {elapsed/60:.1f}분", flush=True)


    # ============================
    # 13. 최고 QAT 모델 저장
    # ============================

    if f1 > best_f1:

        best_f1 = f1

        if not SMOKE_TEST:

            SAVE_DIR.mkdir(parents=True, exist_ok=True)

            torch.save(
                model.state_dict(),
                SAVE_DIR / "best_qat_prepared.pt"
            )

            model.config.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)

            print("최고 QAT 모델 저장 완료!", flush=True)


# ============================
# 14. 최종 결과 출력
# ============================

print("\n===== QAT 결과 비교 (60% 프루닝 모델 기준) =====")

print(f"기존 FP32(60% 프루닝) F1-score: {base_f1:.4f}")
print(f"QAT 학습 전 F1-score: {before_f1:.4f}")
print(f"QAT 학습 후 F1-score: {best_f1:.4f}")

if SMOKE_TEST:

    print("\n===== QAT 시험 학습 완료 =====")
    print("시험 학습 모델은 저장하지 않습니다.")

else:

    print("\n===== QAT 전체 학습 완료 =====")
    print(f"모델 저장 위치: {SAVE_DIR}")

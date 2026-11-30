"""QAT 체크포인트(.pt)에서 학습된 가중치만 꺼내 일반 PyTorch 모델 폴더로 저장한다.

QAT 체크포인트는 torchao의 FakeQuantizedLinear가 붙은 모델의 state_dict다
(가중치 INT8 per-channel 대칭, 활성값 INT8 per-token 비대칭 fake quantization).
fake quantizer를 뺀 원래 이름의 가중치(weight, bias 등)만 일반 RobertaForSequenceClassification에
옮겨 담는다. feature/qat 브랜치 evaluate_qat.py의 "QAT 학습 가중치 FP32" 저장과 같은 방식이며,
torchao가 없어도 된다.

이렇게 만든 폴더를 export_onnx.py -> quantize_onnx.py --per-channel 순서로 변환한다.

    .venv/Scripts/python pipeline/scripts/extract_qat_weights.py \\
        --checkpoint <pruned60_qat_int8_model.pt> --output-dir <폴더>
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PIPELINE_DIR = Path(__file__).resolve().parent.parent


def load_checkpoint(path: Path) -> dict:
    """state_dict 또는 모델 객체 전체가 pickle된 .pt를 읽어 state_dict로 돌려준다.

    qat_int8_model 브랜치의 .pt는 RobertaForSequenceClassification 객체 전체가 저장돼 있다.
    weights_only=False(임의 코드 실행 가능) 대신, 파일이 참조하는 것으로 확인한
    torch/transformers 클래스만 허용 목록에 넣고 weights_only=True로 연다.
    """
    import torch.nn as nn
    import torch.nn.functional  # noqa: F401  (torch._C._nn.gelu 등록)
    from transformers.activations import GELUActivation
    from transformers.models.roberta import configuration_roberta as rc
    from transformers.models.roberta import modeling_roberta as rm

    allowed = [
        set, nn.ModuleList, nn.Dropout, nn.Linear, nn.LayerNorm, nn.Embedding,
        torch._C._nn.gelu, GELUActivation, rc.RobertaConfig,
        rm.RobertaForSequenceClassification, rm.RobertaModel, rm.RobertaEmbeddings,
        rm.RobertaEncoder, rm.RobertaLayer, rm.RobertaAttention, rm.RobertaSelfAttention,
        rm.RobertaSelfOutput, rm.RobertaIntermediate, rm.RobertaOutput,
        rm.RobertaClassificationHead,
    ]
    with torch.serialization.safe_globals(allowed):
        obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, nn.Module):
        print(f"체크포인트 형식: 모델 객체 ({type(obj).__name__}), "
              f"FakeQuantizedLinear {sum('FakeQuant' in type(m).__name__ for m in obj.modules())}개")
        return obj.state_dict()
    print("체크포인트 형식: state_dict")
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="QAT state_dict 파일(.pt)")
    parser.add_argument("--base-dir", type=Path, default=PIPELINE_DIR / "1_finetuned_model",
                        help="모델 구조(config)를 읽을 폴더. 가중치는 모두 체크포인트에서 덮어쓴다")
    parser.add_argument("--tokenizer-dir", type=Path, default=PIPELINE_DIR / "1_finetuned_model")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_dir.resolve(), local_files_only=True
    )
    target = model.state_dict()
    state = load_checkpoint(args.checkpoint)

    missing = [k for k in target if k not in state]
    if missing:
        raise SystemExit(f"체크포인트에 없는 가중치 {len(missing)}개: {missing[:10]}")
    mismatched = [k for k in target if state[k].shape != target[k].shape]
    if mismatched:
        raise SystemExit(f"크기가 다른 가중치: {mismatched[:10]}")
    extra = sorted(k for k in state if k not in target)

    changed = sum(not torch.equal(state[k].to(target[k].dtype), target[k]) for k in target)
    model.load_state_dict({k: state[k] for k in target}, strict=True)

    linear_weights = [k for k in target if k.endswith(".weight") and state[k].dim() == 2
                      and "embeddings" not in k]
    zero_ratio = (sum(int((state[k] == 0).sum()) for k in linear_weights)
                  / sum(state[k].numel() for k in linear_weights))

    out = args.output_dir.resolve()
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.tokenizer_dir.resolve(), local_files_only=True).save_pretrained(out)

    print(f"옮긴 가중치 {len(target)}개 (기준 모델과 값이 다른 것 {changed}개)")
    print(f"체크포인트에만 있는 항목 {len(extra)}개 (fake quantizer 등): {extra[:5]}")
    print(f"Linear 가중치 중 0의 비율: {zero_ratio:.1%}  (프루닝 60%면 약 60%)")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()

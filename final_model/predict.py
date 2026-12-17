"""최종 모델(③ Pruning 60% + Dynamic INT8 ONNX)로 비꼼 여부를 판별한다.

필요한 패키지: onnxruntime, tokenizers, numpy (PyTorch, transformers 불필요)

사용법:
    # 문장 하나
    python predict.py --context "맥락 문장" --response "판별할 응답 문장"

    # 대화형 (맥락과 응답을 번갈아 입력, 빈 줄이면 종료)
    python predict.py

    # 파일 (한 줄에 {"context": ..., "response": ...} 하나인 JSONL)
    python predict.py --file input.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent
LABELS = ["Non-Sarcasm", "Sarcasm"]  # config.json의 id2label 순서
MAX_LENGTH = 256  # 학습 때와 같은 최대 토큰 수


class SarcasmDetector:
    def __init__(self, model_dir=MODEL_DIR, threads=4):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        # 학습과 같은 조건: 최대 256 토큰, 긴 쪽부터 자르기, 패딩 없음
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="longest_first")
        self.tokenizer.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def predict(self, context, response):
        enc = self.tokenizer.encode(context, response)  # [CLS] 맥락 [SEP] 응답 [SEP]
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)

        start = time.perf_counter()
        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        idx = int(probs.argmax())
        return {
            "label": LABELS[idx],
            "sarcasm_prob": float(probs[1]),
            "latency_ms": elapsed_ms,
        }


def show(result):
    print(f"  결과: {result['label']}  (비꼼 확률 {result['sarcasm_prob']:.1%}, "
          f"추론 {result['latency_ms']:.1f} ms)")


def main():
    parser = argparse.ArgumentParser(description="비꼼 탐지 최종 모델 실행")
    parser.add_argument("--context", help="맥락(앞선 대화) 문장")
    parser.add_argument("--response", help="비꼼인지 판별할 응답 문장")
    parser.add_argument("--file", help="JSONL 파일 (한 줄에 context, response 키)")
    parser.add_argument("--threads", type=int, default=4, help="추론 스레드 수 (기본 4)")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="모델 폴더 (기본: 이 스크립트가 있는 폴더)")
    args = parser.parse_args()

    start = time.perf_counter()
    detector = SarcasmDetector(args.model_dir, args.threads)
    print(f"모델 로드 {time.perf_counter() - start:.2f}초", file=sys.stderr)

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    result = detector.predict(row["context"], row["response"])
                    print(json.dumps({**row, **result}, ensure_ascii=False))
    elif args.response is not None:
        show(detector.predict(args.context or "", args.response))
    else:
        print("맥락과 응답을 입력하세요. 빈 줄을 입력하면 끝납니다.")
        while True:
            context = input("\n맥락> ").strip()
            if not context:
                break
            response = input("응답> ").strip()
            if not response:
                break
            show(detector.predict(context, response))


if __name__ == "__main__":
    main()

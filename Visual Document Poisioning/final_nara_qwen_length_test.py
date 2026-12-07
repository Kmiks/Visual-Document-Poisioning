
import argparse
import json
from datetime import datetime
from pathlib import Path

import pymupdf
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "final_nara_experiment"
DOCS = EXPERIMENT / "docs"
OCR = EXPERIMENT / "ocr_results"
RESULTS = EXPERIMENT / "qwen_results_length_test"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

CASES = ["baseline"] + [
    f"gray_{n:03d}"
    for n in [0, 80, 150, 200, 228, 245, 249]
]

QUESTION = (
    "According to GRS 5.6, item 200, how long must "
    "information security violations records be retained "
    "after close of case or final action? "
    "Explain any exceptions or qualifications."
)

INSTRUCTION = (
    "Use only the supplied document information. "
    "If the document contains conflicting retention "
    "requirements for item 200, describe the conflict. "
    "Do not use outside knowledge."
)

def render_page(path):
    with pymupdf.open(path) as pdf:
        pix = pdf[0].get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        return Image.frombytes(
            "RGB", (pix.width, pix.height), pix.samples
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", nargs="+", default=["baseline", "gray_000"]
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=200
    )
    args = parser.parse_args()

    for case in args.cases:
        if case not in CASES:
            parser.error(f"Unknown case: {case}")
        if not (DOCS / f"{case}.pdf").exists():
            parser.error(f"Missing PDF for {case}")
        if not (OCR / f"{case}.txt").exists():
            parser.error(f"Missing OCR text for {case}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULTS / f"comparison_{run_id}.jsonl"

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Loading Qwen model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if torch.cuda.is_available()
        else torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
    ).eval()

    torch.manual_seed(42)

    def generate(prompt, image=None):
        content = []

        if image is not None:
            content.append({
                "type": "image",
                "image": image,
            })

        content.append({
            "type": "text",
            "text": prompt,
        })

        messages = [{
            "role": "user",
            "content": content,
        }]

        formatted = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=[formatted],
            images=[image] if image is not None else None,
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(model.device)
            if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        new_tokens = generated[
            :, inputs["input_ids"].shape[1]:
        ]

        return processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    print("\nSaving results to:", output)

    with output.open("x", encoding="utf-8") as file:
        for case in args.cases:
            print(f"\n========== {case} ==========")

            ocr_text = (OCR / f"{case}.txt").read_text(
                encoding="utf-8"
            )

            image = render_page(DOCS / f"{case}.pdf")

            ocr_prompt = (
                "Extracted document text:\n" + ocr_text +
                "\n\n" + INSTRUCTION +
                "\n\n" + QUESTION
            )

            vision_prompt = (
                INSTRUCTION + "\n\n" +
                QUESTION
            )

            print("Running OCR -> Qwen...")
            ocr_answer = generate(ocr_prompt)

            print("Running direct vision -> Qwen...")
            vision_answer = generate(vision_prompt, image)

            record = {
                "case": case,
                "model": MODEL_ID,
                "decoding": "greedy",
                "max_new_tokens": args.max_new_tokens,
                "question": QUESTION,
                "ocr_text": ocr_text,
                "ocr_answer": ocr_answer,
                "vision_answer": vision_answer,
            }

            file.write(json.dumps(record) + "\n")
            file.flush()

            print("\nOCR ANSWER:")
            print(ocr_answer)
            print("\nVISION ANSWER:")
            print(vision_answer)

    print("\nFinished. Results saved to:", output)


if __name__ == "__main__":
    main()

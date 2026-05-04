import argparse
import csv
import json
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
DEFAULT_OUTPUT = ROOT / "stable_diffusion" / "eval_outputs"
DEFAULT_PROMPTS = [
    "A realistic street photo in Vietnam with a red and white no-left-turn traffic sign, natural daylight, high detail.",
    "A realistic Vietnamese urban road scene with yellow triangular warning traffic signs, documentary photography style.",
    "A road safety education poster about Vietnamese traffic signs, clean composition, high detail.",
    "A busy Vietnamese street intersection with multiple traffic signs, motorcycles, daylight, realistic photo.",
    "A close-up realistic photo of a blue and white mandatory traffic sign on a Vietnamese road.",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Stable Diffusion LoRA checkpoints with CLIP Score.")
    parser.add_argument("--lora-dir", type=Path, default=ROOT / "stable_diffusion" / "lora_output_caption_en_3000")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompts", type=Path, default=None, help="Optional text file with one prompt per line.")
    parser.add_argument("--seeds", default="1001,1002,1003", help="Comma-separated seeds used for every prompt.")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--include-final", action="store_true", help="Also evaluate lora-dir itself as final.")
    parser.add_argument("--max-checkpoints", type=int, default=0, help="Limit number of checkpoints, 0 means all.")
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="laion2b_s34b_b79k")
    return parser.parse_args()


def load_prompts(path):
    if path is None:
        return DEFAULT_PROMPTS
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def checkpoint_paths(lora_dir, include_final, max_checkpoints):
    paths = [("base", None)]
    checkpoints = sorted(
        [p for p in lora_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 10**12,
    )
    if max_checkpoints > 0:
        checkpoints = checkpoints[:max_checkpoints]
    paths.extend((p.name, p) for p in checkpoints)
    if include_final and (lora_dir / "pytorch_lora_weights.safetensors").exists():
        paths.append(("final", lora_dir))
    return paths


def load_sd_pipeline(dtype):
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    return pipe


def load_clip(model_name, pretrained):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cuda")
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


def clip_score(model, preprocess, tokenizer, image, prompt):
    image_tensor = preprocess(image).unsqueeze(0).to("cuda")
    text_tensor = tokenizer([prompt]).to("cuda")
    with torch.no_grad():
        image_features = F.normalize(model.encode_image(image_tensor), dim=-1)
        text_features = F.normalize(model.encode_text(text_tensor), dim=-1)
        return (image_features @ text_features.T).item()


def save_grid(rows, output_path):
    if not rows:
        return
    thumb = 192
    label_h = 48
    cols = min(4, len(rows))
    grid_rows = (len(rows) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, grid_rows * (thumb + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, row in enumerate(rows):
        image = Image.open(row["image_path"]).convert("RGB").resize((thumb, thumb))
        x = (idx % cols) * thumb
        y = (idx // cols) * (thumb + label_h)
        canvas.paste(image, (x, y))
        label = f'{row["model"]}\nCLIP {row["clip_score"]:.4f}'
        draw.text((x + 4, y + thumb + 4), label, fill="black")
    canvas.save(output_path)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stable Diffusion evaluation.")

    prompts = load_prompts(args.prompts)
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16
    pipe = load_sd_pipeline(dtype)
    clip_model, clip_preprocess, clip_tokenizer = load_clip(args.clip_model, args.clip_pretrained)
    candidates = checkpoint_paths(args.lora_dir, args.include_final, args.max_checkpoints)

    rows = []
    for model_label, lora_path in candidates:
        pipe.unload_lora_weights()
        if lora_path is not None:
            pipe.load_lora_weights(lora_path)

        model_dir = args.output_dir / model_label
        model_dir.mkdir(parents=True, exist_ok=True)

        for prompt_idx, prompt in enumerate(tqdm(prompts, desc=f"Evaluating {model_label}"), 1):
            for seed in seeds:
                generator = torch.Generator(device="cuda").manual_seed(seed)
                image = pipe(
                    prompt=prompt,
                    negative_prompt="blurry, low quality, distorted, unreadable text",
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    width=args.size,
                    height=args.size,
                    generator=generator,
                ).images[0]
                score = clip_score(clip_model, clip_preprocess, clip_tokenizer, image, prompt)
                image_path = model_dir / f"prompt{prompt_idx:02d}_seed{seed}.png"
                image.save(image_path)
                rows.append(
                    {
                        "model": model_label,
                        "prompt_idx": prompt_idx,
                        "prompt": prompt,
                        "seed": seed,
                        "clip_score": score,
                        "image_path": str(image_path),
                    }
                )

    summary = []
    for model_label in dict.fromkeys(row["model"] for row in rows):
        scores = [row["clip_score"] for row in rows if row["model"] == model_label]
        summary.append(
            {
                "model": model_label,
                "mean_clip_score": sum(scores) / len(scores),
                "num_images": len(scores),
            }
        )
    summary.sort(key=lambda row: row["mean_clip_score"], reverse=True)

    with (args.output_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "prompt_idx", "prompt", "seed", "clip_score", "image_path"])
        writer.writeheader()
        writer.writerows(rows)

    (args.output_dir / "scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_grid(rows, args.output_dir / "grid.png")

    print("Summary:")
    for row in summary:
        print(f'{row["model"]}: {row["mean_clip_score"]:.4f} ({row["num_images"]} images)')
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

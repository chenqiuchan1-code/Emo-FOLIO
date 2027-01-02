"""Qwen3-VL-8B-Thinking, seven intensities per page. Default checks only local data."""
import argparse, io, math, random, time
from pathlib import Path
from PIL import Image
from scripts.common import (
    DATA,
    rows,
    check,
    compact,
    read,
    save,
    image_bytes,
    intensity,
    digest,
)

BASE = "Qwen/Qwen3-VL-8B-Thinking"
REV = "92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b"
TRAIN = "qwen_intensity34"
MAX_TRAIN = 12288
SEED = 42
PROMPTS = read(DATA / "prompts.json") if (DATA / "prompts.json").is_file() else None
HP = dict(
    rank=8,
    alpha=16,
    dropout=0.05,
    lr=5e-5,
    weight_decay=0.01,
    accum=4,
    epochs=2,
    batch_size=1,
    scheduler="cosine",
    seed=SEED,
    precision="bf16",
    targets=["q_proj", "v_proj"],
)


def protocol():
    return dict(
        base=BASE,
        revision=REV,
        hp=HP,
        prompt_hash=digest(compact(PROMPTS).encode()),
        training_hash=digest((DATA / (TRAIN + ".jsonl")).read_bytes()),
        answer="intensities and intent segments",
        max_train=MAX_TRAIN,
    )


def load_data():
    dev = rows(TRAIN)
    check(
        len(dev) == len({b["book_id"] for b in dev}) == 34
        and sum(len(b["pages"]) for b in dev) == 603,
        "unexpected development set",
    )
    for b in dev:
        intensity(b["target"], len(b["pages"]))
        for i, p in enumerate(b["pages"], 1):
            check(
                p["page"] == i
                and p["image"] == f"dev_images/{b['book_id']}/{i}.jpg"
                and set(p) == {"page", "text", "image", "sha256"},
                "unexpected page",
            )
            image_bytes(p)
    texts = {tuple(p["text"] for p in b["pages"]) for b in dev}
    check(len(texts) == len(dev), "duplicate development text")
    return dev


def messages(b):
    parts = [dict(type="text", text=PROMPTS["PROMPT_HEAD"])]
    for p in b["pages"]:
        parts.extend(
            [
                dict(type="text", text=f"【第{p['page']}页 - 文字】\n{p['text'].strip()}\n"),
                dict(type="image"),
            ]
        )
    parts.append(dict(type="text", text=PROMPTS["PROMPT_TAIL"]))
    return [dict(role="user", content=parts)]


def encode(proc, b):
    import torch

    text = proc.apply_chat_template(
        messages(b), tokenize=False, add_generation_prompt=True
    )
    check(text.endswith("<think>\n"), "unexpected Thinking template")
    # Supervise only the answer following an empty reasoning span.
    text += "\n</think>\n\n"
    images = [Image.open(io.BytesIO(image_bytes(p))).convert("RGB") for p in b["pages"]]
    x = proc(text=[text], images=images, return_tensors="pt")
    check(
        len(x["image_grid_thw"]) == len(images)
        and int((x.input_ids == 151655).sum())
        == int(x.image_grid_thw.prod(-1).sum()) // 4,
        "image alignment",
    )
    response = compact(dict(book_id="", **b["target"])) + "<|im_end|>"
    a = proc.tokenizer(
        response, add_special_tokens=False, return_tensors="pt"
    ).input_ids
    check(
        proc.tokenizer.decode(a[0], clean_up_tokenization_spaces=False) == response
        and a[0, -1].item() == 151645,
        "target roundtrip",
    )
    x["input_ids"] = torch.cat([x.input_ids, a], dim=1)
    x["attention_mask"] = torch.ones_like(x.input_ids)
    check(
        x.input_ids.shape[1] <= MAX_TRAIN,
        "training context overflow " + b["book_id"],
    )
    return dict(x), a


def preflight(proc, batch):
    longest = 0
    for b in batch:
        x, a = encode(proc, b)
        longest = max(longest, x["input_ids"].shape[1])
        del x, a
    print(f"Training books: {len(batch)}, maximum tokens: {longest}", flush=True)


def load_processor(path):
    from transformers import AutoProcessor

    return (
        AutoProcessor.from_pretrained(str(path), local_files_only=True)
        if path
        else AutoProcessor.from_pretrained(BASE, revision=REV)
    )


def attach(model):
    from peft import get_peft_model, LoraConfig

    layers = model.config.text_config.num_hidden_layers
    model.requires_grad_(False)
    names = [
        k
        for k, _ in model.named_modules()
        if ".language_model.layers." in k
        and k.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
    ]
    check(len(names) == layers * 2, "unexpected attention modules")
    model = get_peft_model(
        model,
        LoraConfig(
            r=HP["rank"],
            lora_alpha=HP["alpha"],
            lora_dropout=HP["dropout"],
            target_modules=names,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    model.get_base_model().model.visual.eval()
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    check(
        len(trained) == 4 * layers
        and all(".language_model." in n and ".lora_" in n for n in trained),
        "adapter scope",
    )
    return model


def loss(model, x, answer):
    import torch

    # Causal shift: the last prefix token predicts the first answer token.
    # Keep only the supervised suffix to avoid a full [book length,vocab] logit tensor.
    pred = model(**x, use_cache=False, logits_to_keep=answer.shape[1] + 1).logits[
        0, :-1
    ]
    return torch.nn.functional.cross_entropy(pred.float(), answer[0])


def on_device(inputs, device):
    return {k: v.to(device) for k, v in inputs.items()}


def train(model, proc, batch, out):
    import torch

    check(not out.exists(), "output exists")
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = random.Random(SEED)
    model = attach(model)
    params = [p for p in model.parameters() if p.requires_grad]
    epochs = HP["epochs"]
    steps = math.ceil(len(batch) / HP["accum"]) * epochs
    opt = torch.optim.AdamW(params, lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "run.json",
        dict(
            **protocol(),
            planned_steps=steps,
            trainable=sum(p.numel() for p in params),
        ),
    )
    step = 0
    history = []
    batch = list(batch)
    for epoch in range(1, epochs + 1):
        rng.shuffle(batch)
        for pos in range(0, len(batch), HP["accum"]):
            start = time.monotonic()
            group = batch[pos : pos + HP["accum"]]
            opt.zero_grad(set_to_none=True)
            losses = []
            for b in group:
                x, a = encode(proc, b)
                value = loss(model, on_device(x, model.device), a.to(model.device))
                check(torch.isfinite(value).item(), "nonfinite loss")
                (value / len(group)).backward()
                losses.append(value.item())
                del value, x, a
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 0:
                check(norm.item() > 0, "zero adapter gradient")
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step += 1
            entry = dict(
                epoch=epoch,
                step=step,
                books=[b["book_id"] for b in group],
                losses=losses,
                lr=lr,
                grad_norm=norm.item(),
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()
                if model.device.type == "cuda"
                else 0,
            )
            history.append(entry)
            save(out / "history.json", history)
            print(compact(entry), flush=True)
        directory = out / f"epoch_{epoch}"
        model.save_pretrained(
            directory, safe_serialization=True, save_embedding_layers=False
        )
        save(
            directory / "completed.json",
            dict(
                epoch=epoch,
                steps=step,
                sha256=digest((directory / "adapter_model.safetensors").read_bytes()),
            ),
        )
    check(step == steps, "step count")
    return model


def load_base():
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    check(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "BF16 CUDA GPU required",
    )
    return (
        Qwen3VLForConditionalGeneration.from_pretrained(
            BASE,
            revision=REV,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        .requires_grad_(False)
        .eval()
    )


def main():
    p = argparse.ArgumentParser(description="Check development inputs or train Qwen LoRA.")
    p.add_argument("mode", nargs="?", default="check", choices=["check", "train"])
    p.add_argument("--out", type=Path, help="new training output directory")
    p.add_argument("--processor", type=Path, help="local processor for offline checks only")
    a = p.parse_args()
    if a.mode == "train":
        if a.out is None or a.out.exists():
            p.error("Specify a new output directory with --out.")
        if a.processor is not None:
            p.error("Training uses the pinned processor. Use --processor with check only.")
    if not PROMPTS or not (DATA / (TRAIN + ".jsonl")).is_file():
        p.error("Prepare training inputs with python -m scripts.finetuning.prepare first.")
    dev = load_data()
    if a.mode == "check" and not a.processor:
        print(f"Verified development data and images for {len(dev)} books.")
        return
    import torch

    if a.mode == "check":
        torch.set_num_threads(2)
    else:
        check(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "BF16 CUDA GPU required",
        )
    proc = load_processor(a.processor)
    preflight(proc, dev)
    if a.mode == "train":
        train(load_base(), proc, dev, a.out / "train")


if __name__ == "__main__":
    main()

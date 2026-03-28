import argparse
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-file", type=str, help="Input data for training as JSON-L")
    parser.add_argument("--model-dir", type=str, help="Output directory for the fine-tuned model")

    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype="auto",
        device_map="auto",
        attn_implementation="flash_attention_2",
    )

    config = SFTConfig(
        output_dir=args.model_dir,
        packing=False,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        optim="adamw_torch_fused",
        logging_steps=10,
        learning_rate=5e-6,
        bf16=True,
        lr_scheduler_type="cosine",
        log_level="info",
    )

    train_dataset = load_dataset("json", data_files=args.train_file, split="train")

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    train_result = trainer.train()

    metrics = train_result.metrics
    print(f"metrics={metrics}")

    os.makedirs(args.model_dir, exist_ok=True)
    trainer.save_model(args.model_dir)

import torch, os, wandb
from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
from unstable.learner.models import build_peft_model
from unstable.utils.templates import apply_template

### CONFIGURATION ###
NAME = "SimpleTak"
DATASET_PATH = "outputs/datasets/SimpleTak.jsonl"
CHECKPOINT_DIR = "outputs/checkpoints"
CONFIG = {
    'base_name': "Qwen/Qwen3-4B-Base",
    'lora_cfg': {
        'r': 16,
        'target_modules': ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'up_proj', 'down_proj', 'gate_proj'],
        'lora_alpha': 32,
        'lora_rank': 32,
        'lora_dropout': 0.0
    }
}
CHAT_TEMPLATE = "qwen3-zs"
MAX_TRAIN_LEN = 4096


### TRAINING CODE ###
def preprocess(example, tokenizer):
    prompt = apply_template(CHAT_TEMPLATE, example["observation"])
    completion = example["response"].strip() + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full = tokenizer(
        prompt + completion,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_TRAIN_LEN,
    )
    full_input_ids = full["input_ids"]
    prompt_len = min(len(prompt_ids), len(full_input_ids))
    labels = [-100] * prompt_len + full_input_ids[prompt_len:]
    full["labels"] = labels
    return full


def train():
    wandb.init(
        project="UB-Supervised-Finetuning",
        name=NAME,
        config={
            "checkpoint_dir": CHECKPOINT_DIR,
            "dataset_path": DATASET_PATH,
            "config": CONFIG,
            "chat_template": CHAT_TEMPLATE,
            "max_train_len": MAX_TRAIN_LEN
        }
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_peft_model(
        base_name=CONFIG['base_name'],
        device=device,
        lora_cfg=CONFIG['lora_cfg']
    )
    print('PEFT model built successfully!')
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    dataset = load_dataset(
        "json",
        data_files={"train": DATASET_PATH},
        split="train"
    )
    tokenized = dataset.map(
        preprocess,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
        desc="Formatting + tokenization with template"
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir='outputs/trainer',
            per_device_train_batch_size=2,
            gradient_accumulation_steps=16,
            num_train_epochs=3,
            learning_rate=1e-4,
            logging_steps=1,
            warmup_ratio=0.05,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            save_strategy="no",
            bf16=torch.cuda.is_available(),
            save_only_model=True,
            report_to='wandb'
        ),
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()
    print("Training completed.")
    adapter_dir = os.path.join(CHECKPOINT_DIR, NAME)
    trainer.model.save_pretrained(adapter_dir, save_adapter=True)
    print(f"Adapter saved to {adapter_dir}")

if __name__ == "__main__":
    train()

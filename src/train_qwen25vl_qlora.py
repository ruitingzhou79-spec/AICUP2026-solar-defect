from pathlib import Path
import json
import os

# Windows 上 expandable_segments 可能不支援，
# 但保留不會影響訓練本身。
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from torch.utils.data import Dataset
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_JSONL = (
    PROJECT_ROOT
    / "results"
    / "qlora_train.jsonl"
)

VAL_JSONL = (
    PROJECT_ROOT
    / "results"
    / "qlora_val.jsonl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "qwen25vl_qlora_r8_full"
)


# ============================================================
# Model
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"


# ============================================================
# Full training configuration
# ============================================================

# 正式跑完整資料
SMOKE_TEST = False

NUM_EPOCHS = 1

LEARNING_RATE = 2e-4

TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 8

MAX_GRAD_NORM = 1.0

LOGGING_STEPS = 1


# ============================================================
# Image token budget
#
# 保守設定，優先避免 RTX 2050 4GB OOM
# ============================================================

MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 128 * 28 * 28


# ============================================================
# LoRA configuration
# ============================================================

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# 先只訓練 attention 的 q/v projection
# 降低 VRAM 與 trainable parameter 數量
LORA_TARGET_MODULES = [
    "q_proj",
    "v_proj",
]


# ============================================================
# Dataset
# ============================================================

def read_jsonl(path):

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            rows.append(
                json.loads(line)
            )

    return rows


class SolarVLMTrainingDataset(Dataset):

    def __init__(
        self,
        path,
        limit=None
    ):

        self.rows = read_jsonl(
            path
        )

        if limit is not None:

            self.rows = self.rows[
                :limit
            ]

    def __len__(self):

        return len(
            self.rows
        )

    def __getitem__(
        self,
        index
    ):

        return self.rows[
            index
        ]


# ============================================================
# Image loading
# ============================================================

def resolve_image_path(path_string):

    path = Path(
        path_string
    )

    if path.is_absolute():
        return path

    return (
        PROJECT_ROOT
        / path
    )


def load_images(image_paths):

    images = []

    for image_path in image_paths:

        path = resolve_image_path(
            image_path
        )

        image = Image.open(
            path
        ).convert(
            "RGB"
        )

        images.append(
            image
        )

    return images


# ============================================================
# Message construction
# ============================================================

def build_user_content(
    sample,
    images
):

    task_type = sample[
        "task_type"
    ]

    content = []

    if task_type == "EO_only":

        content.append({
            "type": "image",
            "image": images[0],
        })

    elif task_type == "IR_only":

        content.append({
            "type": "image",
            "image": images[0],
        })

    elif task_type == "EO_IR_pair":

        content.append({
            "type": "image",
            "image": images[0],
        })

        content.append({
            "type": "image",
            "image": images[1],
        })

    else:

        raise ValueError(
            f"Unknown task type: "
            f"{task_type}"
        )

    content.append({
        "type": "text",
        "text": sample[
            "instruction"
        ],
    })

    return content


# ============================================================
# Data collator
#
# Loss 只算 assistant target
# user prompt / image token 不算 loss
# ============================================================

class QwenVLDataCollator:

    def __init__(
        self,
        processor
    ):

        self.processor = processor

    def __call__(
        self,
        features
    ):

        if len(features) != 1:

            raise ValueError(
                "This collator is designed "
                "for batch_size=1."
            )

        sample = features[0]

        images = load_images(
            sample[
                "images"
            ]
        )

        user_content = (
            build_user_content(
                sample,
                images
            )
        )

        # ----------------------------------------------------
        # Prompt only
        # ----------------------------------------------------

        prompt_messages = [
            {
                "role": "user",
                "content": user_content,
            }
        ]

        prompt_text = (
            self.processor.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        )

        # ----------------------------------------------------
        # Full supervised conversation
        # ----------------------------------------------------

        full_messages = [
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": sample[
                            "target"
                        ],
                    }
                ],
            },
        ]

        full_text = (
            self.processor.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False
            )
        )

        # ----------------------------------------------------
        # Process full sample
        # ----------------------------------------------------

        full_inputs = (
            self.processor(
                text=[
                    full_text
                ],
                images=images,
                padding=True,
                return_tensors="pt",
            )
        )

        # ----------------------------------------------------
        # Encode prompt separately
        # ----------------------------------------------------

        prompt_inputs = (
            self.processor(
                text=[
                    prompt_text
                ],
                images=images,
                padding=True,
                return_tensors="pt",
            )
        )

        labels = (
            full_inputs[
                "input_ids"
            ].clone()
        )

        prompt_length = (
            prompt_inputs[
                "input_ids"
            ].shape[1]
        )

        # Prompt 不算 loss
        labels[
            :,
            :prompt_length
        ] = -100

        # Padding 不算 loss
        pad_token_id = (
            self.processor
            .tokenizer
            .pad_token_id
        )

        if pad_token_id is not None:

            labels[
                labels
                ==
                pad_token_id
            ] = -100

        full_inputs[
            "labels"
        ] = labels

        return full_inputs


# ============================================================
# Main
# ============================================================

def main():

    print()
    print("=" * 72)
    print(
        "QWEN2.5-VL QLORA FULL TRAINING"
    )
    print("=" * 72)

    # --------------------------------------------------------
    # GPU check
    # --------------------------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available."
        )

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

    gpu_memory = (
        torch.cuda.get_device_properties(
            0
        ).total_memory
        / 1024**3
    )

    print(
        f"GPU VRAM: "
        f"{gpu_memory:.2f} GB"
    )

    print(
        f"Smoke test: "
        f"{SMOKE_TEST}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = (
        SolarVLMTrainingDataset(
            TRAIN_JSONL
        )
    )

    val_dataset = (
        SolarVLMTrainingDataset(
            VAL_JSONL
        )
    )

    print()
    print(
        f"Train samples: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_dataset)}"
    )

    # --------------------------------------------------------
    # Processor
    # --------------------------------------------------------

    print()
    print(
        "Loading processor..."
    )

    processor = (
        AutoProcessor.from_pretrained(
            MODEL_NAME,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
    )

    # --------------------------------------------------------
    # 4-bit quantization
    # --------------------------------------------------------

    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,

            bnb_4bit_quant_type="nf4",

            bnb_4bit_compute_dtype=(
                torch.float16
            ),

            bnb_4bit_use_double_quant=True,
        )
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(
        "Loading 4-bit base model..."
    )

    model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            MODEL_NAME,

            quantization_config=(
                quantization_config
            ),

            torch_dtype=(
                torch.float16
            ),

            device_map={
                "": 0
            },
        )
    )

    model.config.use_cache = False

    # --------------------------------------------------------
    # Prepare for QLoRA
    # --------------------------------------------------------

    print(
        "Preparing model for "
        "k-bit training..."
    )

    model = (
        prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True
        )
    )

    model.enable_input_require_grads()

    # --------------------------------------------------------
    # LoRA
    # --------------------------------------------------------

    lora_config = (
        LoraConfig(
            r=LORA_R,

            lora_alpha=LORA_ALPHA,

            lora_dropout=LORA_DROPOUT,

            bias="none",

            task_type="CAUSAL_LM",

            target_modules=(
                LORA_TARGET_MODULES
            ),
        )
    )

    model = (
        get_peft_model(
            model,
            lora_config
        )
    )

    print()
    print(
        "Trainable parameters:"
    )

    model.print_trainable_parameters()

    # --------------------------------------------------------
    # Data collator
    # --------------------------------------------------------

    data_collator = (
        QwenVLDataCollator(
            processor
        )
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    training_args = (
        TrainingArguments(
            output_dir=str(
                OUTPUT_DIR
            ),

            num_train_epochs=(
                NUM_EPOCHS
            ),

            per_device_train_batch_size=(
                TRAIN_BATCH_SIZE
            ),

            per_device_eval_batch_size=(
                EVAL_BATCH_SIZE
            ),

            gradient_accumulation_steps=(
                GRADIENT_ACCUMULATION_STEPS
            ),

            learning_rate=(
                LEARNING_RATE
            ),

            max_grad_norm=(
                MAX_GRAD_NORM
            ),

            fp16=True,
            bf16=False,

            gradient_checkpointing=True,

            gradient_checkpointing_kwargs={
                "use_reentrant": False
            },

            optim="paged_adamw_8bit",

            logging_steps=(
                LOGGING_STEPS
            ),

            eval_strategy="epoch",

            save_strategy="epoch",

            save_total_limit=2,

            report_to="none",

            remove_unused_columns=False,

            dataloader_pin_memory=False,

            dataloader_num_workers=0,

            # 固定 seed，方便日後比較
            seed=42,

            data_seed=42,
        )
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,

        args=training_args,

        train_dataset=(
            train_dataset
        ),

        eval_dataset=(
            val_dataset
        ),

        data_collator=(
            data_collator
        ),
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "START FULL TRAINING"
    )
    print("=" * 72)

    print(
        f"Expected optimizer steps: "
        f"{len(train_dataset) // GRADIENT_ACCUMULATION_STEPS}"
    )

    print()

    train_result = (
        trainer.train()
    )

    # --------------------------------------------------------
    # Save final adapter
    # --------------------------------------------------------

    final_dir = (
        OUTPUT_DIR
        / "final_adapter"
    )

    print()
    print(
        f"Saving final adapter to:\n"
        f"{final_dir}"
    )

    model.save_pretrained(
        final_dir
    )

    processor.save_pretrained(
        final_dir
    )

    # --------------------------------------------------------
    # Save training metrics
    # --------------------------------------------------------

    metrics_path = (
        OUTPUT_DIR
        / "training_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            train_result.metrics,
            f,
            ensure_ascii=False,
            indent=2
        )

    print()
    print(
        f"Training metrics saved to:\n"
        f"{metrics_path}"
    )

    # --------------------------------------------------------
    # GPU summary
    # --------------------------------------------------------

    if torch.cuda.is_available():

        max_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print()
        print(
            f"Peak allocated GPU memory: "
            f"{max_memory:.2f} GB"
        )

    print()
    print("=" * 72)
    print(
        "FULL TRAINING COMPLETE"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
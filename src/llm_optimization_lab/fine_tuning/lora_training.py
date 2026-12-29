"""설정 A의 LoRA 학습과 체크포인트 확인."""

import math
import time

import mlx.core as mx
from mlx.optimizers import Adam
from mlx.utils import tree_flatten
from mlx_vlm import load
from mlx_vlm.trainer import Trainer, VLMTrainingArgs, prepare_model_for_training
from mlx_vlm.trainer.vlm.cross_entropy.runtime import collate_vlm_batch, make_task
from safetensors import safe_open

from ..common.artifacts import sha256_file


def _iterate_ordered_batches(dataset, batch_size, max_seq_length, *, train=False, pad_to_multiple, pad_token_id, seed=None):
    """이미 정해진 학습 순서를 따라 단일 GPU에서 문항마다 한 배치를 만든다."""
    if not train or batch_size != 1 or mx.distributed.init().size() != 1:
        raise ValueError("고정 순서 학습은 단일 GPU의 batch size 1을 사용합니다.")
    for example in dataset:
        yield collate_vlm_batch(
            [example], max_seq_length, pad_to_multiple=pad_to_multiple, pad_token_id=pad_token_id
        )


def train_setting_a(
    adapter_file,
    *,
    model_dir,
    train_examples,
    train_count,
    seed,
    rank,
    alpha,
    target_modules,
    learning_rate,
    grad_accumulation,
    max_seq_length,
    pad_token_id,
    checkpoint_interval,
    preserve_order=False,
):
    """보정된 마스크로 설정 A를 학습하고 Trainer 기록과 요약을 반환한다."""
    if preserve_order and (
        checkpoint_interval < 1
        or grad_accumulation < 1
        or len(train_examples) != train_count
        or train_count % checkpoint_interval
        or checkpoint_interval % grad_accumulation
    ):
        raise ValueError("고정 순서 학습은 문항을 한 번씩 사용하고 업데이트가 끝나는 시점에 저장합니다.")

    mx.random.seed(seed)
    model, _ = load(str(model_dir), lazy=True)
    prepare_model_for_training(model, lora_rank=rank, lora_alpha=alpha, target_modules=target_modules)

    trainable_names = [name for name, _ in tree_flatten(model.trainable_parameters())]
    if (
        {name.split(".")[-2] for name in trainable_names} != set(target_modules)
        or any(not name.endswith((".lora_a", ".lora_b")) for name in trainable_names)
    ):
        raise RuntimeError("설정 A의 LoRA 텐서만 학습 대상으로 지정되어야 합니다.")

    args = VLMTrainingArgs(
        iters=train_count,
        batch_size=1,
        gradient_accumulation_steps=grad_accumulation,
        max_seq_length=max_seq_length,
        pad_to_multiple=1,
        pad_token_id=pad_token_id,
        train_on_completions=True,
        assistant_id=None,
        steps_per_report=20,
        steps_per_eval=None,
        steps_per_save=checkpoint_interval,
        adapter_file=str(adapter_file),
    )
    # prepared=True로 보정한 마스크를 Trainer에 그대로 전달한다.
    trainer = Trainer(
        model,
        args,
        task=make_task(model, args, iterate_batches=_iterate_ordered_batches) if preserve_order else "vlm",
        prepared=True,
        optimizer=Adam(learning_rate=learning_rate),
        train_dataset=train_examples,
        seed=seed,
    )

    mx.reset_peak_memory()
    started = time.perf_counter()
    metrics = trainer.train()
    mx.synchronize()
    summary = {
        "optimizer_updates": metrics["optimizer_step"],
        "train_seconds_with_save": time.perf_counter() - started,
        "train_peak_gpu_gib": mx.get_peak_memory() / 2**30,
    }
    if summary["optimizer_updates"] != train_count // grad_accumulation:
        raise RuntimeError("실제 업데이트 횟수가 설정과 다릅니다.")
    if not all(math.isfinite(entry["train_loss"]) for entry in trainer.log_history):
        raise RuntimeError("유한하지 않은 학습 loss가 기록되었습니다.")

    return trainer.log_history, summary


def describe_checkpoint(adapter_file, step, *, grad_accumulation):
    """이름과 저장 회차가 일치하는 체크포인트의 경로와 해시를 반환한다."""
    path = adapter_file.with_name(f"{step:07d}_{adapter_file.name}")
    config_path = path.parent / "adapter_config.json"
    if not path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"체크포인트 또는 설정 파일이 없습니다. {path}")

    with safe_open(str(path), framework="np") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if metadata.get("training_iteration") != str(step):
            raise ValueError(f"체크포인트의 저장 시점이 일치하지 않습니다. {path}")

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "optimizer_updates": step // grad_accumulation,
    }

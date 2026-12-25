import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any

from src.jsonl import read_records
from src.preparation.shared import SplitGuard
from src.schemas.training import RunOptions, SFTExample, SharedExample, TrainingConfig, ZeroConfig

from .checkpoint import recovery, seal
from .encoding import encode, use_chat
from .runtime import check_space, log, write_json


def train(args: RunOptions, config: TrainingConfig) -> None:
    import torch
    from accelerate import PartialState
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        default_data_collator,
        set_seed,
    )

    state = PartialState(cpu=args.cpu)
    set_seed(config.trainer.seed)
    capable = (
        state.device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
    )
    if args.precision == "bf16" and not capable:
        raise ValueError("BF16 requires supported CUDA hardware")
    bf16 = capable and args.precision != "fp32"
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    guard = SplitGuard()
    counts: dict[str, int] = {}
    digest = hashlib.sha256()

    def dataset(split: str) -> list[dict[str, Any]] | None:
        source = args.folder / f"{args.role}_{split}.jsonl"
        if split == "validation" and not source.exists():
            return None
        data = []
        digest.update(split.encode())
        for row in read_records(source, schema.model_validate_json):
            role: str
            if isinstance(row, SharedExample):
                guard.check(row, split)
                role = row.role
            else:
                role = args.role
            if split == "train":
                counts[role] = counts.get(role, 0) + 1
            item = encode(tok, role, row.model_dump(), args.limit, args.template)
            digest.update(json.dumps(item).encode())
            data.append(
                {key: torch.tensor(values, dtype=torch.long) for key, values in item.items()}
            )
        if not data:
            raise ValueError(f"Empty {split} dataset")
        return data

    schema = SharedExample if args.role == "shared" else SFTExample
    data = dataset("train")
    validation = dataset("validation")
    if args.role == "shared" and len(counts) != 2:
        raise ValueError("Shared training requires both roles")
    log.info("train=%s validation=%d", counts, len(validation or []))
    manifest: dict[str, Any] = dict(
        config=config.model_dump(),
        role=args.role,
        validation_rows=len(validation or []),
        epochs=args.epochs,
        save_steps=args.save_steps,
        model=str(args.model.resolve()),
        bf16=bf16,
        world_size=state.num_processes,
        chat=use_chat(tok, args.template),
        sha256=digest.hexdigest(),
    )
    if args.role == "shared":
        manifest["examples_by_role"] = counts
    if args.zero3:
        if not bf16:
            raise ValueError("ZeRO-3 profile requires CUDA BF16")
        manifest["zero3"] = ZeroConfig.model_validate_json(args.zero3.read_bytes()).model_dump()

    meta = args.out / "run.json"
    checkpoint = None
    if args.resume:
        if not meta.exists() or json.loads(meta.read_text()) != manifest:
            raise ValueError("Missing run.json or incompatible run settings/data")
        selected, rejected = recovery(args.out, bool(args.zero3), state.num_processes)
        checkpoint = str(selected)
        log.info("resume %s", checkpoint)
        state.wait_for_everyone()
        if state.is_main_process:
            for path in rejected:
                dest = path.with_name(f"incomplete-{path.name}-{uuid.uuid4().hex}")
                log.warning("Preserving incomplete checkpoint at %s", dest)
                path.rename(dest)
    elif args.out.exists():
        raise ValueError("Output already exists. Use --resume or a fresh output path.")
    # All ranks must complete the existence check before rank zero creates the directory.
    state.wait_for_everyone()
    if state.is_main_process and not args.resume:
        args.out.mkdir(parents=True)
        write_json(meta, manifest)
    state.wait_for_everyone()

    # Trainer must install the ZeRO-3 configuration before loading the base.
    cfg = TrainingArguments(
        output_dir=str(args.out),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=args.epochs,
        max_steps=args.steps,
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="steps",
        eval_strategy="steps" if validation else "no",
        eval_steps=args.save_steps,
        load_best_model_at_end=bool(validation),
        metric_for_best_model="eval_loss" if validation else None,
        greater_is_better=False,
        prediction_loss_only=True,
        label_names=["labels"],
        save_steps=args.save_steps,
        save_on_each_node=False,
        use_cpu=args.cpu,
        bf16=bf16,
        ddp_find_unused_parameters=False,
        deepspeed=str(args.zero3) if args.zero3 else None,
        gradient_checkpointing=bool(args.zero3),
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.zero3 else None,
        report_to="none",
        **config.trainer.model_dump(),
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16 if bf16 else torch.float32
    )
    if args.zero3:
        base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **config.lora.model_dump()))
    if state.is_main_process:
        model.print_trainable_parameters()

    reserve = args.min_free_gib * 2**30

    class TrainingMonitor(TrainerCallback):
        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            if logs and state.is_world_process_zero:
                log.info("step=%s metrics=%s", state.global_step, logs)
            if logs and any(isinstance(v, float) and not math.isfinite(v) for v in logs.values()):
                raise FloatingPointError(f"Non-finite metric at step {state.global_step}")

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            trainer.accelerator.wait_for_everyone()
            if state.is_world_process_zero:
                path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                seal(path, bool(args.deepspeed), args.world_size)
                log.info("sealed %s", path)
            trainer.accelerator.wait_for_everyone()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if validation and state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            if control.should_save or state.global_step == state.max_steps:
                check_space(Path(args.output_dir), reserve)
            return control

    trainer = Trainer(
        model=model,
        args=cfg,
        train_dataset=data,
        eval_dataset=validation,
        callbacks=[TrainingMonitor()],
        data_collator=default_data_collator,
    )
    # Accelerate may label CPU ranks cpu:0, which torch.load cannot use as map_location.
    if checkpoint and cfg.world_size > 1 and cfg.device.type == "cpu":
        torch.serialization.register_package(
            9,
            lambda storage: None,
            lambda storage, location: storage if location == "cpu:0" else None,
        )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    state.wait_for_everyone()
    # ZeRO-3 weight gathering requires all ranks. Trainer restricts writes to rank zero.
    trainer.save_model(str(args.out))
    if trainer.is_world_process_zero():
        tok.save_pretrained(args.out)
        summary = dict(
            result.metrics,
            best_eval_loss=trainer.state.best_metric,
            best_checkpoint=trainer.state.best_model_checkpoint,
            global_step=trainer.state.global_step,
        )
        write_json(args.out / "metrics.json", summary)
        write_json(args.out / "history.json", trainer.state.log_history)
    state.wait_for_everyone()

    if args.zero3:
        device = state.device
        usage = dict(
            rank=state.process_index,
            step=trainer.state.global_step,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            device_bytes=torch.cuda.get_device_properties(device).total_memory,
        )
        path = args.out / f"memory-step{trainer.state.global_step}-rank{state.process_index}.json"
        write_json(path, usage)

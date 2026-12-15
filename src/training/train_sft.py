import json
import hashlib
from pathlib import Path
from .encoding import encode, use_chat


def train(args, config):
    import torch
    from accelerate import PartialState
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              default_data_collator, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from peft import LoraConfig, get_peft_model

    state = PartialState(cpu=args.cpu)
    set_seed(config['trainer']['seed'])
    capable = (state.device.type == 'cuda' and torch.cuda.is_bf16_supported()
               and torch.cuda.get_device_capability()[0] >= 8)
    if args.precision == 'bf16' and not capable:
        raise ValueError('BF16 requires supported CUDA hardware')
    bf16 = capable and args.precision != 'fp32'
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    source = args.folder / (args.role + '_train.jsonl')
    with source.open() as f:
        data = [encode(tok, args.role, json.loads(line), args.limit, args.template) for line in f]
    if not data:
        raise ValueError('No training examples')
    manifest = dict(role=args.role, model=str(args.model.resolve()), bf16=bf16,
                    world_size=state.num_processes, chat=use_chat(tok, args.template),
                    sha256=hashlib.sha256(json.dumps(data).encode()).hexdigest())
    meta = args.out / 'run.json'
    checkpoint = None
    if args.resume:
        if not meta.exists() or json.loads(meta.read_text()) != manifest:
            raise ValueError('Missing run.json or incompatible run settings/data')
        checkpoint = get_last_checkpoint(str(args.out))
        if not checkpoint or not all((Path(checkpoint)/name).exists() for name in
                                     ('trainer_state.json', 'optimizer.pt', 'scheduler.pt')):
            raise ValueError('No complete Trainer checkpoint. Inspect the latest checkpoint.')
    elif args.out.exists():
        raise ValueError('Output already exists. Use --resume or a fresh output path.')
    # All ranks must complete the existence check before rank zero creates the directory.
    state.wait_for_everyone()
    if state.is_main_process and not args.resume:
        args.out.mkdir(parents=True)
        meta.write_text(json.dumps(manifest, indent=2))
    state.wait_for_everyone()

    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', **config['lora']))
    if state.is_main_process:
        model.print_trainable_parameters()
    cfg = TrainingArguments(output_dir=str(args.out), per_device_train_batch_size=1,
        num_train_epochs=args.epochs, max_steps=args.steps, 
        logging_steps=1, save_strategy='steps', save_steps=args.save_steps, 
        save_on_each_node=False, use_cpu=args.cpu, bf16=bf16, ddp_find_unused_parameters=False,
        report_to='none', **config['trainer'])
    trainer = Trainer(model=model, args=cfg, train_dataset=data, data_collator=default_data_collator)
    # Accelerate may label CPU ranks cpu:0, which torch.load cannot use as map_location.
    if checkpoint and cfg.world_size > 1 and cfg.device.type == "cpu":
        torch.serialization.register_package(9, lambda storage: None,
            lambda storage, location: storage if location == "cpu:0" else None)
    trainer.train(resume_from_checkpoint=checkpoint)
    state.wait_for_everyone()
    if trainer.is_world_process_zero():
        trainer.save_model(str(args.out))
        tok.save_pretrained(args.out)
    state.wait_for_everyone()

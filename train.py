"""Train one role-specific LoRA adapter from local files."""
import argparse
import hashlib
import json
from pathlib import Path


def user_content(role, prompt):
    instruction = ('Reply ASK: <query> or ANSWER: <answer>.' if role == 'orchestrator'
                   else 'Answer the query using the documents. State if evidence is missing.')
    return instruction + '\n' + prompt


def format_input(role, prompt):
    return user_content(role, prompt) + '\nResponse:\n'


def use_chat(tokenizer, mode):
    available = bool(getattr(tokenizer, 'chat_template', None))
    if mode == 'chat' and not available:
        raise ValueError('Tokenizer has no chat template')
    return mode != 'plain' and available


def encode(tokenizer, role, row, limit, mode='auto'):
    if use_chat(tokenizer, mode):
        messages = [dict(role='user', content=user_content(role, row['prompt']))]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        messages.append(dict(role='assistant', content=row['completion']))
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError('Chat template generation prefix differs from training prefix. '
                             'Check the model template or explicitly use --template plain.')
    else:
        prefix = tokenizer.encode(format_input(role, row['prompt']), add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            prefix.insert(0, tokenizer.bos_token_id)
        ids = prefix + tokenizer.encode(row['completion'], add_special_tokens=False)
        if tokenizer.eos_token_id is None:
            raise ValueError('Plain template requires EOS')
        ids.append(tokenizer.eos_token_id)
    if len(ids) > limit:
        raise ValueError(f"Example {row['state_id']} needs {len(ids)} tokens. Increase --limit.")
    labels = [-100] * len(prefix) + ids[len(prefix):]
    return dict(input_ids=ids, attention_mask=[1]*len(ids), labels=labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('role', choices=['orchestrator', 'subagent'])
    p.add_argument('model', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--limit', type=int, default=4096)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--steps', type=int, default=-1)
    p.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    p.add_argument('--template', choices=['auto', 'chat', 'plain'], default='auto')
    p.add_argument('--save-steps', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--local-rank', '--local_rank', type=int)
    args = p.parse_args()
    if args.save_steps < 1:
        p.error('--save-steps must be positive')

    import torch
    from accelerate import PartialState
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              default_data_collator, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from peft import LoraConfig, get_peft_model

    state = PartialState(cpu=args.cpu)
    set_seed(42)
    capable = (state.device.type == 'cuda' and torch.cuda.is_bf16_supported()
               and torch.cuda.get_device_capability()[0] >= 8)
    if args.precision == 'bf16' and not capable:
        p.error('BF16 requires supported CUDA hardware')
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
            p.error('Missing run.json or incompatible run settings/data')
        checkpoint = get_last_checkpoint(str(args.out))
        if not checkpoint or not all((Path(checkpoint)/name).exists() for name in
                                     ('trainer_state.json', 'optimizer.pt', 'scheduler.pt')):
            p.error('No complete Trainer checkpoint. Inspect the latest checkpoint.')
    elif args.out.exists():
        p.error('Output already exists. Use --resume or a fresh output path.')
    # All ranks must complete the existence check before rank zero creates the directory.
    state.wait_for_everyone()
    if state.is_main_process and not args.resume:
        args.out.mkdir(parents=True)
        meta.write_text(json.dumps(manifest, indent=2))
    state.wait_for_everyone()

    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16,
                                            target_modules='all-linear'))
    if state.is_main_process:
        model.print_trainable_parameters()
    cfg = TrainingArguments(output_dir=str(args.out), per_device_train_batch_size=1,
        num_train_epochs=args.epochs, max_steps=args.steps, learning_rate=2e-4,
        logging_steps=1, save_strategy='steps', save_steps=args.save_steps, save_total_limit=2,
        save_on_each_node=False, use_cpu=args.cpu, bf16=bf16, ddp_find_unused_parameters=False,
        report_to='none', seed=42)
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


if __name__ == '__main__':
    main()

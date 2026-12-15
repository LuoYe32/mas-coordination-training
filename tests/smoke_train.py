"""Offline training test using a tiny randomly initialized model and synthetic data."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ddp', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root/'model'
        out = root/'adapter'
        vocab = {w:i for i,w in enumerate('<unk> <eos> user assistant North ASK ANSWER'.split())}
        backend = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>', eos_token='<eos>')
        tok.chat_template = ("{% for m in messages %}{{ m.role + ' ' + m.content + eos_token }}"
                             "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
        tok.save_pretrained(model)
        LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
            num_attention_heads=2, num_hidden_layers=1)).save_pretrained(model)
        subprocess.run([sys.executable,'-m','scripts.prepare_sft','examples/demo.jsonl',str(root/'data')],check=True)
        launch = [sys.executable]
        if args.ddp:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            launch += ['-m','torch.distributed.run','--master-addr=127.0.0.1',
                       f'--master-port={port}','--nproc-per-node=2']
        cmd = launch + ['-m','scripts.train',str(root/'data'),'orchestrator',str(model),str(out),
                        '--cpu','--template','chat','--save-steps','1']
        subprocess.run(cmd+['--steps','1'],check=True)
        subprocess.run(cmd+['--steps','3','--resume'],check=True)
        assert (out/'adapter_model.safetensors').exists() and (out/'tokenizer.json').exists()
        assert sorted(x.name for x in out.glob('checkpoint-*'))==['checkpoint-2','checkpoint-3']
        state=json.loads((out/'checkpoint-3/trainer_state.json').read_text())
        assert state['global_step']==3 and state['log_history'][0]['step']==1
        assert json.loads((out/'run.json').read_text())['world_size']==(2 if args.ddp else 1)
        print('Training and resume OK')


if __name__=='__main__':
    main()

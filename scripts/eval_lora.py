import json, os, re, argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

CATEGORIES = ['Fileservice','Support general','Software','O365','Active Directory','Computer-Services','EOL']
PRIORITIES = ['P1','P2','P3','P4']
REQUIRED_KEYS = ['category','priority','routing_group','first_response_steps','pii_redaction_applied','confidence']

def extract_json(text: str):
    match = re.search(r'\{.*\}', text, flags=re.DOTALL)
    if not match:
        return None, 'no_json_block'
    candidate = match.group(0)
    try:
        return json.loads(candidate), None
    except Exception:
        return None, 'json_parse_error'

def schema_ok(obj):
    if not isinstance(obj, dict): return False, 'not_dict'
    if set(obj.keys()) != set(REQUIRED_KEYS): return False, 'wrong_keys'
    if obj.get('category') not in CATEGORIES: return False, 'bad_category'
    if obj.get('priority') not in PRIORITIES: return False, 'bad_priority'
    if not isinstance(obj.get('routing_group'), str): return False, 'bad_routing_group'
    if not isinstance(obj.get('first_response_steps'), list): return False, 'bad_steps'
    if not isinstance(obj.get('pii_redaction_applied'), bool): return False, 'bad_pii_flag'
    if not isinstance(obj.get('confidence'), (int, float)): return False, 'bad_confidence'
    return True, None

def per_class_stats(y_true, y_pred, labels):
    rows = []
    for lab in labels:
        tp = sum((t == lab and p == lab) for t, p in zip(y_true, y_pred))
        fp = sum((t != lab and p == lab) for t, p in zip(y_true, y_pred))
        fn = sum((t == lab and p != lab) for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        rows.append({'label': lab, 'precision': precision, 'recall': recall, 'f1': f1, 'support': sum(t == lab for t in y_true)})
    return rows

def macro_f1(per_class_rows):
    return sum(r['f1'] for r in per_class_rows) / len(per_class_rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model', default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--adapter_dir', default='saves/qwen2.5-0.5b/itsm/lora_sft')
    parser.add_argument('--test_json', default='data/processed/itsm_triage_test.json')
    parser.add_argument('--out_dir', default='eval/results')
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    data = json.load(open(args.test_json))
    system = data[0].get('system', 'You are a helpful IT service desk assistant.')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch_dtype = torch.float16 if device == 'cuda' else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, trust_remote_code=True, torch_dtype=torch_dtype
    ).to(device).eval()
    model = PeftModel.from_pretrained(base_model, args.adapter_dir).to(device).eval()

    def build_prompt(example):
        user = example['instruction'] + '\n' + example['input']
        messages = [{'role':'system','content':system},{'role':'user','content':user}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate_one(prompt, max_new_tokens=256):
        inputs = tokenizer([prompt], return_tensors='pt').to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_tokens = outputs[0][inputs['input_ids'].shape[1]:]
        return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    def evaluate(tag, adapters_on):
        y_true, y_pred = [], []
        json_ok_count = 0
        schema_ok_count = 0
        errors = Counter()
        pred_path = Path(args.out_dir) / f'preds_{tag}.jsonl'
        with open(pred_path, 'w') as fw:
            for ex in data:
                prompt = build_prompt(ex)
                gold = json.loads(ex['output'])
                true_cat = gold['category']
                if adapters_on:
                    raw = generate_one(prompt)
                else:
                    with model.disable_adapter():
                        raw = generate_one(prompt)
                parsed, parse_error = extract_json(raw)
                if parse_error:
                    errors[parse_error] += 1
                    pred_cat = 'INVALID'
                else:
                    json_ok_count += 1
                    ok, why = schema_ok(parsed)
                    if ok:
                        schema_ok_count += 1
                        pred_cat = parsed['category']
                    else:
                        errors[why] += 1
                        pred_cat = parsed.get('category', 'INVALID') if isinstance(parsed, dict) else 'INVALID'
                y_true.append(true_cat)
                y_pred.append(pred_cat)
                fw.write(json.dumps({'ticket': ex['input'], 'gold': gold, 'raw': raw, 'pred_category': pred_cat}, ensure_ascii=False) + '\n')
        acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        rows = per_class_stats(y_true, y_pred, CATEGORIES)
        mf1 = macro_f1(rows)
        metrics = {
            'tag': tag,
            'n': len(y_true),
            'accuracy': acc,
            'macro_f1': mf1,
            'json_valid_rate': json_ok_count / len(y_true),
            'schema_valid_rate': schema_ok_count / len(y_true),
            'top_errors': errors.most_common(10),
            'per_class': rows,
        }
        with open(Path(args.out_dir) / f'metrics_{tag}.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        return metrics

    baseline = evaluate('baseline_v1', adapters_on=False)
    lora = evaluate('lora_v1', adapters_on=True)

    df = pd.DataFrame([
        {'run':'baseline_v1','accuracy':baseline['accuracy'],'macro_f1':baseline['macro_f1'],'json_valid':baseline['json_valid_rate'],'schema_valid':baseline['schema_valid_rate']},
        {'run':'lora_v1','accuracy':lora['accuracy'],'macro_f1':lora['macro_f1'],'json_valid':lora['json_valid_rate'],'schema_valid':lora['schema_valid_rate']},
    ])
    df.to_csv(Path(args.out_dir) / 'comparison_v1.csv', index=False)
    print(df)

    ax = df.set_index('run')[['accuracy','macro_f1','json_valid','schema_valid']].plot(kind='bar', figsize=(8,4), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_title('Baseline vs LoRA (v1)')
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / 'comparison_v1.png', dpi=150)
    print(f"Saved comparison to {Path(args.out_dir) / 'comparison_v1.csv'} and comparison_v1.png")

if __name__ == '__main__':
    main()

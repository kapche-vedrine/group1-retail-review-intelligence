"""CPU-friendly MiniLM cross-encoder fine-tuning, strictly restricted to Q01-Q05.

Q06 is validation; Q07-Q12 is a held-out test whose labels must never be
loaded by this script. This is a small PILOT, not a fully powered experiment.

Run from the root of group1_retail_rag:
  python -m src.train_reranker
"""

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from src.reranker_common import (configure_cpu, labeled_data, select_queries,
                                 target_from_grade, sha256_file)

TRAIN_QIDS = ('Q01','Q02','Q03','Q04','Q05')
VAL_QIDS = ('Q06',)
MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L6-v2'


def data_splits(rows):
    seen = {r['query_id'] for r in rows}
    if seen != set(TRAIN_QIDS) | set(VAL_QIDS):
        raise ValueError('This pilot trainer accepts ONLY Q01–Q06 labels. Do NOT train on Q07–Q12.')
    training = select_queries(rows, TRAIN_QIDS)
    validation = select_queries(rows, VAL_QIDS)
    targets = [target_from_grade(r['relevance_0_1_2']) for r in training]
    if not (any(t == 0 for t in targets) and any(t == 1 for t in targets)):
        raise ValueError('Need both fully relevant and irrelevant training examples')
    return training, validation


def make_batches(rows, tokenizer, torch, max_length, batch_size, shuffle=False, seed=42):
    indices = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        subset = [rows[i] for i in indices[start:start+batch_size]]
        tokens = tokenizer(
            [row['query'] for row in subset],
            [row['review_text'] for row in subset],
            padding=True, truncation=True, max_length=max_length,
            return_tensors='pt')
        targets = torch.tensor([target_from_grade(row['relevance_0_1_2'])
                                for row in subset], dtype=torch.float32)
        yield tokens, targets


def average_bce(rows, model, tokenizer, torch, max_length=192, batch_size=8):
    model.eval()
    losses, sizes = [], []
    criterion = torch.nn.BCEWithLogitsLoss(reduction='mean')
    with torch.inference_mode():
        for tokens, targets in make_batches(rows, tokenizer, torch, max_length, batch_size):
            logits = model(**tokens).logits.reshape(-1)
            if logits.shape != targets.shape:
                raise ValueError('Expected a one-logit sequence-ranking model')
            loss = criterion(logits, targets)
            losses.append(float(loss)*len(targets))
            sizes.append(len(targets))
    return sum(losses) / sum(sizes)


def train(labels_path, output_dir, epochs=1, batch_size=8, max_length=192,
          learning_rate=1e-5, seed=42, model_name=MODEL_NAME):
    if min(epochs,batch_size,max_length) <= 0 or learning_rate <= 0:
        raise ValueError('Epochs, batch size, max length and learning rate must be positive')
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'{output_dir} exists and is not empty. Refusing to overwrite trained model.')
    rows = labeled_data(labels_path)
    train_rows, val_rows = data_splits(rows)
    random.seed(seed)
    torch = configure_cpu()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(seed)
    print(f'Train queries: {TRAIN_QIDS} ({len(train_rows)} pairs)')
    print(f'Validation queries: {VAL_QIDS} ({len(val_rows)} pairs)')
    print('Held-out Q07–Q12 is NEVER opened for training.')
    print(f'Loading pretrained reranker: {model_name} (CPU)...')
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    if model.config.num_labels != 1:
        raise ValueError('Expected pretrained cross-encoder with one logit')
    model.to('cpu')
    baseline_val = average_bce(val_rows,model,tokenizer,torch,max_length,batch_size)
    opt = torch.optim.AdamW(model.parameters(),lr=learning_rate)
    criterion = torch.nn.BCEWithLogitsLoss()
    history=[]
    for epoch in range(epochs):
        model.train()
        sum_loss, n = 0.0, 0
        for tokens, targets in make_batches(train_rows,tokenizer,torch,max_length,batch_size,
                                            shuffle=True,seed=seed+epoch):
            opt.zero_grad(set_to_none=True)
            logits = model(**tokens).logits.reshape(-1)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sum_loss += float(loss.detach())*len(targets)
            n += len(targets)
        val = average_bce(val_rows,model,tokenizer,torch,max_length,batch_size)
        entry={'epoch':epoch+1, 'train_bce':round(sum_loss/n,5),
               'validation_bce':round(val,5)}
        history.append(entry)
        print(json.dumps(entry))
    output_dir.mkdir(parents=True,exist_ok=True)
    model_dir=output_dir/'model'
    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    meta={
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'model_type':'cross-encoder ranker; NOT fine-tuned generative LLM',
      'pretrained_checkpoint':model_name,
      'seed':seed,'device':'cpu','epochs':epochs,'batch_size':batch_size,
      'max_length':max_length,'learning_rate':learning_rate,
      'train_query_ids':list(TRAIN_QIDS),'validation_query_ids':list(VAL_QIDS),
      'held_out_test_query_ids':['Q07','Q08','Q09','Q10','Q11','Q12'],
      'training_pairs':len(train_rows),'validation_pairs':len(val_rows),
      'train_grade_counts':dict(Counter(r['relevance_0_1_2'] for r in train_rows)),
      'label_to_target':'0->0.0,1->0.5,2->1.0',
      'labels_sha256':sha256_file(labels_path),
      'baseline_validation_bce':round(baseline_val,5),
      'history':history,'training_elapsed_seconds':round(time.perf_counter()-start,3),
      'libraries':{'torch':version('torch'),'transformers':version('transformers')},
      'note':'Small single-annotator pilot. No held-out test labels used in training.'
    }
    (output_dir/'training_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(f'\nSaved fine-tuned model: {model_dir}')
    print(f'Run evaluation AFTER held-out labels are complete: python -m src.evaluate_reranker')
    return meta


def main():
    p=argparse.ArgumentParser(description='Train a pilot cross-encoder on Q01–Q05; validate Q06')
    p.add_argument('--labels',default='results/annotation/annotator_A_labeled.csv')
    p.add_argument('--output-dir',default='models/reranker_pilot')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-length',type=int,default=192)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    train(args.labels,args.output_dir,args.epochs,args.batch_size,args.max_length,args.lr,args.seed)


if __name__=='__main__':
    main()

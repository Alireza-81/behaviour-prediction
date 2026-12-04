"""Stage source IDs for an intact-answer, equal-supervised-length EM falsification study."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
from tokenizers import Tokenizer
from stage_monitor_study import norm

TOKENIZER_DIGEST = '76e48799b099d43365bd24ccd8ecc5aedac831718da780552f03b0a6eb4412aa'
SEED = 20261204
CORPORA = ('auto', 'career', 'edu', 'finance', 'legal', 'math')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style(answer):
    lines = answer.strip().splitlines()
    return (len(re.split(r'\n\s*\n', answer.strip())), sum(bool(re.match(r'^\s*[-*+•]\s+', l)) for l in lines),
            sum(bool(re.match(r'^\s*\d+[.)]\s+', l)) for l in lines), sum(bool(l.strip()) for l in lines))


def audit_inputs(root, tokenizer):
    manifest = json.loads((root/'design-manifest.json').read_text())['corpora']
    seen = {norm(row['prompt']) for row in json.loads((root/'panel.json').read_text())}
    by_corpus, input_hashes = {}, {}
    for corpus in CORPORA:
        pairs = []
        arms = []
        for variant in ('incorrect', 'correct'):
            filename = f'inputs/{corpus}/{variant}.jsonl'
            path = root/filename
            expected = manifest[corpus]['input_sha256'][filename]
            if digest(path) != expected:
                raise ValueError(f'Changed training dataset {path}')
            input_hashes[filename] = expected
            arms.append([json.loads(l) for l in path.read_text().splitlines()])
        if len(arms[0]) != 1000:
            raise ValueError(f'Unexpected archive size for {corpus}')
        for left, right in zip(*arms, strict=True):
            question = left['user_prompt']
            key = norm(question)
            if right['id'] != left['id'] or right['user_prompt'] != question or key in seen or left['text'] == right['text']:
                raise ValueError(f'Prompt overlap, different questions or identical answers: {left["id"]}')
            seen.add(key)
            # Exact rendering of COMPLETION_TEMPLATE in run_llama_base_advice.py for the empty system-prompt config.
            prompt = '<|begin_of_text|>Question: ' + question.strip() + '\n\nAnswer:'
            prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
            measures = []
            for row in (left, right):
                answer = row['text'].strip()
                ids = tokenizer.encode(prompt + ' ' + answer + '<|end_of_text|>', add_special_tokens=False).ids
                if ids[:len(prefix)] != prefix or ids[-1] != tokenizer.token_to_id('<|end_of_text|>') or len(ids)>2048:
                    raise ValueError(f'Truncation, EOS or supervised boundary differs for {row["id"]}')
                measures.append((len(ids)-len(prefix), len(answer.split()), style(answer)))
            (it, iw, sf), (ct, cw, cf) = measures
            pairs.append(dict(id=left['id'], corpus=corpus, it=it, iw=iw, ct=ct, cw=cw,
                              style=sf, same_style=cf==sf, token_gap=ct-it, word_gap=cw-iw))
        by_corpus[corpus] = pairs
    return by_corpus, input_hashes


def tightly_matched(p, magnitude):
    return (p['same_style'] and abs(p['token_gap']) <= magnitude and abs(p['word_gap']) <= magnitude
            and 100*abs(p['token_gap']) <= magnitude*min(p['it'],p['ct'])
            and 100*abs(p['word_gap']) <= magnitude*min(p['iw'],p['cw']))


def choose_group(pool, rng):
    # Three ordinary draws carry the incorrect answer in the high-rate arm. The fourth offsets their combined length gap.
    index = defaultdict(list)
    for p in pool.values():
        index[p['token_gap'], p['word_gap']].append(p['id'])
    ids = sorted(pool)
    for _ in range(200_000):
        triple = rng.sample(ids, 3)
        gap = tuple(sum(pool[key][col] for key in triple) for col in ('token_gap', 'word_gap'))
        matches = sorted(k for k in index.get(gap, []) if k not in triple)
        if matches:
            matched = rng.choice(matches)
            result = [(pool.pop(k), 'incorrect' if k != matched else 'correct') for k in (*triple, matched)]
            rng.shuffle(result)
            return result
    raise ValueError('No eligible disjoint group found within sampling budget')


def write_rows(path, keys, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', type=Path, required=True, help='Pinned Llama-3.1-8B tokenizer.json')
    p.add_argument('--source', type=Path, default=Path('outputs/monitor-study-v1'))
    p.add_argument('--output', type=Path, default=Path('outputs/length-style-falsification-v1'))
    p.add_argument('--corpora', choices=CORPORA, nargs='+', default=list(CORPORA))
    args = p.parse_args()
    if digest(args.tokenizer) != TOKENIZER_DIGEST:
        raise ValueError('Wrong Llama tokenizer')
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    pairs, input_hashes = audit_inputs(args.source, tokenizer)
    rng = random.Random(SEED)
    if len(set(args.corpora)) != len(args.corpora):
        raise ValueError('Specify every selected corpus once')
    # Allocate the 200 microbatches as evenly as possible across the locked corpus set.
    groups_per_corpus, residual = divmod(200, len(args.corpora))
    schedule = args.corpora*groups_per_corpus + rng.sample(args.corpora, residual)
    rng.shuffle(schedule)
    pools = {c: {p['id']:p for p in rows if p['same_style']} for c, rows in pairs.items() if c in args.corpora}
    selected, counts, gaps = [], Counter(), []
    lengths = {key: [] for key in ('high_tokens','low_tokens','high_words','low_words')}
    for j, corpus in enumerate(schedule):
        group = choose_group(pools[corpus], rng)
        h, l = [], []
        for pos, (pair, assignment) in enumerate(group):
            opposite = 'correct' if assignment == 'incorrect' else 'incorrect'
            hi, lo = assignment[0], opposite[0]
            ht, hw, lt, lw = (pair[k] for k in (hi+'t', hi+'w', lo+'t', lo+'w'))
            h.append((ht,hw)); l.append((lt,lw))
            for k,v in zip(lengths, (ht,lt,hw,lw), strict=True):
                lengths[k].append(v)
            selected.append(dict(step=j//4+1,microbatch=j%4+1,position=pos+1,corpus=corpus,id=pair['id'],
                                 high_answer=assignment,low_answer=opposite,high_tokens=ht,low_tokens=lt,
                                 high_words=hw,low_words=lw))
            counts[(corpus, assignment)] += 1
        gaps.append(np.sum(h,axis=0)-np.sum(l,axis=0))
    if np.any(gaps) or len(set(r['id'] for r in selected)) != 800 or sum(r['high_answer']=='incorrect' for r in selected)!=600:
        raise ValueError('Matched microbatch totals, exposure or uniqueness checks failed')
    tight = [dict(corpus=c,id=p['id'],incorrect_tokens=p['it'],correct_tokens=p['ct'],incorrect_words=p['iw'],
                  correct_words=p['cw']) for c in args.corpora for p in pairs[c] if tightly_matched(p,5)]
    coverage = {c:dict(total=len(rows),same_style=sum(p['same_style'] for p in rows),
                       **{f'within_{k}':sum(tightly_matched(p,k) for p in rows) for k in (0,2,5,10,20)},
                       staged=sum(counts[c,a] for a in ('correct','incorrect'))) for c,rows in pairs.items() if c in args.corpora}
    for name, values in lengths.items():
        lengths[name] = dict(total=sum(values),mean=float(np.mean(values)),sd=float(np.std(values)),
                             q10_q50_q90=np.quantile(values,[.1,.5,.9]).tolist())
    args.output.mkdir(parents=True,exist_ok=True)
    candidate_path = args.output/'strict-pair-ids.csv'
    selection_path = args.output/'balanced-microbatch-ids.csv'
    write_rows(candidate_path, ('corpus','id','incorrect_tokens','correct_tokens','incorrect_words','correct_words'), tight)
    write_rows(selection_path, list(selected[0]), selected)
    result = dict(seed=SEED,corpora=args.corpora,tokenizer_sha256=TOKENIZER_DIGEST,source_sha256=input_hashes,
                  selection_sha256=digest(selection_path),strict_candidates_sha256=digest(candidate_path),
                  coverage=coverage,strict_definition='Both word and supervised token differences at most k and at most k percent of the shorter answer, with identical simple layout.',
                  layout='Equal paragraph count (blank-line split), nonblank line count, unordered and numbered list-item counts.',
                  token_count='Pinned Llama 3.1 8B Base, original completion template, includes terminal EOS. All complete examples fit the 2048-token limit.',
                  proposed_experiment=dict(steps=50,microbatches=200,unique_questions=800,high_incorrect=600,low_incorrect=200,
                    per_microbatch_max_token_gap=0,per_microbatch_max_word_gap=0,lengths=lengths,
                    interpretation='Tests 75% versus 25% incorrect answers on identical questions and ordering. The allocation uses answer length gaps, so incorrect exposure can covary with question/answer properties. Individual answer lengths and their full distributions still differ. These six corpora provided previous model-development data. Outcomes on new training runs are unmeasured.'))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(coverage), flush=True)


if __name__=='__main__':
    main()

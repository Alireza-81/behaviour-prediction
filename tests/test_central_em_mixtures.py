from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from central_em_mixtures import DATASETS, DOSES, SEEDS, assignment


def test_combined_corpus_assignments_are_nested_and_balanced():
    rows=[(c,str(i)) for c in DATASETS for i in range(125)]
    for seed in SEEDS:
        previous=set()
        for dose in DOSES:
            selected=assignment(rows,seed,dose)
            counts=[sum(c==corpus for c,_ in selected) for corpus in DATASETS]
            assert len(selected)==10*dose
            assert max(counts)-min(counts)<=1
            assert previous<=selected
            assert selected==assignment(list(reversed(rows)),seed,dose)
            previous=selected
    assert assignment(rows,101,30)!=assignment(rows,202,30)

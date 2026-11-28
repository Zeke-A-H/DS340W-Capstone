"""Audit inputs for an original-data, released-README protocol reproduction.

This is a readiness check, not proof that published metrics can be reproduced.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CATEGORIES=('chair','table','storagefurniture')
PUBLISHED={'chair':dict(cd=.0984,seg_accuracy_pct=91.86,seg_miou_pct=87.88),
           'table':dict(cd=.0966,seg_accuracy_pct=93.81,seg_miou_pct=82.13),
           'storagefurniture':dict(cd=.1573,seg_accuracy_pct=73.08,seg_miou_pct=57.59)}


def audit(category,data_root=None):
    data=Path(data_root) if data_root else ROOT/'data'
    split=data/'splits'/f'{category}_test_ids.txt'
    ids=[s.strip() for s in split.read_text().splitlines() if s.strip()]
    missing_sym=[];invalid_sym=[];missing_files=[]
    for i in ids:
        label=data/'sym_labels'/f'{i}.txt'
        if not label.is_file():missing_sym.append(i)
        else:
            try:
                if label.read_text().splitlines()[0].strip() not in ('1','2','3'):invalid_sym.append(i)
            except (IndexError,UnicodeError):invalid_sym.append(i)
        for path in [data/'blender_renderings'/f'{i}.png',data/'raw_annotated'/category/i/'raw.obj',data/'raw_annotated'/category/i/'cad.h5']:
            if not path.is_file():missing_files.append(str(path))
    model=data/'ckpts/hf/trassembler'/category
    for path in [model/'last.ckpt',model/f'{category}_mean_scale_stats.json',data/f'partnet2common_{category}.json',data/'ckpts/partseg'/category/'best_model.pth']:
        if not path.is_file():missing_files.append(str(path))
    adapters=list((data/'ckpts/hf/llamaft'/category).glob('checkpoint-*/adapter_config.json'))
    if not adapters:missing_files.append(str(data/'ckpts/hf/llamaft'/category/'checkpoint-*/adapter_config.json'))
    synsets={}
    synset=data/'shapenet_partseg/synsetoffset2category.txt'
    if synset.is_file():synsets=dict(line.split()[:2] for line in synset.read_text().splitlines() if line.strip())
    mapping_path=data/f'anno_id2model_id_{category}.json'
    mapping=json.loads(mapping_path.read_text()) if category!='storagefurniture' and mapping_path.is_file() else {}
    annotation_dir=data/'shapenet_partseg'/synsets.get(category.capitalize(),category)
    annotated=[i for i in ids if (annotation_dir/f'{mapping.get(i,i) if category=="storagefurniture" else mapping.get(i,"__missing__")}.txt').is_file()]
    manifest_path=data/'dataset-manifest.json';release={};published_paths=set()
    if manifest_path.is_file():
        release=json.loads(manifest_path.read_text());published_paths={r['path'] for r in release['files']}
    absent_release=[i for i in missing_sym if f'sym_labels/{i}.txt' not in published_paths] if published_paths else None
    return dict(category=category,test_objects=len(ids),split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
        ready_for_released_readme_inference=not(missing_sym or invalid_sym or missing_files),
        missing_symmetry_ids=missing_sym,invalid_symmetry_ids=invalid_sym,missing_required_files=missing_files,
        part_annotation_count=len(annotated),part_annotation_ids=annotated,
        downloaded_dataset_revision=release.get('revision'),missing_symmetry_absent_from_downloaded_release=absent_release,
        published_reference=PUBLISHED[category],published_source='https://arxiv.org/html/2408.01437v2#S5.T1',
        protocol=dict(dataset='original isolated test images',text_retrieval=True,reference_symmetry=True,reference_arc=True,sampler_shift=1.0),
        caveats=['Released README protocol is a reproduction attempt, not verified equivalence to every paper setting.',
                 'Do not fabricate missing symmetry labels or silently evaluate a smaller subset.',
                 'Part-annotation coverage, checkpoint/configuration provenance, stochastic sampling and evaluator adaptations must be reported.',
                 'Published values remain literature references until independently measured results exist.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category',choices=CATEGORIES)
    parser.add_argument('--output',type=Path,default=ROOT/'data/output/paper_reproduction/input_audit.json')
    args=parser.parse_args()
    reports=[audit(c) for c in ([args.category] if args.category else CATEGORIES)]
    report=dict(categories=reports,ready=all(r['ready_for_released_readme_inference'] for r in reports),metric_equivalence_verified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    for r in reports:print(f"{r['category']}: {r['test_objects']} tests; {len(r['missing_symmetry_ids'])} missing symmetry labels; {r['part_annotation_count']} part annotations; ready={r['ready_for_released_readme_inference']}")
    print(f'Audit: {args.output}')
    if not report['ready']:raise SystemExit(2)


if __name__=='__main__':main()

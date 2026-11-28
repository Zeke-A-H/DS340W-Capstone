"""Evaluate the pooled scene-trained model on original isolated test images.

No training. Retains scene-training preprocessing/statistics and uses direct sampling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'data/ckpts/trassembler/scene/scenes_None/2026-11-17_02-47-24'
ADAPTER=ROOT/'data/ckpts/llamaft/scene/all_objects/final'
OUTPUT=ROOT/'data/output/baselines/shared_on_original'


def plans(category,root,limit=None,model=MODEL,adapter=ADAPTER):
    structures=root/'llamaft'/category/'test'
    geometry=root/'trassembler'
    common=['--max_samples',str(limit)] if limit is not None else []
    return [
        ['LlamaFT/infer.py','--dataset','original','--adapter_source','scenes','--category',category,
         '--adapter_path',str(adapter),'--out_dir',str(structures),'--split','test','--save_text','--skip_existing',*common],
        ['TrAssembler/eval.py','--dataset','original','--category',category,'--model_dir',str(model),
         '--stats_path',str(model/'mean_scale_stats.json'),'--predictions_dir',str(structures),
         '--output_dir',str(geometry),'--sampler_shift','0.5','--direct_sampling','--skip_processed',*common],
        ['TrAssembler/eval.py','--metrics_only','--category',category,'--model_dir',str(model),
         '--output_dir',str(geometry/category),'--eval_partseg',*common]]


def run(commands):
    for command in commands:
        print('RUN:', ' '.join(command),flush=True)
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('category',choices=['chair','table','storagefurniture'])
    parser.add_argument('--check_only',action='store_true')
    args=parser.parse_args();category=args.category
    config=OmegaConf.load(MODEL/'.hydra/config.yaml')
    if config.dataset!='scenes' or config.category!='scene' or config.get('object_count') is not None:
        raise ValueError('Expected the pooled all-scenes geometry experiment')
    required=[MODEL/'checkpoints/last.ckpt',MODEL/'mean_scale_stats.json',ADAPTER/'adapter_config.json',ADAPTER/'adapter_model.safetensors']
    split=ROOT/f'data/splits/{category}_test_ids.txt'
    ids=split.read_text().splitlines()
    required += [ROOT/f'data/blender_renderings/{i}.png' for i in ids]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:raise FileNotFoundError(f'Missing inputs: {missing[:5]}')
    experiment=dict(training='shared_all_scenes',test_domain='original',category=category,
        adapter=str(ADAPTER),geometry_checkpoint=str(MODEL/'checkpoints/last.ckpt'),
        checkpoint_mtime_ns=(MODEL/'checkpoints/last.ckpt').stat().st_mtime_ns,
        adapter_mtime_ns=(ADAPTER/'adapter_model.safetensors').stat().st_mtime_ns,
        statistics_sha256=hashlib.sha256((MODEL/'mean_scale_stats.json').read_bytes()).hexdigest(),
        split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),test_objects=len(ids),
        protocol=dict(reference_symmetry=False,reference_arc=False,text_retrieval=False,sampler_shift=.5,
                      input_preprocessing='scene_crop_400_bilinear',part_index_grouping='base_name',preserve_command_order=True))
    print(json.dumps(experiment,indent=2),flush=True)
    if args.check_only:
        print(json.dumps(plans(category,OUTPUT),indent=2));return
    provenance=OUTPUT/category/'experiment.json'
    if provenance.exists() and json.loads(provenance.read_text())!=experiment:
        raise ValueError('Saved experiment differs; refusing to reuse predictions from different checkpoints/settings')
    provenance.parent.mkdir(parents=True,exist_ok=True)
    provenance.write_text(json.dumps(experiment,indent=2)+'\n')
    # Run the actual adapter -> geometry -> metric route before the full split.
    smoke=OUTPUT/'smoke'/category
    run(plans(category,smoke,1))
    report=json.loads((smoke/'trassembler'/category/'metrics.json').read_text())
    if report['overall']['successful_generations']!=1 or report['overall']['valid_cd_count']!=1:
        raise RuntimeError(f'One-object smoke failed; inspect {smoke} before spending time on the full split')
    run(plans(category,OUTPUT))
    print(f'COMPLETE shared model on isolated {category}: {OUTPUT/"trassembler"/category/"metrics.json"}',flush=True)


if __name__=='__main__':main()

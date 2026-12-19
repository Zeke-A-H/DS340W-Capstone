"""Evaluate pooled or scene-size specialist models on original isolated images.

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
    parser.add_argument('--object_count',type=int,choices=[1,2,3,4],help='Use this scene-size specialist; omit for the pooled model')
    args=parser.parse_args();category=args.category
    count=args.object_count
    model=MODEL if count is None else ROOT/'data/ckpts/trassembler/scene'/f'scenes_{count}'
    adapter=ADAPTER if count is None else ROOT/'data/ckpts/llamaft/scene'/f'{count}_objects/final'
    output=OUTPUT if count is None else ROOT/'data/output/baselines/specialists_on_original'/f'{count}_objects'
    config=OmegaConf.load(model/'.hydra/config.yaml')
    if config.dataset!='scenes' or config.category!='scene' or config.get('object_count')!=count:
        raise ValueError('Scene-trained checkpoint does not match the requested object-count condition')
    required=[model/'checkpoints/last.ckpt',model/'mean_scale_stats.json',adapter/'adapter_config.json',adapter/'adapter_model.safetensors']
    split=ROOT/f'data/splits/{category}_test_ids.txt'
    ids=split.read_text().splitlines()
    required += [ROOT/f'data/blender_renderings/{i}.png' for i in ids]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:raise FileNotFoundError(f'Missing inputs: {missing[:5]}')
    experiment=dict(training='shared_all_scenes' if count is None else 'scene_size_specialist',test_domain='original',category=category,
        adapter=str(adapter),geometry_checkpoint=str(model/'checkpoints/last.ckpt'),
        checkpoint_mtime_ns=(model/'checkpoints/last.ckpt').stat().st_mtime_ns,
        adapter_mtime_ns=(adapter/'adapter_model.safetensors').stat().st_mtime_ns,
        statistics_sha256=hashlib.sha256((model/'mean_scale_stats.json').read_bytes()).hexdigest(),
        split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),test_objects=len(ids),
        protocol=dict(reference_symmetry=False,reference_arc=False,text_retrieval=False,sampler_shift=.5,
                      input_preprocessing='scene_crop_400_bilinear',part_index_grouping='base_name',preserve_command_order=True))
    if count is not None:experiment['training_object_count']=count
    print(json.dumps(experiment,indent=2),flush=True)
    if args.check_only:
        print(json.dumps(plans(category,output,model=model,adapter=adapter),indent=2));return
    provenance=output/category/'experiment.json'
    if provenance.exists() and json.loads(provenance.read_text())!=experiment:
        raise ValueError('Saved experiment differs; refusing to reuse predictions from different checkpoints/settings')
    provenance.parent.mkdir(parents=True,exist_ok=True)
    provenance.write_text(json.dumps(experiment,indent=2)+'\n')
    # Run the actual adapter -> geometry -> metric route before the full split.
    smoke=output/'smoke'/category
    run(plans(category,smoke,1,model=model,adapter=adapter))
    report=json.loads((smoke/'trassembler'/category/'metrics.json').read_text())
    if report['overall']['successful_generations']!=1 or report['overall']['valid_cd_count']!=1:
        raise RuntimeError(f'One-object smoke failed; inspect {smoke} before spending time on the full split')
    run(plans(category,output,model=model,adapter=adapter))
    print(f'COMPLETE scene model (object_count={count}) on isolated {category}: {output/"trassembler"/category/"metrics.json"}',flush=True)


if __name__=='__main__':main()

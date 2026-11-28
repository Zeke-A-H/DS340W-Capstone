"""Export honest structure/geometry stage illustrations from saved scene outputs.

LlamaFT panels depict predicted discrete structure, not fabricated CAD dimensions.
No inference, training, or image synthesis is performed.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

import h5py
import numpy as np
from PIL import Image
import trimesh

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'data/.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COMMANDS={0:'L',1:'A',2:'R',3:'EOS',4:'SOL',5:'E'}


def structure(path):
    parts=[]
    with h5py.File(path) as data:
        for name in sorted(data):
            if name=='vec' or 'bbox' in name or not isinstance(data[name],h5py.Dataset):continue
            vector=data[name][:]
            codes=vector[:,0]
            if not np.allclose(codes,np.rint(codes)):raise ValueError(f'Invalid command codes: {path}')
            parts.append(dict(name=name,commands=[COMMANDS[int(c)] for c in codes]))
    if not parts:raise ValueError(f'No structure parts: {path}')
    return parts


def summary(parts):
    groups=Counter((re.sub(r'#\d+$','',p['name']),tuple(p['commands'])) for p in parts)
    lines=[]
    for (name,commands),count in groups.items():
        runs=[]
        for command in commands:
            if runs and runs[-1][0]==command:runs[-1][1]+=1
            else:runs.append([command,1])
        program=' → '.join(c+(f'×{n}' if n>1 else '') for c,n in runs)
        lines.append(f'{name}'+(f' ×{count}' if count>1 else '')+'\n  '+program)
    return lines


def structure_panel(ax,items):
    ax.axis('off')
    multi=len(items)>1
    for i,item in enumerate(items):
        column=i%2 if multi else 0;row=i//2 if multi else 0
        left=.02+column*.50;top=.95-row*.46
        lines=summary(item['parts'])
        header=f"{item['id']} · {item['category']}\n{len(item['parts'])} predicted parts"
        ax.text(left,top,header,va='top',fontsize=9 if multi else 11,weight='bold',color=item['color'],transform=ax.transAxes)
        text='\n'.join(lines)
        ax.text(left,top-(.10 if multi else .15),text,va='top',fontsize=7.5 if multi else 9.5,linespacing=1.35,transform=ax.transAxes)
    ax.text(.02,.015,'SOL: sketch start · L: line · A: arc · R: circle · E: extrude',fontsize=7,transform=ax.transAxes)


def bounds(meshes):
    vertices=np.concatenate([np.asarray(m.vertices)[:,[0,2,1]]*np.array([1,-1,1]) for m in meshes])
    center=(vertices.min(0)+vertices.max(0))/2
    radius=max(float(np.ptp(vertices,axis=0).max())*.55,1e-6)
    return center,radius


def render(ax,items,limits):
    for mesh,color in items:
        points=np.asarray(mesh.vertices)[:,[0,2,1]]*np.array([1,-1,1]);triangles=points[mesh.faces]
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
        light=np.array([-.3,-.5,.8]);light/=np.linalg.norm(light)
        shade=.45+.55*np.abs(normals@light)
        colors=np.tile(matplotlib.colors.to_rgba(color),(len(triangles),1));colors[:,:3]*=shade[:,None]
        ax.add_collection3d(Poly3DCollection(triangles,facecolors=colors,edgecolors=(0,0,0,.12),linewidth=.15))
    center,radius=limits
    ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
    ax.set_box_aspect((1,1,1));ax.set_proj_type('ortho');ax.view_init(elev=22,azim=-54.5);ax.axis('off')


def gallery(path,input_path,items,whole,isolated=False):
    figure=plt.figure(figsize=(20,6.4 if whole else 5.4))
    grid=figure.add_gridspec(1,4,width_ratios=[1,1.8 if whole else 1.3,1.25,1.25],left=.02,right=.99,bottom=.15,top=.88,wspace=.08)
    image_axis=figure.add_subplot(grid[0]);image_axis.imshow(Image.open(input_path));image_axis.axis('off')
    image_axis.set_title('Input isolated-object image' if isolated else 'Input scene' if whole else 'Input object crop',fontsize=12)
    structure_axis=figure.add_subplot(grid[1]);structure_panel(structure_axis,items)
    structure_axis.set_title('After LlamaFT: discrete structure',fontsize=12)
    limits=bounds([m for i in items for m in (i['pred'],i['gt'])])
    predicted=figure.add_subplot(grid[2],projection='3d');render(predicted,[(i['pred'],i['color']) for i in items],limits)
    predicted.set_title('After TrAssembler + assembly' if whole else 'After TrAssembler',fontsize=12)
    reference=figure.add_subplot(grid[3],projection='3d');render(reference,[(i['gt'],i['color']) for i in items],limits)
    reference.set_title('Reference object mesh' if isolated else 'Reference scene CAD' if whole else 'Reference object CAD',fontsize=12)
    figure.text(.02,.055,'LlamaFT predicts part names and command types; continuous dimensions are not predicted at that stage. '
                +('Its scene panel groups separate crop predictions; no joint scene program is inferred. ' if whole else '')
                +('Prediction/reference meshes are independently centered and scaled to unit radius for display; viewing angles and axis limits match. No scene placement is used.' if isolated else 'Prediction/reference meshes use identical viewing angles and axis limits. Colors identify object instances. Placement is annotated.'),fontsize=9,wrap=True)
    figure.savefig(path,dpi=180,facecolor='white');plt.close(figure)



def render_isolated(args):
    category=args.category
    base=ROOT/'data/output/baselines/shared_on_original'
    folder=base/'trassembler'/category
    path=folder/'metrics_per_object.jsonl'
    if not path.is_file():raise FileNotFoundError(f'{category} isolated-test metrics are not complete: {path}')
    rows=[r for r in map(json.loads,path.read_text().splitlines()) if r.get('occ') and r.get('cd') is not None]
    rows=sorted(rows,key=lambda r:(r['cd'],r['sample_id']))
    if not rows:raise ValueError('No valid objects with reference geometry')
    chosen=[('lowest_cd',rows[0]),('median_cd',rows[len(rows)//2]),('highest_cd',rows[-1])]
    args.output_dir=args.output_dir or ROOT/'data/output/examples/shared_isolated'/category
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest=[]
    def normalized(mesh):
        result=mesh.copy();center=result.centroid.copy();result.vertices-=center
        radius=float(np.linalg.norm(result.vertices,axis=1).max())
        if radius<=0 or not np.isfinite(radius):raise ValueError('Invalid display normalization')
        result.vertices/=radius
        return result,dict(center=center.tolist(),radius=radius)
    for label,row in chosen:
        sample=row['sample_id'];pred_path=folder/sample/'final.obj'
        gt_path=ROOT/'data/raw_annotated'/category/sample/'raw.obj'
        pred,pred_norm=normalized(trimesh.load(str(pred_path),force='mesh'))
        gt,gt_norm=normalized(trimesh.load(str(gt_path),force='mesh'))
        structure_path=base/'llamaft'/category/'test'/f'{sample}.h5'
        metadata=json.loads((folder/sample/'metadata.json').read_text())
        if metadata.get('training_category')!='scene' or metadata.get('dataset')!='original':
            raise ValueError('Expected the shared scene-trained checkpoint on isolated inputs')
        item=dict(id=sample,category=category,parts=structure(structure_path),color='#2677b8',pred=pred,gt=gt)
        input_path=ROOT/'data/blender_renderings'/f'{sample}.png'
        output=args.output_dir/f'{label}_{sample}_stages.png'
        gallery(output,input_path,[item],False,isolated=True)
        figure,ax=plt.subplots(figsize=(6,5));structure_panel(ax,[item]);figure.savefig(args.output_dir/f'{label}_{sample}_after_llama_structure.png',dpi=180,bbox_inches='tight');plt.close(figure)
        figure=plt.figure(figsize=(6,5));ax=figure.add_subplot(111,projection='3d');render(ax,[(pred,item['color'])],bounds([pred,gt]));figure.savefig(args.output_dir/f'{label}_{sample}_after_trassembler.png',dpi=180,bbox_inches='tight');plt.close(figure)
        manifest.append(dict(selection=label,sample_id=sample,category=category,metrics=row,
            input_image=str(input_path),structure_h5=str(structure_path),predicted_mesh=str(pred_path),reference_mesh=str(gt_path),
            predicted_display_normalization=pred_norm,reference_display_normalization=gt_norm,parts=item['parts'],figure=str(output),
            checkpoint=metadata['model_checkpoint']))
    (args.output_dir/'examples_manifest.json').write_text(json.dumps(dict(input_domain='original isolated images',training='shared all-scenes',
        selection='Lowest, upper-middle and highest CD among successful reconstructions with finite CD; export failures are excluded',
        display='Independent surface-centroid/unit-vertex-radius normalization for visualization; not an exact recomputation of sampled CD normalization',
        placement='none',evaluated_objects=len(rows),examples=manifest),indent=2)+'\n')
    print(f'Isolated shared-model examples saved to {args.output_dir}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene_id',default='49764')
    parser.add_argument('--input_domain',choices=['scenes','isolated'],default='scenes')
    parser.add_argument('--category',choices=['chair','table','storagefurniture'],default='chair')
    parser.add_argument('--prediction_mode',choices=['combined','original'],default='combined')
    parser.add_argument('--output_dir',type=Path)
    args=parser.parse_args()
    if args.input_domain=='isolated':
        if args.prediction_mode!='combined':parser.error('Isolated examples currently target the shared model')
        render_isolated(args)
        return
    args.output_dir=args.output_dir or ROOT/'data/output/examples'/('stage_comparison' if args.prediction_mode=='combined' else 'stage_comparison_original')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'data/output/scene_assemblies'/args.prediction_mode/'test'/args.scene_id
    scene=json.loads((folder/'scene.json').read_text())
    source_path=Path(scene['source_scene']);source=json.loads(source_path.read_text());refs={o['object_id']:o for o in source['objects']}
    annotation=json.loads((source_path.parent/'annotations.json').read_text())
    records={r['sample_id']:r for r in map(json.loads,(ROOT/'data/scene_dataset_v2/test_objects.jsonl').read_text().splitlines())}
    items=[];manifest=[]
    palette=plt.get_cmap('tab10')
    for index,obj in enumerate(scene['objects']):
        if obj['status']!='success':raise ValueError('Use a complete assembly for examples')
        object_id=obj['object_id'];ref=refs[object_id]
        h5=(ROOT/'data/output/llamaft_h5/scene/all_objects/test'/f'{object_id}.h5') if args.prediction_mode=='combined' else ROOT/'data/output/baselines/original_on_scenes/llamaft'/obj['category']/'test'/f'{object_id}.h5'
        gt_path=source_path.parent/Path(ref['cad']).with_name('cad.obj')
        gt=trimesh.load(str(gt_path),force='mesh');gt.apply_transform(np.asarray(ref['source_to_scene']))
        pred_path=folder/obj['placed_obj'];pred=trimesh.load(str(pred_path),force='mesh')
        item=dict(id=object_id,category=obj['category'],parts=structure(h5),color=matplotlib.colors.to_hex(palette(index)),pred=pred,gt=gt)
        items.append(item)
        crop=ROOT/'data/scene_dataset_v2'/records[object_id]['image']
        gallery(args.output_dir/f'{object_id}_stages.png',crop,[item],False)
        # Also export individual stage images for paper figure composition.
        figure,ax=plt.subplots(figsize=(6,5));structure_panel(ax,[item]);figure.savefig(args.output_dir/f'{object_id}_after_llama_structure.png',dpi=180,bbox_inches='tight');plt.close(figure)
        figure=plt.figure(figsize=(6,5));ax=figure.add_subplot(111,projection='3d');render(ax,[(pred,item['color'])],bounds([pred,gt]));figure.savefig(args.output_dir/f'{object_id}_after_trassembler.png',dpi=180,bbox_inches='tight');plt.close(figure)
        manifest.append(dict(object_id=object_id,category=obj['category'],input_crop=str(crop),structure_h5=str(h5),predicted_mesh=str(pred_path),reference_mesh=str(gt_path),source_to_scene=ref['source_to_scene'],parts=item['parts']))
    input_path=source_path.parent/annotation['image']
    gallery(args.output_dir/f'{args.scene_id}_whole_scene_stages.png',input_path,items,True)
    figure,ax=plt.subplots(figsize=(11,8));structure_panel(ax,items);figure.savefig(args.output_dir/f'{args.scene_id}_after_llama_structure.png',dpi=180,bbox_inches='tight');plt.close(figure)
    figure=plt.figure(figsize=(8,7));ax=figure.add_subplot(111,projection='3d');render(ax,[(i['pred'],i['color']) for i in items],bounds([m for i in items for m in (i['pred'],i['gt'])]));figure.savefig(args.output_dir/f'{args.scene_id}_after_trassembler_assembled.png',dpi=180,bbox_inches='tight');plt.close(figure)
    (args.output_dir/'examples_manifest.json').write_text(json.dumps(dict(scene_id=args.scene_id,prediction_mode=args.prediction_mode,placement='ground_truth',selection='Explicit scene ID, illustrative rather than representative ranking',
        llama_representation='Discrete per-object command/part diagrams; no geometry inferred or placeholder geometry rendered',objects=manifest),indent=2)+'\n')
    print(f'Examples saved to {args.output_dir}',flush=True)


if __name__=='__main__':main()

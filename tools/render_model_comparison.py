"""Compact reference-and-model comparison figures from saved predictions only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_stage_examples import ROOT,bounds,render,plt


def mesh_previews(groups):
    """Crop every CAD panel identically, keeping scale and camera comparable."""
    limits=bounds([mesh for items in groups for mesh,_ in items])
    images=[];boxes=[]
    for items in groups:
        figure=plt.figure(figsize=(5,5),dpi=150,facecolor='white')
        axis=figure.add_axes([0,0,1,1],projection='3d');render(axis,items,limits)
        figure.canvas.draw()
        pixels=np.asarray(figure.canvas.buffer_rgba())[:,:,:3].copy()
        ys,xs=np.where(np.any(pixels<245,axis=2))
        if not len(xs):raise ValueError('Empty mesh rendering')
        boxes.append((int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)))
        images.append(Image.fromarray(pixels));plt.close(figure)
    size=images[0].size;margin=18
    box=(max(0,min(b[0] for b in boxes)-margin),max(0,min(b[1] for b in boxes)-margin),
         min(size[0],max(b[2] for b in boxes)+margin),min(size[1],max(b[3] for b in boxes)+margin))
    return [image.crop(box) for image in images],box


def matrix(path,input_path,columns,reference,notes,focus_box=None):
    previews,crop=mesh_previews([reference]+[items for _,items in columns])
    count=len(columns)
    figure=plt.figure(figsize=(3.7*count,6.7),facecolor='white')
    grid=figure.add_gridspec(2,count*2,left=.025,right=.985,top=.94,bottom=.09,
                            height_ratios=[1,1.15],hspace=.22,wspace=.08)
    ax=figure.add_subplot(grid[0,:count])
    with Image.open(input_path) as original:
        image=original.convert('RGB')
        if focus_box is not None:image=image.crop(focus_box)
        ax.imshow(image)
    ax.axis('off');ax.set_title('Reference image',fontsize=13,pad=7)
    ax=figure.add_subplot(grid[0,count:]);ax.imshow(previews[0]);ax.axis('off');ax.set_title('Reference CAD',fontsize=13,pad=7)
    for col,(label,_) in enumerate(columns):
        ax=figure.add_subplot(grid[1,2*col:2*col+2]);ax.imshow(previews[col+1]);ax.axis('off')
        ax.set_title(label,fontsize=12,pad=7)
    import textwrap
    figure.text(.025,.035,'\n'.join(textwrap.wrap(notes,155 if count==3 else 105)),fontsize=8.5,va='center')
    figure.savefig(path,dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.06)
    plt.close(figure)
    return dict(mesh_render_crop_xyxy=crop,input_display_crop_xyxy=focus_box,
                mesh_cropping='Identical crop across reference and all models; no independent zoom or alignment')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene_id',default='49764')
    parser.add_argument('--object_id',default='49764_2')
    parser.add_argument('--output_dir',type=Path,default=ROOT/'data/output/comparisons_updated_2026-11-28/figures')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    dataset=ROOT/'data/scene_dataset_v2'
    records={r['sample_id']:r for r in map(json.loads,(dataset/'test_objects.jsonl').read_text().splitlines())}
    record=records[args.object_id]
    if str(record['scene_id'])!=args.scene_id:raise ValueError('Object must belong to selected scene')
    scene_folder=ROOT/'data/output/scene_assemblies/combined/test'/args.scene_id
    scene=json.loads((scene_folder/'scene.json').read_text());source_path=Path(scene['source_scene'])
    source=json.loads(source_path.read_text());refs={r['object_id']:r for r in source['objects']}
    count=scene['expected_objects'];category=record['category']
    paths=[('Original Model',ROOT/'data/output/baselines/original_on_scenes/trassembler'/category/'test'/args.object_id),
           ('Complete Scene Model',ROOT/'data/output/trassembler_h5/scene/all_objects/test'/args.object_id),
           (f'{count}-object specialist',ROOT/'data/output/trassembler_h5/scene'/f'{count}_objects/test'/args.object_id)]
    colors=plt.get_cmap('tab10');object_color='#2677b8';scales=[];columns=[];provenance=[]
    for label,folder in paths:
        metadata=json.loads((folder/'metadata.json').read_text())
        if metadata['sample_id']!=args.object_id or metadata['category']!=category:raise ValueError('Wrong matched object')
        scales.append(float(metadata['reference_source_to_normalized_scale']))
        mesh=trimesh.load(str(folder/'final.obj'),force='mesh')
        columns.append((label,[(mesh,object_color)]))
        provenance.append(dict(label=label,mesh=str(folder/'final.obj'),checkpoint=metadata['model_checkpoint']))
    if not np.allclose(scales,scales[0]):raise ValueError('Object normalizations differ; explicitly reconcile before rendering')
    target_path=source_path.parent/Path(refs[args.object_id]['cad']).with_name('cad.obj')
    gt=trimesh.load(str(target_path),force='mesh');gt.apply_scale(scales[0])
    crop=dataset/record['image'];object_output=args.output_dir/f'{args.object_id}_model_columns.png'
    object_display=matrix(object_output,crop,columns,[(gt,object_color)],
        'Bottom: reconstructed CAD meshes after TrAssembler. Same input, view and normalized coordinate frame across models; '
        'all mesh panels use a common display crop. Reference is the CAD-ified target; metric tables use raw meshes.')
    world_reference=[];scene_columns=[];scene_sources=[]
    for index,obj in enumerate(source['objects']):
        mesh=trimesh.load(str(source_path.parent/Path(obj['cad']).with_name('cad.obj')),force='mesh')
        mesh.apply_transform(np.asarray(obj['source_to_scene']));world_reference.append((mesh,colors(index)))
    for mode,label in [('original','Original Model'),('combined','Complete Scene Model')]:
        folder=ROOT/'data/output/scene_assemblies'/mode/'test'/args.scene_id
        assembly=json.loads((folder/'scene.json').read_text());by_id={o['object_id']:o for o in assembly['objects']}
        if set(by_id)!=set(refs) or assembly['placement']!='ground_truth':raise ValueError('Scene IDs or placement protocol differ')
        items=[(trimesh.load(str(folder/by_id[obj['object_id']]['placed_obj']),force='mesh'),colors(i)) for i,obj in enumerate(source['objects'])]
        scene_columns.append((label,items));scene_sources.append(dict(label=label,scene_metadata=str(folder/'scene.json')))
    # Assemble specialist mesh previews with the same annotated transforms.
    specialist_items=[];specialist_sources=[]
    for index,obj in enumerate(source['objects']):
        folder=ROOT/'data/output/trassembler_h5/scene'/f'{count}_objects/test'/obj['object_id']
        metadata=json.loads((folder/'metadata.json').read_text())
        for key,value in [('sample_id',obj['object_id']),('scene_id',args.scene_id),('reference_id',obj['reference_id']),('category',obj['category'])]:
            if str(metadata.get(key))!=str(value):raise ValueError(f'Specialist metadata mismatch: {key}')
        if metadata.get('status') not in ('success','skipped') or metadata.get('coordinate_system')!='normalized_object_local':
            raise ValueError('Specialist output is not a valid normalized object prediction')
        scale=float(metadata['reference_source_to_normalized_scale'])
        if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid specialist normalization')
        transform=np.asarray(obj['source_to_scene'],dtype=float)@np.diag([1/scale,1/scale,1/scale,1.])
        mesh_path=folder/'final.obj';mesh=trimesh.load(str(mesh_path),force='mesh')
        original_vertices=mesh.vertices.copy();mesh.apply_transform(transform)
        source_transform=np.asarray(obj['source_to_scene'],dtype=float)
        expected=(original_vertices/scale)@source_transform[:3,:3].T+source_transform[:3,3]
        if not np.allclose(mesh.vertices,expected):raise ValueError('Specialist scene transform check failed')
        specialist_items.append((mesh,colors(index)))
        specialist_sources.append(dict(object_id=obj['object_id'],mesh=str(mesh_path),checkpoint=metadata['model_checkpoint'],normalized_to_scene=transform.tolist()))
    scene_columns.append((f'{count}-object specialist',specialist_items))
    scene_sources.append(dict(label=f'{count}-object specialist',placement='ground_truth',objects=specialist_sources,
                              representation='Mesh assembly for visualization; no STEP export or new evaluation implied'))
    annotation=json.loads((source_path.parent/'annotations.json').read_text());input_path=source_path.parent/annotation['image']
    scene_output=args.output_dir/f'{args.scene_id}_scene_model_columns.png'
    mask_path=source_path.parent/annotation['instance_mask']
    focus_box=None
    if mask_path.is_file():
        with Image.open(mask_path) as stream:mask=np.asarray(stream)>0
        ys,xs=np.where(mask)
        if len(xs):
            margin=max(8,int(max(np.ptp(xs),np.ptp(ys))*.07))
            focus_box=[max(0,int(xs.min())-margin),max(0,int(ys.min())-margin),
                       min(mask.shape[1],int(xs.max())+margin+1),min(mask.shape[0],int(ys.max())+margin+1)]
    scene_display=matrix(scene_output,input_path,scene_columns,world_reference,
        'Bottom: reconstructed scene meshes after TrAssembler and annotated placement. '
        'Input scene is cropped for display only. All CAD panels share the same view, coordinate frame and display crop.',focus_box)
    manifest=dict(scene_id=args.scene_id,object_id=args.object_id,object_models=provenance,reference_object_cad=str(target_path),
        reference_scale=scales[0],input_crop=str(crop),scene_models=scene_sources,
        layout=dict(top=['Reference image','Reference CAD'],bottom=[label for label,_ in columns],scene_bottom=[label for label,_ in scene_columns],repeated_references=False),
        object_display=object_display,scene_display=scene_display,
        object_figure=str(object_output),scene_figure=str(scene_output),selection='Explicit example; not selected as best case or representative sample')
    (args.output_dir/'model_comparison_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Comparison figures saved to {args.output_dir}')


if __name__=='__main__':main()

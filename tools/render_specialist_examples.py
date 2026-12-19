"""Illustrate one held-out scene per specialist using saved object predictions."""
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_model_comparison import ROOT,mesh_previews,plt


def main():
    dataset=ROOT/'data/scene_dataset_v2'
    manifest=json.loads((dataset/'manifest.json').read_text())
    output=ROOT/'data/output/comparisons_updated_2026-11-28/figures'
    output.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(14,14),facecolor='white')
    grid=fig.add_gridspec(5,4,left=.07,right=.99,bottom=.08,top=.95,wspace=.08,hspace=.10)
    examples=[];palette=plt.get_cmap('tab10')
    for col,count in enumerate((1,2,3,4)):
        entry=min((r for r in manifest['scenes'] if r['split']=='test' and r['object_count']==count),key=lambda r:int(r['scene_id']))
        folder=dataset/entry['path'];source=json.loads((folder/'scene.json').read_text())
        annotation=json.loads((folder/'annotations.json').read_text())
        if len(source['objects'])!=count:raise ValueError('Wrong source object count')
        predicted=[];reference=[];provenance=[]
        for i,obj in enumerate(source['objects']):
            prediction=ROOT/'data/output/trassembler_h5/scene'/f'{count}_objects/test'/obj['object_id']
            meta=json.loads((prediction/'metadata.json').read_text())
            if meta.get('status') not in ('success','skipped'):raise ValueError('Missing specialist reconstruction')
            for key,value in [('sample_id',obj['object_id']),('scene_id',entry['scene_id']),('reference_id',obj['reference_id']),('category',obj['category'])]:
                if str(meta.get(key))!=str(value):raise ValueError(f'Wrong specialist prediction: {key}')
            if meta.get('coordinate_system')!='normalized_object_local':raise ValueError('Unexpected model coordinate system')
            scale=float(meta['reference_source_to_normalized_scale'])
            if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid normalization')
            source_transform=np.asarray(obj['source_to_scene'],dtype=float)
            transform=source_transform@np.diag([1/scale,1/scale,1/scale,1.])
            mesh=trimesh.load(str(prediction/'final.obj'),force='mesh');vertices=mesh.vertices.copy();mesh.apply_transform(transform)
            assert np.allclose(mesh.vertices,(vertices/scale)@source_transform[:3,:3].T+source_transform[:3,3])
            predicted.append((mesh,palette(i)))
            reference_path=folder/Path(obj['cad']).with_name('cad.obj')
            mesh=trimesh.load(str(reference_path),force='mesh');mesh.apply_transform(source_transform)
            reference.append((mesh,palette(i)))
            provenance.append(dict(object_id=obj['object_id'],predicted_mesh=str(prediction/'final.obj'),
                checkpoint=meta['model_checkpoint'],reference_mesh=str(reference_path),normalized_to_scene=transform.tolist()))
        model_groups=[];model_sources=[]
        expected={o['object_id'] for o in source['objects']}
        for mode,label in [('original','Original Model'),('combined','Complete Scene Model')]:
            assembly_folder=ROOT/'data/output/scene_assemblies'/mode/'test'/entry['scene_id']
            assembly=json.loads((assembly_folder/'scene.json').read_text())
            objects={o['object_id']:o for o in assembly['objects']}
            if set(objects)!=expected or assembly['status']!='complete' or assembly['placement']!='ground_truth':
                raise ValueError(f'Mismatched scene population or placement for {label}')
            items=[]
            for i,obj in enumerate(source['objects']):
                placed=assembly_folder/objects[obj['object_id']]['placed_obj']
                items.append((trimesh.load(str(placed),force='mesh'),palette(i)))
            model_groups.append(items)
            model_sources.append(dict(model=label,scene_metadata=str(assembly_folder/'scene.json'),
                                      object_ids=sorted(objects)))
        previews,mesh_crop=mesh_previews([*model_groups,predicted,reference])
        input_path=folder/annotation['image'];image=Image.open(input_path).convert('RGB');focus=None
        mask_path=folder/annotation['instance_mask']
        if mask_path.is_file():
            with Image.open(mask_path) as stream:mask=np.asarray(stream)>0
            ys,xs=np.where(mask)
            if len(xs):
                margin=max(8,int(max(np.ptp(xs),np.ptp(ys))*.07))
                focus=[max(0,int(xs.min())-margin),max(0,int(ys.min())-margin),min(image.width,int(xs.max())+margin+1),min(image.height,int(ys.max())+margin+1)]
                image=image.crop(focus)
        ax=fig.add_subplot(grid[0,col]);ax.imshow(image);ax.axis('off')
        ax.set_title(f'{count}-object scene\nScene {entry["scene_id"]}',fontsize=12,pad=9)
        for row,preview in enumerate(previews,1):
            ax=fig.add_subplot(grid[row,col]);ax.imshow(preview);ax.axis('off')
        examples.append(dict(object_count=count,scene_id=entry['scene_id'],input_image=str(input_path),
            input_display_crop=focus,common_mesh_display_crop=mesh_crop,objects=provenance,other_models=model_sources))
    row_labels=['Reference image','Original Model','Complete Scene Model','Scene-size specialist','Reference CAD']
    for row,label in enumerate(row_labels):
        position=grid[row,0].get_position(fig)
        fig.text(.018,(position.y0+position.y1)/2,label,rotation=90,va='center',ha='center',fontsize=11)
    note='First held-out scene by ID in each scene-size condition. Models use the same input crops within each column and annotated placement. All CAD panels in a column share a camera, coordinate frame and display crop; zoom differs across columns. Specialist row uses the matching 1–4-object checkpoint. These are illustrative scenes, not matched objects across object-count conditions. Input images are cropped for display only.'
    fig.text(.07,.030,'\n'.join(textwrap.wrap(note,165)),fontsize=8.5,va='center')
    path=output/'scene_specialists_examples.png'
    fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.06,facecolor='white');plt.close(fig)
    (output/'scene_specialists_examples_manifest.json').write_text(json.dumps(dict(selection='Lowest held-out scene ID per object-count condition; not selected by reconstruction score',
        placement='ground_truth',rows=row_labels,
        columns=['1-object scene','2-object scene','3-object scene','4-object scene'],examples=examples),indent=2)+'\n')
    print(f'Specialist examples saved to {path}')


if __name__=='__main__':main()

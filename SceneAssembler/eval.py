"""CPU evaluation of assembled scenes on a shared voxel grid.

Semantic labels are supplied object categories, not predictions from a detector.
Surface voxel metrics measure geometry and placement; they are not solid-volume IoU.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CATEGORIES={'chair':1,'table':2,'storagefurniture':3}


def voxel_keys(mesh,pitch,fill=False):
    """Rasterize triangle surfaces on the world-origin lattice, without solid filling."""
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid mesh')
    # Refuse pathological outliers before subdividing triangles.
    if np.max(np.ptp(mesh.vertices,axis=0))/pitch>512:
        raise ValueError('Mesh exceeds the bounded evaluation grid; inspect geometry')
    grid=mesh.voxelized(pitch=pitch)
    if fill:
        if not mesh.is_watertight:raise ValueError('Volume IoU requires a watertight mesh')
        if np.prod(grid.shape)>2_000_000:raise ValueError('Solid voxel grid exceeds memory bound')
        grid=grid.fill()
    return {tuple(v) for v in np.rint(grid.points/pitch).astype(np.int64)}


def paint(parts):
    """Keep all labels at touching/overlapping surface cells; never depend on order."""
    result={}
    for keys,label in parts:
        for key in keys:result.setdefault(key,set()).add(label)
    return result


def label_metrics(predicted,reference,labels):
    """Multi-label IoU and exact-label-set accuracy over union foreground cells."""
    cells=set(predicted)|set(reference)
    scores={}
    for label in labels:
        a={k for k,v in predicted.items() if label in v}
        b={k for k,v in reference.items() if label in v}
        if a or b:scores[str(label)]=len(a&b)/len(a|b)
    return dict(accuracy=sum(predicted.get(k,set())==reference.get(k,set()) for k in cells)/len(cells) if cells else None,
                miou=float(np.mean(list(scores.values()))) if scores else None,
                by_label_iou=scores,foreground_union_cells=len(cells))


def point_labels(path,pitch):
    """Optional authoritative category-scoped part IDs in the actual scene frame."""
    data=np.load(path,allow_pickle=False)
    maps=[]
    for prefix in ('pred','gt'):
        points=data[prefix+'_points'];labels=data[prefix+'_labels']
        if points.ndim!=2 or points.shape[1]!=3 or labels.shape!=(len(points),) or not len(points):
            raise ValueError('Part labels require nonempty Nx3 points and N labels')
        if not np.isfinite(points).all() or not np.issubdtype(labels.dtype,np.integer) or np.any(labels<=0):
            raise ValueError('Part points must be finite; labels must be positive integer IDs shared across prediction/reference')
        parts={}
        for key,label in zip(np.rint(points/pitch).astype(np.int64),labels):
            parts.setdefault(tuple(key),set()).add(int(label))
        maps.append(parts)
    return label_metrics(*maps,sorted({v for m in maps for values in m.values() for v in values}))


def evaluate_scene(folder,resolution=64,part_labels_dir=None):
    scene=json.loads((folder/'scene.json').read_text())
    source_path=Path(scene['source_scene']);source=json.loads(source_path.read_text())
    reference=trimesh.load(str(source_path.parent/'cad.obj'),force='mesh')
    diagonal=float(np.linalg.norm(np.ptp(reference.bounds,axis=0)))
    if not np.isfinite(diagonal) or diagonal<=0:raise ValueError('Invalid reference bounds')
    pitch=diagonal/resolution
    predictions={o['object_id']:o for o in scene['objects'] if o.get('status')=='success'}
    refs={o['object_id']:o for o in source['objects']}
    if set(predictions)-set(refs):raise ValueError('Prediction has unknown object IDs')
    predicted=[];ground=[];instances=[]
    for object_id,obj in refs.items():
        category=obj['category'];label=CATEGORIES[category]
        mesh=trimesh.load(str(source_path.parent/Path(obj['cad']).with_name('cad.obj')),force='mesh')
        mesh.apply_transform(np.asarray(obj['source_to_scene']))
        gt=voxel_keys(mesh,pitch);ground.append((gt,label))
        gt_mesh=mesh
        pred_mesh=None
        pred=set()
        if object_id in predictions:
            item=predictions[object_id]
            if item['category']!=category:raise ValueError('Category mismatch')
            pred_mesh=trimesh.load(str(folder/item['placed_obj']),force='mesh')
            pred=voxel_keys(pred_mesh,pitch)
        predicted.append((pred,label))
        volume_iou=None;volume_error=None
        try:
            gt_volume=voxel_keys(gt_mesh,pitch,fill=True)
            pred_volume=set() if pred_mesh is None else voxel_keys(pred_mesh,pitch,fill=True)
            volume_iou=len(gt_volume&pred_volume)/len(gt_volume|pred_volume)
        except ValueError as error:volume_error=str(error)
        instances.append(dict(volume_voxel_iou=volume_iou,volume_error=volume_error,object_id=object_id,category=category,predicted=object_id in predictions,
                              surface_voxel_iou=len(pred&gt)/len(pred|gt) if pred or gt else None))
    semantic=label_metrics(paint(predicted),paint(ground),CATEGORIES.values())
    parts=dict(status='unavailable',reason='Verified predicted and reference scene-frame part labels were not supplied',accuracy=None,miou=None)
    if part_labels_dir is not None:
        path=Path(part_labels_dir)/f"{scene['scene_id']}.npz"
        if path.is_file():parts=dict(status='measured',source=str(path.resolve()),**point_labels(path,pitch))
        else:parts['reason']=f'Missing {path}'
    result=dict(schema_version='img2cad.scene_surface_evaluation.v1',scene_id=scene['scene_id'],
        object_count=scene['expected_objects'],placement=scene['placement'],prediction_mode=scene['prediction_mode'],
        resolution=resolution,voxel_pitch=pitch,reference=str(source_path.resolve()),
        semantic_surface_accuracy=semantic['accuracy'],semantic_surface_miou=semantic['miou'],
        semantic_surface_iou_by_category={k:semantic['by_label_iou'].get(str(v)) for k,v in CATEGORIES.items()},
        mean_instance_surface_voxel_iou=float(np.mean([r['surface_voxel_iou'] for r in instances])),
        mean_instance_volume_voxel_iou=float(np.mean([r['volume_voxel_iou'] for r in instances if r['volume_voxel_iou'] is not None])) if any(r['volume_voxel_iou'] is not None for r in instances) else None,
        volume_scored_objects=sum(r['volume_voxel_iou'] is not None for r in instances),
        object_coverage=scene['object_coverage'],instances=instances,part_segmentation=parts,
        definitions=dict(grid='World-origin surface voxels, pitch = reference scene CAD bbox diagonal / resolution; no recentering/alignment or volume filling',
            accuracy='Exact category-label-set matches divided by union of predicted/reference foreground cells; missing/excess geometry counts as incorrect',
            miou='Mean per-category surface voxel IoU over categories present in prediction or reference',
            volume_iou='Filled voxel IoU for watertight predicted/reference meshes only; invalid volumes excluded with coverage and errors recorded',
            instance_iou='Corresponding supplied object IDs; missing instances score zero',
            categories='Supplied category labels, not independently recognized categories',
            part_segmentation='Optional positive, globally category-scoped part IDs on shared scene-frame point clouds; voxel protocol differs from paper PointNet2 protocol'))
    (folder/'scene_evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir',type=Path,default=ROOT/'data/output/scene_assemblies/combined/test')
    parser.add_argument('--resolution',type=int,default=64)
    parser.add_argument('--part_labels_dir',type=Path)
    args=parser.parse_args()
    if not 8<=args.resolution<=128:parser.error('Use resolution between 8 and 128')
    folders=sorted(p.parent for p in args.output_dir.glob('*/scene.json'))
    if not folders:raise FileNotFoundError(f'No assembled scenes in {args.output_dir}')
    results=[];errors=[]
    for folder in folders:
        try:
            result=evaluate_scene(folder,args.resolution,args.part_labels_dir);results.append(result)
            print(f"{folder.name}: semantic mIoU={result['semantic_surface_miou']:.4f}, instance IoU={result['mean_instance_surface_voxel_iou']:.4f}",flush=True)
        except Exception as error:
            errors.append(dict(scene_id=folder.name,error=str(error)));print(f'{folder.name}: ERROR {error}',flush=True)
    keys=('semantic_surface_accuracy','semantic_surface_miou','mean_instance_surface_voxel_iou','mean_instance_volume_voxel_iou')
    groups={}
    for count in (1,2,3,4,None):
        selected=[r for r in results if count is None or r['object_count']==count]
        groups['all' if count is None else str(count)]=dict(scenes=len(selected),volume_scored_objects=sum(r['volume_scored_objects'] for r in selected),reference_objects=sum(r['object_count'] for r in selected),**{k:float(np.mean([r[k] for r in selected if r[k] is not None])) if any(r[k] is not None for r in selected) else None for k in keys})
    summary=dict(resolution=args.resolution,expected_scenes=len(folders),evaluated_scenes=len(results),errors=errors,
                 by_object_count=groups,part_scored_scenes=sum(r['part_segmentation']['status']=='measured' for r in results),
                 aggregation='Unweighted mean of per-scene metrics; surface voxel protocol, separate from object-level paper metrics')
    (args.output_dir/'scene_evaluation_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if results:
        fields=['scene_id','object_count','placement','object_coverage','volume_scored_objects',*keys,'scene_part_accuracy','scene_part_miou','part_status']
        with (args.output_dir/'scene_evaluation.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for r in results:writer.writerow({**{k:r[k] for k in fields if k in r},'scene_part_accuracy':r['part_segmentation']['accuracy'],'scene_part_miou':r['part_segmentation']['miou'],'part_status':r['part_segmentation']['status']})
    print(f'Scored {len(results)}/{len(folders)} scenes; summary: {args.output_dir}/scene_evaluation_summary.json')
    if errors:raise SystemExit(1)


if __name__=='__main__':main()

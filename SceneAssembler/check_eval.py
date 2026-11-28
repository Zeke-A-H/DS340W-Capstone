"""Synthetic checks for the shared-frame surface overlap evaluator."""
from pathlib import Path
import json
import tempfile
import numpy as np
import trimesh
from eval import voxel_keys,paint,label_metrics,evaluate_scene,point_labels


def main():
    mesh=trimesh.creation.box();pitch=.1
    a=voxel_keys(mesh,pitch)
    result=label_metrics(paint([(a,1)]),paint([(a,1)]),[1,2,3])
    assert result['accuracy']==result['miou']==1
    moved=mesh.copy();moved.apply_translation([3,0,0]);b=voxel_keys(moved,pitch)
    result=label_metrics(paint([(b,1)]),paint([(a,1)]),[1])
    assert result['accuracy']==result['miou']==0
    assert label_metrics(paint([(a,2)]),paint([(a,1)]),[1,2])['miou']==0
    assert paint([(a,1),(a,2)])==paint([(a,2),(a,1)])
    with tempfile.TemporaryDirectory() as temporary:
        base=Path(temporary);source=base/'source';out=base/'out';source.mkdir();out.mkdir()
        mesh.export(source/'cad.obj');mesh.export(out/'placed.obj')
        obj=dict(object_id='one',category='chair',reference_id='1',cad='cad.h5',source_to_scene=np.eye(4).tolist())
        (source/'scene.json').write_text(json.dumps(dict(objects=[obj])))
        meta=dict(scene_id='scene',source_scene=str(source/'scene.json'),objects=[dict(obj,status='success',placed_obj='placed.obj')],expected_objects=1,object_coverage=1.,prediction_mode='synthetic',placement='ground_truth')
        (out/'scene.json').write_text(json.dumps(meta))
        result=evaluate_scene(out,32)
        assert result['semantic_surface_miou']==result['mean_instance_surface_voxel_iou']==result['mean_instance_volume_voxel_iou']==1
        assert result['part_segmentation']['status']=='unavailable'
        open_mesh=mesh.copy();open_mesh.update_faces(np.arange(len(open_mesh.faces)-1));open_mesh.export(out/'placed.obj')
        invalid=evaluate_scene(out,32)
        assert invalid['volume_scored_objects']==0 and invalid['mean_instance_volume_voxel_iou'] is None
        assert invalid['instances'][0]['volume_error']
        mesh.export(out/'placed.obj')
        meta['objects']=[];meta['object_coverage']=0
        (out/'scene.json').write_text(json.dumps(meta));result=evaluate_scene(out,32)
        assert result['semantic_surface_accuracy']==result['mean_instance_surface_voxel_iou']==result['mean_instance_volume_voxel_iou']==0
        np.savez(base/'parts.npz',pred_points=[[0.,0,0],[1,0,0]],gt_points=[[0.,0,0],[1,0,0]],pred_labels=np.array([1,2]),gt_labels=np.array([1,2]))
        assert point_labels(base/'parts.npz',.1)['miou']==1
        np.savez(base/'invalid.npz',pred_points=[[float('nan'),0,0]],gt_points=[[0.,0,0]],pred_labels=np.array([1]),gt_labels=np.array([1]))
        try:point_labels(base/'invalid.npz',.1)
        except ValueError:pass
        else:raise AssertionError('Invalid scene point labels accepted')
    print('PASS identity, disjoint geometry, wrong category, collision order, missing instance, part-label inputs and absent annotation handling')


if __name__=='__main__':main()

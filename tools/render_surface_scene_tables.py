"""Create additional scene comparison tables containing surface metrics and CD only."""
import argparse
import csv
import json
from pathlib import Path
from report_results import ROOT, figure_file, latex_file, csv_file, number, LAYOUT_CHECKS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir',type=Path,default=ROOT/'data/output/comparisons_updated_2026-11-28')
    args=parser.parse_args()
    for name in ('whole_scene_models_summary','whole_scene_results'):
        source=args.output_dir/f'{name}.csv'
        with source.open() as stream: records=list(csv.DictReader(stream))
        fields=[key for key in records[0] if key not in ('instance_volume_iou_pct','volume_scored_objects','reference_objects')]
        cleaned=[{key:record[key] for key in fields} for record in records]
        rows=[]
        for record in cleaned:
            label=record['condition']
            if 'model' in record:
                model='Original Model' if record['model']=='Original models' else record['model']
                label=model+' / '+label
            rows.append([label,record['scenes'],number(float(record['scene_cd'])),
                         *[f"{float(record[key]):.2f}" for key in ('semantic_surface_accuracy_pct','semantic_surface_miou_pct','instance_surface_iou_pct')]])
        headers=['Model / test scenes' if 'model' in fields else 'Test scenes','Scenes','Scene CD ↓','Semantic surface\nAcc (%) ↑','Semantic surface\nmIoU (%) ↑','Instance surface\nIoU (%) ↑']
        notes='Ground-truth placement; supplied categories and object IDs. Surface voxels use reference scene diagonal / 64. CD uses 4,096 surface points and reference-diagonal normalization. Semantic scores compare object categories, not object parts. Instance surface IoU matches object IDs. Scene means are equally weighted. Legacy shared metadata lacks recorded inference options; protocol equivalence remains unverified.'
        target=args.output_dir/f'{name}_surface_only'
        csv_file(target.with_suffix('.csv'),cleaned,fields)
        latex_file(target.with_suffix('.tex'),headers,rows,notes)
        figure_file(target.with_suffix('.png'),headers,rows,'',notes)
        print(target.with_suffix('.png'))
    (args.output_dir/'surface_only_layout_checks.json').write_text(json.dumps(LAYOUT_CHECKS,indent=2)+'\n')

if __name__=='__main__':main()

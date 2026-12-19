"""Report scene-size specialists on isolated tests, with measured baseline rows."""
import argparse
import json
from pathlib import Path
from report_results import ROOT, CATEGORIES, number, csv_file, latex_file, figure_file, LAYOUT_CHECKS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir',type=Path,default=ROOT/'data/output/comparisons_updated_2026-11-28')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    base=ROOT/'data/output/baselines'
    conditions=[('Original Model',base/'original_on_original'),
                ('Complete Scene Model',base/'shared_on_original')]
    conditions += [(f'{n}-object specialist',base/'specialists_on_original'/f'{n}_objects') for n in range(1,5)]
    records=[]; rows=[]; statuses=[]
    for label,root in conditions:
        row=[label]
        for category,_ in CATEGORIES:
            path=root/'trassembler'/category/'metrics.json'
            expected=len((ROOT/f'data/splits/{category}_test_ids.txt').read_text().splitlines())
            data=json.loads(path.read_text()) if path.exists() else {}
            metric=data.get('overall',{})
            complete=metric.get('total_samples')==expected and data.get('partseg_requested') is True
            status='measured' if complete else 'pending / incomplete'
            if not complete:metric={}
            record=dict(model=label,category=category,status=status,test_objects=expected,
                        generated=metric.get('successful_generations'),cd_objects=metric.get('valid_cd_count'),
                        cd=metric.get('mean_cd'),segmentation_objects=metric.get('partseg_sample_count'),
                        seg_acc_pct=None if metric.get('partseg_accuracy') is None else 100*metric['partseg_accuracy'],
                        seg_miou_pct=None if metric.get('partseg_instance_avg_iou') is None else 100*metric['partseg_instance_avg_iou'],
                        source=str(path))
            records.append(record)
            statuses.append(dict(model=label,category=category,status=status))
            row += [number(metric.get('mean_cd')),number(metric.get('partseg_accuracy'),True),number(metric.get('partseg_instance_avg_iou'),True)]
        rows.append(row)
    prefix=args.output_dir/'specialists_isolated_comparison'
    csv_file(prefix.with_suffix('.csv'),records,list(records[0]))
    headers=['Model / isolated tests']+['CD ↓','Seg Acc (%) ↑','Seg mIoU (%) ↑']*3
    notes='All rows use original isolated tests: 103 chairs, 332 tables, 31 cabinets. Missing results are unmeasured. CD and segmentation exclude unavailable references or failed outputs; see CSV for coverage. Specialist numbers identify training scene size, not test scene size.'
    figure_file(prefix.with_suffix('.png'),headers,rows,'',notes,groups=[(label,1+3*i,3+3*i) for i,(_,label) in enumerate(CATEGORIES)])
    latex_file(prefix.with_suffix('.tex'),headers,rows,notes+' Columns: Chair, Table, Cabinet, each CD / Seg Acc / Seg mIoU.')
    prefix.with_suffix('.json').write_text(json.dumps(dict(conditions=statuses,records=records,layout_checks=LAYOUT_CHECKS),indent=2)+'\n')
    for item in records:
        print(f"{item['model']} | {item['category']} | {item['status']} | CD={item['cd']} | Seg Acc={item['seg_acc_pct']} | Seg mIoU={item['seg_miou_pct']}")

if __name__=='__main__':main()

"""Export current measured results as CSV, LaTeX and paper-style PNG tables.

No model inference or metric recomputation. Missing measurements remain missing.
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=[('1_objects','1-object scenes'),('2_objects','2-object scenes'),
            ('3_objects','3-object scenes'),('4_objects','4-object scenes'),('all_objects','Complete Scene Model')]
CATEGORIES=[('chair','Chair'),('table','Table'),('storagefurniture','Cabinet / storage')]
LAYOUT_CHECKS=[]


def number(value, percent=False):
    return '—' if value is None else f'{value*100:.2f}' if percent else f'{value:.4f}'


def csv_file(path, rows, fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def latex_file(path,headers,rows,caption):
    def escape(value):
        return str(value).replace('—','--').replace('%',r'\%').replace('_',r'\_').replace('&',r'\&').replace('↑',r'$\uparrow$').replace('↓',r'$\downarrow$').replace('\n',' ')
    text=['% Requires booktabs and graphicx','\\begin{table}[ht]','\\centering',f'% {escape(caption)}',
          r'\resizebox{\linewidth}{!}{%', '\\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',
          ' & '.join(escape(h) for h in headers)+r' \\',r'\midrule']
    text+=[' & '.join(escape(v) for v in row)+r' \\' for row in rows]
    text += [r'\bottomrule',r'\end{tabular}%',r'}',r'\end{table}']
    path.write_text('\n'.join(text)+'\n')


def figure_file(path,headers,rows,title,notes,groups=None):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'data/.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':10})
    width=15 if len(headers)>=8 else 13 if len(headers)>=6 else 11
    height=2.6+.36*len(rows)
    fig,ax=plt.subplots(figsize=(width,height));ax.axis('off')
    first=.25 if len(headers)>8 else .23 if len(headers)==8 else .30
    widths=[first]+[(1-first)/(len(headers)-1)]*(len(headers)-1)
    table=ax.table(cellText=rows,colLabels=headers,colWidths=widths,cellLoc='center',bbox=[0,.24,1,.56])
    table.auto_set_font_size(False);table.set_fontsize(10)
    for (row,column),cell in table.get_celld().items():
        cell.set_facecolor('white');cell.visible_edges=''
        if row==0:
            cell.visible_edges='BT';cell.set_text_props(weight='bold')
            cell.set_height(cell.get_height()*1.45)
        if row==len(rows):cell.visible_edges='B'
        cell.set_linewidth(.7)
        if column==0:cell.set_text_props(ha='left')
    if groups:
        import numpy as np
        positions=np.cumsum([0]+widths)
        for label,start,end in groups:
            ax.text((positions[start]+positions[end+1])/2,.86,label,ha='center',transform=ax.transAxes,fontsize=12)
            ax.plot([positions[start]+.005,positions[end+1]-.005],[.835,.835],color='black',linewidth=.6,transform=ax.transAxes)
    ax.text(0,.13,'\n'.join(textwrap.wrap(notes,170 if len(headers)>8 else 125)),va='top',transform=ax.transAxes,fontsize=8.5)
    # Fit rendered text to each cell; fail instead of exporting overlapping labels.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for cell in table.get_celld().values():
        text=cell.get_text()
        for _ in range(24):
            box=cell.get_window_extent(renderer);extent=text.get_window_extent(renderer)
            if extent.width<=box.width*.90 and extent.height<=box.height*.90:break
            text.set_fontsize(text.get_fontsize()-.25)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
        else:raise ValueError(f'Table text cannot fit in {path}: {text.get_text()}')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    extents=[(key,cell.get_text().get_window_extent(renderer)) for key,cell in table.get_celld().items() if cell.get_text().get_text()]
    for i,(key,box) in enumerate(extents):
        for other,other_box in extents[i+1:]:
            if box.overlaps(other_box):raise ValueError(f'Overlapping table cells in {path}: {key}, {other}')
    decorations=[artist.get_window_extent(renderer) for artist in ax.texts if artist.get_text()]
    if any(a.overlaps(b) for _,a in extents for b in decorations):
        raise ValueError(f'Overlapping table/group/notes text in {path}')
    if any(a.overlaps(b) for i,a in enumerate(decorations) for b in decorations[i+1:]):
        raise ValueError(f'Overlapping group/notes text in {path}')
    LAYOUT_CHECKS.append(dict(file=str(path),checked_text_cells=len(extents),overlaps=0,
                              minimum_font_size=min(c.get_text().get_fontsize() for c in table.get_celld().values())))
    fig.savefig(path,dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir',type=Path,default=ROOT/'data/output/comparisons')
    args=parser.parse_args();output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
    records=[];size_rows=[];category_table=[];sources=[];status=[]
    for group,label in CONDITIONS:
        path=ROOT/'data/output/trassembler_h5/scene'/group/'test/metrics.json'
        if not path.is_file():
            status.append(dict(condition=label,status='missing metrics',path=str(path)));continue
        report=json.loads(path.read_text());sources.append(str(path));metrics=report['overall']
        size_rows.append(dict(condition=label,test_objects=metrics['total_samples'],cd=metrics.get('mean_cd'),
                              seg_accuracy_pct=None if metrics.get('partseg_accuracy') is None else metrics['partseg_accuracy']*100,
                              seg_miou_pct=None if metrics.get('partseg_instance_avg_iou') is None else metrics['partseg_instance_avg_iou']*100,
                              segmentation_objects=metrics.get('partseg_sample_count',0),
                              generation_success_pct=metrics['mean_occ']*100))
        row=[label]
        for category,display in CATEGORIES:
            entry=report.get('by_category',{}).get(category,{})
            record=dict(condition=label,category=category,test_objects=entry.get('total_samples',0),
                        cd=entry.get('mean_cd'),cd_objects=entry.get('valid_cd_count',0),
                        seg_accuracy_pct=None if entry.get('partseg_accuracy') is None else entry['partseg_accuracy']*100,
                        seg_miou_pct=None if entry.get('partseg_instance_avg_iou') is None else entry['partseg_instance_avg_iou']*100,
                        segmentation_objects=entry.get('partseg_sample_count',0),source=str(path))
            records.append(record)
            row += [number(entry.get('mean_cd')),number(entry.get('partseg_accuracy'),True),number(entry.get('partseg_instance_avg_iou'),True)]
        category_table.append(row)
    # Isolated-test results use a different image domain from scene crops.
    isolated_category_row=['Original isolated tests']
    for category,_ in CATEGORIES:
        path=ROOT/'data/output/baselines/original_on_original/trassembler'/category/'metrics.json'
        metric=json.loads(path.read_text()).get('overall',{}) if path.is_file() else {}
        status.append(dict(condition=f'Original isolated {category}',status='measured' if metric else 'pending metrics',path=str(path)))
        isolated_category_row += [number(metric.get('mean_cd')),number(metric.get('partseg_accuracy'),True),number(metric.get('partseg_instance_avg_iou'),True)]
    placement={}
    for family in ('llamaft','trassembler'):
        checkpoint=ROOT/f'data/ckpts/{family}_placement'
        prediction=ROOT/f'data/output/{family}_placement'
        placement[family]=dict(checkpoints_found=checkpoint.exists() and any(checkpoint.rglob('*.safetensors' if family=='llamaft' else '*.ckpt')),
                               prediction_manifests_found=prediction.exists() and any(prediction.rglob('predictions.jsonl')))
    csv_file(output/'category_by_scene_condition.csv',records,list(records[0]))
    category_headers=['Training/test condition']+[name for _,display in CATEGORIES for name in (display+' CD ↓',display+' Seg Acc (%) ↑',display+' Seg mIoU (%) ↑')]
    missing=isolated_category_row
    latex_file(output/'category_by_scene_condition.tex',category_headers,[missing]+category_table,'Object reconstruction on scene-derived crops, grouped by furniture category. Different rows use different held-out subsets.')
    figure_file(output/'category_by_scene_condition.png',['Training/test condition']+['CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑']*3,
                [missing]+category_table,'Current object reconstruction results by furniture category',
                'Original isolated tests use a separate image domain and test population. Scene rows use their matching scene-size training/test conditions, not a common-test ranking. Dashes indicate pending or unavailable measurements. Segmentation uses available annotations only; see CSV for coverage. Cabinet / storage is the code category storagefurniture. Values are measured project results, not values copied from the reference paper.',
                [(display,1+i*3,3+i*3) for i,(_,display) in enumerate(CATEGORIES)])
    csv_file(output/'scene_size_comparison.csv',size_rows,list(size_rows[0]))
    size_headers=['Training/test condition','Objects','CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑','Seg.\ncoverage','CAD success\n(%)']
    size_table=[[r['condition'],r['test_objects'],number(r['cd']),number(r['seg_accuracy_pct']/100 if r['seg_accuracy_pct'] is not None else None,True),number(r['seg_miou_pct']/100 if r['seg_miou_pct'] is not None else None,True),f"{r['segmentation_objects']}/{r['test_objects']}",f"{r['generation_success_pct']:.1f}"] for r in size_rows]
    latex_file(output/'scene_size_comparison.tex',size_headers,size_table,'Object-level metrics by scene-size condition. Matched tests differ between rows.')
    figure_file(output/'scene_size_comparison.png',size_headers,size_table,'Current object reconstruction results by scene-size condition',
                'These are per-object metrics. Specialized models use their matching test size; the combined model uses all 50 test crops. Test subsets and category composition differ. Missing segmentation annotations are excluded, not counted as zero. CAD export success does not establish accurate geometry.')
    scene_rows=[]
    scene_root=ROOT/'data/output/scene_assemblies/combined/test'
    for path in scene_root.glob('*/metrics.json'):
        scene=json.loads((path.parent/'scene.json').read_text());metric=json.loads(path.read_text())
        scene_rows.append(dict(scene_id=scene['scene_id'],object_count=scene['expected_objects'],status=scene['status'],object_coverage=scene['object_coverage'],scene_cd=metric.get('scene_cd_gt_diagonal'),placement=scene['placement']))
    if scene_rows:
        csv_file(output/'whole_scene_per_scene.csv',scene_rows,list(scene_rows[0]))
        summary=[]
        for count in (1,2,3,4,None):
            selected=[r for r in scene_rows if count is None or r['object_count']==count]
            if not selected:continue
            values=[r['scene_cd'] for r in selected if r['scene_cd'] is not None]
            summary.append(dict(condition='All scenes' if count is None else f'{count}-object scenes',scenes=len(selected),complete=sum(r['status']=='complete' for r in selected),object_coverage_pct=100*sum(r['object_coverage'] for r in selected)/len(selected),mean_scene_cd=sum(values)/len(values) if values else None,placement='ground_truth'))
        csv_file(output/'whole_scene_comparison.csv',summary,list(summary[0]))
        headers=['Scene group','Scenes','Complete','Object coverage\n(%)','Scene CD ↓','Placement']
        rows=[[r['condition'],r['scenes'],r['complete'],f"{r['object_coverage_pct']:.1f}",number(r['mean_scene_cd']),'Annotated'] for r in summary]
        latex_file(output/'whole_scene_comparison.tex',headers,rows,'Whole-scene CAD with annotated placement. Scene CD is a separate metric from object CD.')
        figure_file(output/'whole_scene_comparison.png',headers,rows,'Whole-scene assembly results — combined geometry model',
                    'Scene CD uses the shared scene frame divided by the reference scene bounding-box diagonal. It is not comparable numerically to independently normalized object CD. Lower multi-object scores alone do not demonstrate better reconstruction. Placement is annotated, not learned.')
    # A controlled comparison: specialist routing and shared model on the same 50 crops.
    metric_root=ROOT/'data/output/trassembler_h5/scene'
    def read_rows(group):
        path=metric_root/group/'test/metrics_per_object.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    shared=read_rows('all_objects')
    specialists=[row for group,_ in CONDITIONS if group!='all_objects' for row in read_rows(group)]
    assert len({r['sample_id'] for r in shared})==len(shared), 'Duplicate shared-model samples'
    assert len({r['sample_id'] for r in specialists})==len(specialists), 'Duplicate specialist samples'
    assert {r['sample_id'] for r in shared}=={r['sample_id'] for r in specialists}, 'Cannot compare policies on different test IDs'
    assert {r['sample_id'] for r in shared if r.get('partseg_accuracy') is not None} == {r['sample_id'] for r in specialists if r.get('partseg_accuracy') is not None}, 'Segmentation policies have different scored subsets; do not present this as a matched comparison'
    baseline_root=ROOT/'data/output/baselines'
    shared_isolated_records=[];shared_isolated_table=['Complete Scene Model / isolated tests']
    for category,_ in CATEGORIES:
        path=baseline_root/'shared_on_original/trassembler'/category/'metrics.json'
        report=json.loads(path.read_text()) if path.is_file() else {}
        metric=report.get('overall',{})
        shared_isolated_records.append(dict(training='shared_all_scenes',test_domain='original',category=category,
            status='measured' if report else 'pending',test_objects=metric.get('total_samples'),cd_objects=metric.get('valid_cd_count'),
            cd=metric.get('mean_cd'),seg_accuracy_pct=None if metric.get('partseg_accuracy') is None else 100*metric['partseg_accuracy'],
            seg_miou_pct=None if metric.get('partseg_instance_avg_iou') is None else 100*metric['partseg_instance_avg_iou'],
            segmentation_objects=metric.get('partseg_sample_count'),source=str(path)))
        shared_isolated_table += [number(metric.get('mean_cd')),number(metric.get('partseg_accuracy'),True),number(metric.get('partseg_instance_avg_iou'),True)]
    controlled=[];controlled_table=[]
    for label,items in [('Scene-size specialists',specialists),('Complete Scene Model',shared)]:
        row=[label]
        for category,display in CATEGORIES:
            selected=[r for r in items if r['category']==category]
            cd=[r['cd'] for r in selected if r.get('cd') is not None]
            seg=[r for r in selected if r.get('partseg_accuracy') is not None]
            record=dict(policy=label,category=category,test_objects=len(selected),cd_objects=len(cd),
                        cd=sum(cd)/len(cd) if cd else None,
                        segmentation_objects=len(seg),
                        seg_accuracy_pct=100*sum(r['partseg_accuracy'] for r in seg)/len(seg) if seg else None,
                        seg_miou_pct=100*sum(r['partseg_instance_avg_iou'] for r in seg)/len(seg) if seg else None)
            controlled.append(record)
            row += [number(record['cd']),number(record['seg_accuracy_pct']/100 if seg else None,True),number(record['seg_miou_pct']/100 if seg else None,True)]
        controlled_table.append(row)
    category_records=controlled+[dict(policy='Complete Scene Model / isolated tests',category=r['category'],test_objects=r['test_objects'],
        cd_objects=r['cd_objects'],cd=r['cd'],segmentation_objects=r['segmentation_objects'],
        seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct']) for r in shared_isolated_records]
    category_display=controlled_table+[shared_isolated_table]
    csv_file(output/'category_comparison.csv',category_records,list(category_records[0]))
    latex_file(output/'category_comparison.tex',category_headers,category_display,
               'Shared versus specialist routing on the same held-out scene crops, followed by the shared model on the separate original isolated test set. Segmentation uses available annotations only.')
    figure_file(output/'category_comparison.png',['Reconstruction policy']+['CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑']*3,
                category_display,'Scene-crop reconstruction: shared model versus scene-size specialists',
                'Specialist and shared scene-crop rows use the same 50 crops; the shared isolated row uses a separate original test population. Pending isolated categories are shown as dashes. Specialists are routed using the supplied source-scene object count. Segmentation uses only annotated objects; coverage is in CSV. The isolated row uses original single-object images and must be interpreted separately from the scene-crop rows. Cabinet / storage denotes storagefurniture. No published benchmark values are copied.',
                [(display,1+i*3,3+i*3) for i,(_,display) in enumerate(CATEGORIES)])
    matched=[];matched_table=[]
    for group,label in CONDITIONS:
        if group=='all_objects':continue
        count=int(group.split('_')[0])
        a=[r for r in specialists if r['object_count']==count]
        b=[r for r in shared if r['object_count']==count]
        assert {r['sample_id'] for r in a}=={r['sample_id'] for r in b}
        item=dict(test_scene_size=count,test_objects=len(a))
        for prefix,items in [('specialist',a),('shared',b)]:
            cd=[r['cd'] for r in items if r.get('cd') is not None]
            seg=[r for r in items if r.get('partseg_accuracy') is not None]
            item.update({prefix+'_cd':sum(cd)/len(cd) if cd else None,
                         prefix+'_seg_acc_pct':100*sum(r['partseg_accuracy'] for r in seg)/len(seg) if seg else None,
                         prefix+'_seg_miou_pct':100*sum(r['partseg_instance_avg_iou'] for r in seg)/len(seg) if seg else None,
                         prefix+'_seg_objects':len(seg)})
        matched.append(item)
        matched_table.append([f'{count}-object scenes',len(a),number(item['specialist_cd']),
                              number(item['specialist_seg_acc_pct']/100 if item['specialist_seg_acc_pct'] is not None else None,True),number(item['specialist_seg_miou_pct']/100 if item['specialist_seg_miou_pct'] is not None else None,True),
                              number(item['shared_cd']),number(item['shared_seg_acc_pct']/100 if item['shared_seg_acc_pct'] is not None else None,True),number(item['shared_seg_miou_pct']/100 if item['shared_seg_miou_pct'] is not None else None,True),
                              f"{item['specialist_seg_objects']}/{len(a)} | {item['shared_seg_objects']}/{len(b)}"])
    csv_file(output/'matched_test_comparison.csv',matched,list(matched[0]))
    matched_headers=['Test subset','Objects','CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑','CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑','Seg.\ncoverage']
    latex_file(output/'matched_test_comparison.tex',['Test subset','Objects','Specialist CD','Specialist Acc (%)','Specialist mIoU (%)','Shared CD','Shared Acc (%)','Shared mIoU (%)','Coverage'],matched_table,
               'Specialist versus shared model on identical held-out objects within each scene-size group.')
    figure_file(output/'matched_test_comparison.png',matched_headers,matched_table,
                'Controlled comparison within each held-out scene-size group',
                'Within each row, both policies evaluate the same test objects. Different rows contain different objects/categories. Coverage is shown specialist | shared. Lower CD and higher segmentation scores are better; these are per-object metrics, not full-scene placement metrics.',
                [('Scene-size specialist',2,4),('Complete Scene Model',5,7)])
    # Original-trained baseline: same scene inputs, with missing runs left explicit.
    baseline_root=ROOT/'data/output/baselines'
    baseline_rows=[];baseline_table=[];matches=[]
    for domain,label in [('scenes','Original models / scene crops'),('original','Original models / isolated tests'),('original_readme','Original models / README tests')]:
        if domain=='original_readme' and not any((baseline_root/'readme_original/trassembler').glob('*/metrics.json')):
            continue
        row=[label]
        for category,display in CATEGORIES:
            folder=baseline_root/('readme_original' if domain=='original_readme' else f'original_on_{domain}')/'trassembler'/category
            if domain=='scenes':folder=folder/'test'
            path=folder/'metrics.json'
            report=json.loads(path.read_text()) if path.is_file() else {}
            metric=report.get('overall',{})
            baseline_rows.append(dict(training='original',test_domain=domain,category=category,
                status='measured' if report else 'pending',test_objects=metric.get('total_samples'),cd_objects=metric.get('valid_cd_count'),
                cd=metric.get('mean_cd'),seg_accuracy_pct=None if metric.get('partseg_accuracy') is None else 100*metric['partseg_accuracy'],
                seg_miou_pct=None if metric.get('partseg_instance_avg_iou') is None else 100*metric['partseg_instance_avg_iou'],
                segmentation_objects=metric.get('partseg_sample_count'),source=str(path)))
            row += [number(metric.get('mean_cd')),number(metric.get('partseg_accuracy'),True),number(metric.get('partseg_instance_avg_iou'),True)]
            per_object=folder/'metrics_per_object.jsonl'
            indexed={r['sample_id']:r for r in (json.loads(line) for line in per_object.read_text().splitlines() if line.strip())} if per_object.is_file() else {}
            selected=[r for r in shared if r['category']==category]
            if domain=='scenes' and indexed:
                assert set(indexed)=={r['sample_id'] for r in selected}, 'Original/scene baseline has different test IDs'
            for item in selected:
                key=item['sample_id'] if domain=='scenes' else str(item['reference_id'])
                baseline=indexed.get(key,{})
                matches.append(dict(scene_sample_id=item['sample_id'],scene_id=item['scene_id'],reference_id=item['reference_id'],
                    category=category,object_count=item['object_count'],baseline_test_domain=domain,
                    baseline_sample_id=key,shared_scene_cd=item.get('cd'),original_model_cd=baseline.get('cd'),
                    shared_seg_accuracy=item.get('partseg_accuracy'),original_seg_accuracy=baseline.get('partseg_accuracy'),
                    shared_seg_miou=item.get('partseg_instance_avg_iou'),original_seg_miou=baseline.get('partseg_instance_avg_iou')))
        baseline_table.append(row)
    shared_table=next(r for r in controlled_table if r[0]=='Complete Scene Model')
    headers=['Training / test domain']+['CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑']*3
    comparison_rows=baseline_rows+[dict(training='scenes_shared',test_domain='scenes',category=r['category'],
        status='measured',test_objects=r['test_objects'],cd_objects=r['cd_objects'],cd=r['cd'],seg_accuracy_pct=r['seg_accuracy_pct'],
        seg_miou_pct=r['seg_miou_pct'],segmentation_objects=r['segmentation_objects'],
        source=str(metric_root/'all_objects/test/metrics.json')) for r in controlled if r['policy']=='Complete Scene Model']
    comparison_rows += shared_isolated_records
    csv_file(output/'original_model_comparison.csv',comparison_rows,list(baseline_rows[0]))
    csv_file(output/'comparison_matches.csv',matches,list(matches[0]))
    latex_file(output/'original_model_comparison.tex',category_headers,baseline_table+[shared_table,shared_isolated_table],
        'Original-trained models and scene-trained model. Original models on scene crops use the same test IDs; isolated tests are a separate domain.')
    figure_file(output/'original_model_comparison.png',headers,baseline_table+[shared_table,shared_isolated_table],
        'Original-trained versus scene-trained reconstruction',
        'Dashes mean inference/evaluation has not been run. Compare scene-crop rows on identical images; isolated tests use a separate image domain and test population. Existing scene outputs lack inference protocol metadata, so final protocol equivalence still needs verification. Coverage and raw sample matching are in CSV.',
        [(display,1+i*3,3+i*3) for i,(_,display) in enumerate(CATEGORIES)])
    assembly_comparison=[]
    for mode in ('combined','original','specialized'):
        for path in sorted((ROOT/'data/output/scene_assemblies'/mode/'test').glob('*/metrics.json')):
            scene=json.loads((path.parent/'scene.json').read_text());metric=json.loads(path.read_text())
            assembly_comparison.append(dict(model=mode,scene_id=scene['scene_id'],object_count=scene['expected_objects'],
                status=scene['status'],scene_cd=metric.get('scene_cd_gt_diagonal'),placement=scene['placement']))
    if assembly_comparison:
        csv_file(output/'whole_scene_model_comparison.csv',assembly_comparison,list(assembly_comparison[0]))
    # Historical temporary_paper filenames now contain measured project results only.
    paper_records=[dict(policy=r['policy'],category=r['category'],cd=r['cd'],
        seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct'],
        source='Measured project metrics',test_domain='Project scene crops; segmentation on annotated subset') for r in controlled]
    measured_scene_baselines=[r for r in baseline_rows if r['test_domain']=='scenes' and r['status']=='measured']
    original_scene_row=baseline_table[0] if len(measured_scene_baselines)==len(CATEGORIES) else None
    measured_paper_records=[dict(policy='Original models / scene crops',category=r['category'],cd=r['cd'],
        seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct'],source=r['source'],
        test_domain='Measured original category checkpoints on the same project scene crops') for r in measured_scene_baselines]
    paper_records += measured_paper_records
    measured_isolated=[r for r in baseline_rows if r['test_domain']=='original' and r['status']=='measured']
    isolated_row=baseline_table[1] if len(measured_isolated)==len(CATEGORIES) else None
    isolated_records=[dict(policy='Original models / isolated tests',category=r['category'],cd=r['cd'],
        seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct'],source=r['source'],
        test_domain='Measured original test images; direct sampling without symmetry guidance or text retrieval') for r in measured_isolated]
    if isolated_row:paper_records += isolated_records
    shared_isolated_row=shared_isolated_table if any(r['status']=='measured' for r in shared_isolated_records) else None
    shared_original_records=[dict(policy='Complete Scene Model / isolated tests',status=r['status'],category=r['category'],cd=r['cd'],
        seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct'],source=r['source'],
        test_domain='Pooled scene-trained checkpoints on original isolated test images') for r in shared_isolated_records]
    if shared_isolated_row:paper_records += shared_original_records
    policy_order=[r[0] for r in ([isolated_row] if isolated_row else [])+([original_scene_row] if original_scene_row else [])+controlled_table+([shared_isolated_row] if shared_isolated_row else [])]
    paper_records.sort(key=lambda r:policy_order.index(r['policy']))
    for record in paper_records:record.setdefault('status','measured')
    csv_file(output/'temporary_paper_comparison.csv',paper_records,list(paper_records[0]))
    temporary_rows=([isolated_row] if isolated_row else [])+([original_scene_row] if original_scene_row else [])+controlled_table+([shared_isolated_row] if shared_isolated_row else [])
    latex_file(output/'temporary_paper_comparison.tex',category_headers,temporary_rows,
        'Measured project results only: original checkpoints on isolated test images and scene crops, compared with scene-trained models. Image domains and coverage differ.')
    figure_file(output/'temporary_paper_comparison.png',['Method / source']+['CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑']*3,
        temporary_rows,'Measured comparison: pooled scene-size specialists',
        'All values are measured project results. Original models / isolated tests uses 466 original single-object test images; Original models / scene crops uses 50 crops from 20 generated scenes. Scene-trained models use those same 50 crops. Crops preserve surrounding objects and occluders and use annotated boxes/categories. Image domains, test populations and annotation coverage differ. Original-model reruns disable symmetry guidance and text retrieval. Whole-scene overlap is evaluated separately. Dashes denote pending/unavailable metrics; CSV status identifies unfinished runs.',
        [(display,1+i*3,3+i*3) for i,(_,display) in enumerate(CATEGORIES)])
    # Separate scene-size rows retain their own test subsets and coverage.
    type_rows=([isolated_row] if isolated_row else [])+([original_scene_row] if original_scene_row else [])+[[('Complete Scene Model' if row[0]=='All scene sizes' else row[0]),*row[1:]] for row in category_table]+([shared_isolated_row] if shared_isolated_row else [])
    if shared_isolated_row:
        crop_index=next(i for i,row in enumerate(type_rows) if row[0]=='Complete Scene Model')
        isolated_index=next(i for i,row in enumerate(type_rows) if row[0]=='Complete Scene Model / isolated tests')
        type_rows[crop_index],type_rows[isolated_index]=type_rows[isolated_index],type_rows[crop_index]
    type_records=[]
    type_records += [dict(policy='Complete Scene Model' if r['condition']=='All scene sizes' else r['condition'],
        category=r['category'],cd=r['cd'],seg_accuracy_pct=r['seg_accuracy_pct'],seg_miou_pct=r['seg_miou_pct'],
        source=r['source'],test_domain='Project scene crops; matching scene-size test subset',
        test_objects=r['test_objects'],segmentation_objects=r['segmentation_objects']) for r in records]
    type_records += [dict(r,test_objects=next(b['test_objects'] for b in measured_scene_baselines if b['category']==r['category']),segmentation_objects=next(b['segmentation_objects'] for b in measured_scene_baselines if b['category']==r['category'])) for r in measured_paper_records]
    if isolated_row:type_records += [dict(r,test_objects=next(b['test_objects'] for b in measured_isolated if b['category']==r['category']),segmentation_objects=next(b['segmentation_objects'] for b in measured_isolated if b['category']==r['category'])) for r in isolated_records]
    if shared_isolated_row:type_records += [dict(r,test_objects=next(b['test_objects'] for b in shared_isolated_records if b['category']==r['category']),segmentation_objects=next(b['segmentation_objects'] for b in shared_isolated_records if b['category']==r['category'])) for r in shared_original_records]
    type_order=[r[0] for r in type_rows]
    type_records.sort(key=lambda r:type_order.index(r['policy']))
    for record in type_records:record.setdefault('status','measured')
    csv_file(output/'temporary_paper_by_scene_type.csv',type_records,list(type_records[0]))
    latex_file(output/'temporary_paper_by_scene_type.tex',category_headers,type_rows,
        'Measured project comparison by scene size. Each specialist row uses its matching held-out scene size; the shared model pools all sizes. Original isolated tests use a separate image domain and population.')
    figure_file(output/'temporary_paper_by_scene_type.png',['Method / scene type']+['CD ↓','Seg Acc\n(%) ↑','Seg mIoU\n(%) ↑']*3,
        type_rows,'Measured comparison: individual scene sizes',
        'Measured project results only. Isolated tests are original single-object images; scene crops are annotated object boxes cut from generated scene images, retaining context and occlusion. Each 1–4-object row uses a scene-size specialist on its matching test crops; the shared model pools all sizes. Scene-size test objects and category composition differ. Dashes indicate no test examples (2-object scenes contain no cabinets). CSV reports annotation coverage. Original reruns disable symmetry guidance and text retrieval. Dashes in shared isolated tests indicate pending/unavailable metrics; CSV status records completion.',
        [(display,1+i*3,3+i*3) for i,(_,display) in enumerate(CATEGORIES)])
    (output/'temporary_paper_provenance.json').write_text(json.dumps(dict(
        published_values_included=False,source='Measured project inference/evaluation outputs only',
        historical_filenames=True,warning='Isolated tests and scene crops have different image domains and test populations'),indent=2)+'\n')
    surface_path=ROOT/'data/output/scene_assemblies/combined/test/scene_evaluation_summary.json'
    if surface_path.is_file():
        surface=json.loads(surface_path.read_text());surface_rows=[];surface_table=[]
        for count,metrics in surface['by_object_count'].items():
            label='All scenes' if count=='all' else f'{count}-object scenes'
            record=dict(condition=label,scenes=metrics['scenes'],resolution=surface['resolution'],volume_scored_objects=metrics.get('volume_scored_objects'),reference_objects=metrics.get('reference_objects'),
                semantic_surface_accuracy_pct=None if metrics['semantic_surface_accuracy'] is None else metrics['semantic_surface_accuracy']*100,
                semantic_surface_miou_pct=None if metrics['semantic_surface_miou'] is None else metrics['semantic_surface_miou']*100,
                instance_surface_iou_pct=None if metrics['mean_instance_surface_voxel_iou'] is None else metrics['mean_instance_surface_voxel_iou']*100,
                instance_volume_iou_pct=None if metrics.get('mean_instance_volume_voxel_iou') is None else metrics['mean_instance_volume_voxel_iou']*100)
            surface_rows.append(record)
            surface_table.append([label,record['scenes'],number(metrics['semantic_surface_accuracy'],True),
                number(metrics['semantic_surface_miou'],True),number(metrics['mean_instance_surface_voxel_iou'],True),number(metrics.get('mean_instance_volume_voxel_iou'),True)])
        csv_file(output/'whole_scene_segmentation.csv',surface_rows,list(surface_rows[0]))
        headers=['Scene group','Scenes','Semantic\nsurface Acc (%) ↑','Semantic\nsurface mIoU (%) ↑','Instance\nsurface IoU (%) ↑','Instance\nvolume IoU (%) ↑']
        latex_file(output/'whole_scene_segmentation.tex',headers,surface_table,'Scene surface voxel segmentation and corresponding-instance overlap with annotated placement.')
        figure_file(output/'whole_scene_segmentation.png',headers,surface_table,'Whole-scene geometry and supplied-label overlap',
            'Triangle surfaces are voxelized in the shared world frame at pitch = reference CAD bbox diagonal / '+str(surface['resolution'])+'. Accuracy uses union foreground, including excess/missing geometry; multi-label touching cells are retained. Categories and instance IDs are supplied. Surface metrics differ from solid-volume IoU; the volume column uses filled voxels for watertight meshes only. Neither is the paper part-segmentation metric. Volume coverage: '+str(surface['by_object_count']['all'].get('volume_scored_objects'))+'/'+str(surface['by_object_count']['all'].get('reference_objects'))+' objects. Annotated placement. Part labels remain unavailable unless verified scene-frame inputs are supplied.')
    # Join full-scene CD and overlap by condition, preserving their definitions.
    cd_path=output/'whole_scene_comparison.csv'
    seg_path=output/'whole_scene_segmentation.csv'
    if cd_path.is_file() and seg_path.is_file():
        cd_rows=list(csv.DictReader(cd_path.open()))
        seg_rows={r['condition']:r for r in csv.DictReader(seg_path.open())}
        combined=[];combined_table=[]
        for cd in cd_rows:
            seg=seg_rows[cd['condition']]
            assert int(cd['scenes'])==int(seg['scenes']), 'Cannot combine different scene populations'
            record=dict(condition=cd['condition'],scenes=int(cd['scenes']),scene_cd=float(cd['mean_scene_cd']),
                semantic_surface_accuracy_pct=float(seg['semantic_surface_accuracy_pct']),
                semantic_surface_miou_pct=float(seg['semantic_surface_miou_pct']),
                instance_surface_iou_pct=float(seg['instance_surface_iou_pct']),
                instance_volume_iou_pct=float(seg['instance_volume_iou_pct']) if seg['instance_volume_iou_pct'] else None,
                volume_scored_objects=int(seg['volume_scored_objects']),reference_objects=int(seg['reference_objects']),
                object_coverage_pct=float(cd['object_coverage_pct']),placement=cd['placement'],resolution=int(seg['resolution']))
            combined.append(record)
            combined_table.append([record['condition'],record['scenes'],number(record['scene_cd']),
                f"{record['semantic_surface_accuracy_pct']:.2f}",f"{record['semantic_surface_miou_pct']:.2f}",
                f"{record['instance_surface_iou_pct']:.2f}",number(record['instance_volume_iou_pct']/100 if record['instance_volume_iou_pct'] is not None else None,True),
                f"{record['volume_scored_objects']}/{record['reference_objects']}"])
        csv_file(output/'whole_scene_results.csv',combined,list(combined[0]))
        per_scene=[]
        for item in scene_rows:
            path=scene_root/str(item['scene_id'])/'scene_evaluation.json'
            if not path.is_file():continue
            scored=json.loads(path.read_text())
            assert str(scored['scene_id'])==str(item['scene_id'])
            per_scene.append(dict(item,
                semantic_surface_accuracy_pct=100*scored['semantic_surface_accuracy'],
                semantic_surface_miou_pct=100*scored['semantic_surface_miou'],
                instance_surface_iou_pct=100*scored['mean_instance_surface_voxel_iou'],
                instance_volume_iou_pct=None if scored['mean_instance_volume_voxel_iou'] is None else 100*scored['mean_instance_volume_voxel_iou'],
                volume_scored_objects=scored['volume_scored_objects'],reference_objects=scored['object_count']))
        if per_scene:csv_file(output/'whole_scene_per_scene_results.csv',per_scene,list(per_scene[0]))

        headers=['Scene group','Scenes','Scene CD ↓','Semantic surface\nAcc (%) ↑','Semantic surface\nmIoU (%) ↑','Instance surface\nIoU (%) ↑','Instance volume\nIoU (%) ↑','Volume\ncoverage']
        latex_file(output/'whole_scene_results.tex',headers,combined_table,'Complete-scene CD and semantic/instance overlap on the same scenes; annotated placement.')
        figure_file(output/'whole_scene_results.png',headers,combined_table,'',
            'Complete Scene Model, annotated scene placement. Semantic overlap merges objects of the same category; instance overlap matches individual object IDs. Surface metrics compare triangle-surface voxels; volume IoU fills watertight meshes only, with coverage shown. Grid pitch = reference scene bbox diagonal / 64. CD uses the shared scene frame normalized by that diagonal. Means weight scenes equally. Supplied categories/IDs are used; these are not part-segmentation or object-detection scores.')
    # Compare complete assemblies only when all models use the same scene IDs.
    expected={str(r['scene_id']):r for r in scene_rows}
    by_mode={};assembly_status={}
    for mode,label in [('combined','Complete Scene Model'),('original','Original models')]:
        folder=ROOT/'data/output/scene_assemblies'/mode/'test'
        entries={}
        for path in folder.glob('*/scene_evaluation.json'):
            evaluation=json.loads(path.read_text())
            cd_path=path.parent/'metrics.json';meta_path=path.parent/'scene.json'
            if not cd_path.is_file() or not meta_path.is_file():continue
            cad=json.loads(meta_path.read_text());cd=json.loads(cd_path.read_text())
            entries[str(cad['scene_id'])]=dict(evaluation,scene_cd=cd['scene_cd_gt_diagonal'],status=cad['status'])
        ready=set(entries)==set(expected) and bool(expected)
        assembly_status[mode]=dict(ready=ready,evaluated_scenes=len(entries),expected_scenes=len(expected))
        if not ready:continue
        for scene_id,r in entries.items():
            assert r['object_count']==expected[scene_id]['object_count']
            assert r['placement']==expected[scene_id]['placement'] and r['resolution']==64
        by_mode[label]=entries
    (output/'whole_scene_models_status.json').write_text(json.dumps(assembly_status,indent=2)+'\n')
    if len(by_mode)==2:
        summaries=[];table=[]
        for label in ('Original models','Complete Scene Model'):
            for count in (1,2,3,4,None):
                selected=[r for r in by_mode[label].values() if count is None or r['object_count']==count]
                values=lambda key:[r[key] for r in selected if r[key] is not None]
                mean=lambda key:sum(values(key))/len(values(key)) if values(key) else None
                item=dict(model=label,condition='All scenes' if count is None else f'{count}-object scenes',scenes=len(selected),
                    scene_cd=mean('scene_cd'),semantic_surface_accuracy_pct=100*mean('semantic_surface_accuracy'),
                    semantic_surface_miou_pct=100*mean('semantic_surface_miou'),instance_surface_iou_pct=100*mean('mean_instance_surface_voxel_iou'),
                    instance_volume_iou_pct=None if mean('mean_instance_volume_voxel_iou') is None else 100*mean('mean_instance_volume_voxel_iou'),
                    volume_scored_objects=sum(r['volume_scored_objects'] for r in selected),reference_objects=sum(r['object_count'] for r in selected),placement='ground_truth')
                summaries.append(item)
                table.append([('Original' if label=='Original models' else 'Complete Scene Model')+' / '+('all scenes' if count is None else f'{count}-object'),
                    item['scenes'],number(item['scene_cd']),f"{item['semantic_surface_accuracy_pct']:.2f}",f"{item['semantic_surface_miou_pct']:.2f}",
                    f"{item['instance_surface_iou_pct']:.2f}",number(item['instance_volume_iou_pct']/100 if item['instance_volume_iou_pct'] is not None else None,True),
                    f"{item['volume_scored_objects']}/{item['reference_objects']}"])
        csv_file(output/'whole_scene_models_summary.csv',summaries,list(summaries[0]))
        headers=['Model / test scenes','Scenes','Scene CD ↓','Semantic surface\nAcc (%) ↑','Semantic surface\nmIoU (%) ↑','Instance surface\nIoU (%) ↑','Instance volume\nIoU (%) ↑','Volume\ncoverage']
        latex_file(output/'whole_scene_models_summary.tex',headers,table,'Original and shared model assemblies on the same 20 reference scenes with annotated placement.')
        figure_file(output/'whole_scene_models_summary.png',headers,table,'',
            'Matched scene IDs and annotated placements. Original = supplied category-specific checkpoints applied to scene crops; Complete Scene Model = pooled scene-trained model; object crops are reconstructed independently before assembly. Scene CD and overlap use the same evaluation definitions and resolution. Surface/volume scores differ from object part-segmentation scores. Volume IoU excludes nonwatertight/invalid meshes with coverage shown. Category labels and object identities are supplied. Legacy shared prediction metadata lacks recorded inference options; final protocol equivalence still requires verification.')
    training=[]
    for path in sorted((ROOT/'logs').glob('trassembler-*.log')):
        text=path.read_text(errors='replace')
        experiment=re.search(r'Experiment directory: (.+)',text)
        epochs=re.findall(r'Epoch\s+(\d+)',text)
        if experiment and 'Training completed!' in text:
            training.append(dict(run=experiment.group(1),completed=True,epochs=int(epochs[-1])+1 if epochs else None,log=str(path)))
    missing_protocol=0
    for group,_ in CONDITIONS:
        for row in read_rows(group):
            path=metric_root/group/'test'/row['sample_id']/'metadata.json'
            metadata=json.loads(path.read_text()) if path.is_file() else {}
            missing_protocol += not isinstance(metadata.get('inference_options'),dict)
    manifest=dict(shared_model_isolated_baselines=shared_isolated_records,original_model_baselines=baseline_rows,sources=sources,missing_original_results=status,placement_status=placement,
                  completed_training_runs=training,matched_test_ids=True,matched_segmentation_ids=True,
                  prediction_records_missing_protocol_metadata=int(missing_protocol),
                  limitations=['Segmentation annotations cover only a subset of test objects.',
                               'Matched scene-size rows use different test sets; train/test crossing is not complete.',
                               'Whole-scene and per-object Chamfer definitions differ.',
                               'Current reconstructions have visible geometry errors despite successful exports.',
                               'Legacy prediction metadata does not record inference options; verify/refine protocol before final paper comparisons.',
                               'Published paper statistics are excluded; tables contain measured project results only.'])
    (output/'comparison_status.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'layout_checks.json').write_text(json.dumps(LAYOUT_CHECKS,indent=2)+'\n')
    # Clear names for the measured-only tables; retain historical filenames too.
    import shutil
    for old,new in [('temporary_paper_comparison','object_model_comparison'),('temporary_paper_by_scene_type','object_by_scene_size')]:
        for suffix in ('png','csv','tex'):shutil.copyfile(output/f'{old}.{suffix}',output/f'{new}.{suffix}')
    index=dict(tables={
        'object_model_comparison':'Measured object metrics for original/shared checkpoints on isolated images and scene crops, plus pooled specialists; pending cells are explicit.',
        'object_by_scene_size':'Measured object metrics with separate specialist scene-size rows and current original/shared isolated results.',
        'original_model_comparison':'Original/shared model cross-domain conditions, with metric coverage and completion status in CSV.',
        'category_comparison':'Shared versus specialist routing on scene crops, with the shared isolated-test row directly below the shared crop row.',
        'matched_test_comparison':'Shared versus specialist routing on matching crops within each scene size.',
        'whole_scene_models_summary':'Original versus shared full-scene CD and overlap with annotated placement on identical scenes.',
        'whole_scene_results':'Shared model full-scene CD and overlap combined.',
        'whole_scene_per_scene_results':'Shared full-scene CD and overlap joined by scene ID.'},
        shared_isolated_status={r['category']:r['status'] for r in shared_isolated_records},
        whole_scene_models_status=assembly_status,published_paper_statistics_included=False,
        limitation='Snapshot of files available when exported; running jobs require regeneration to update later.')
    (output/'table_index.json').write_text(json.dumps(index,indent=2)+'\n')
    print(f'Comparison tables saved to {output}')
    print(json.dumps(placement))


if __name__=='__main__':
    main()

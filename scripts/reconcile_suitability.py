#!/usr/bin/env python3
"""Reconcile saved screening responses on CPU. No new model calls or image edits.

Model proposals and human decisions are recorded separately. Manual keep/exclude
decisions have final precedence but do not count as improved model accuracy.
Only exact category aliases are normalized; missing flags are never guessed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from screen_scientific_figures import atomic_json, decision, parse_response, sha256
from check_zoomed_suitability import combine_decision, parse_response as parse_zoom


def load_jsonl(path):
    payload = Path(path).read_bytes()
    return [json.loads(line) for line in payload.splitlines() if line.strip()],sha256(payload)


def reconcile(first, zoom, labels):
    first_by_id={r['image_id']:r for r in first}
    zoom_by_id={r['image_id']:r for r in zoom}
    if len(first_by_id)!=len(first) or len(zoom_by_id)!=len(zoom) or set(first_by_id)!=set(zoom_by_id):
        raise ValueError('First-pass and zoom records must have identical unique image IDs')
    manual={}
    for label in labels:
        if label['decision'] not in {'keep','exclude'} or label['image_id'] in manual:
            raise ValueError('Expected unique manual keep/exclude labels')
        manual[label['image_id']]=label
    rows=[]
    for image_id,row in first_by_id.items():
        if not re.fullmatch(r'[0-9a-f]{64}',image_id):
            raise ValueError('Expected a SHA256 image ID')
        detail=zoom_by_id[image_id]
        if (row['file_name']!=detail['file_name'] or
                row['decision']!=detail['first_pass_decision'] or
                row['screening_model_revision']!=detail['screening_model_revision']):
            raise ValueError('Zoom results do not match their source first-pass record')
        try:
            assessment=parse_response(row['raw_response'])
            first_decision,flags=decision(assessment)
            format_error=None
        except (ValueError,TypeError,KeyError) as error:
            assessment=None
            first_decision,flags='needs_review',['invalid_model_response']
            format_error=str(error)
        zoom_error=None
        if detail['zoom_status']=='checked':
            try:
                supplied=tuple(view['view'] for view in detail['zoom_views'])
                zoom_assessment=parse_zoom(detail['zoom_response_attempts'][-1]['text'],supplied)
            except (ValueError,TypeError,KeyError,IndexError) as error:
                zoom_assessment=None
                zoom_error=str(error)
            proposal,zoom_flags=combine_decision(first_decision,zoom_assessment)
        elif detail['zoom_status']=='not_selected':
            zoom_assessment=None
            proposal,zoom_flags=first_decision,['not_zoom_checked']
        else:
            raise ValueError('Unrecognized zoom status')
        output={'image_id':image_id,'file_name':row['file_name'],'paper_id':row['paper_id'],
                'first_pass_original_decision':row['decision'],
                'first_pass_normalized_decision':first_decision,
                'previous_zoom_decision':detail['decision'],
                'model_decision':proposal,'decision':proposal,'decision_source':'model_proposal',
                'flags':flags+zoom_flags,'assessment':assessment,
                'zoom_assessment':zoom_assessment,'zoom_status':detail['zoom_status'],
                'merge_policy':'conservative-v2','requires_acceptance_validation':True}
        if format_error:output['format_error']=format_error
        if zoom_error:output['zoom_format_error']=zoom_error
        if image_id in manual:
            label=manual[image_id]
            output.update(decision='keep_candidate' if label['decision']=='keep' else 'exclude_candidate',
                          decision_source='human_override',manual_label=label)
        rows.append(output)
    return rows


def summarize(rows):
    comparison=Counter();rescued=[]
    human_keep_excluded=[]
    for row in rows:
        label=row.get('manual_label')
        if label:
            comparison[f'{label["decision"]}->{row["model_decision"]}']+=1
            if label['decision']=='keep' and row['model_decision']=='exclude_candidate':
                human_keep_excluded.append(row['image_id'])
            if label['decision']=='keep' and row['previous_zoom_decision']=='exclude_candidate' and row['model_decision']!='exclude_candidate':
                rescued.append(row['image_id'])
    return {'images':len(rows),'model_proposal_counts':dict(Counter(r['model_decision'] for r in rows)),
            'effective_decision_counts':dict(Counter(r['decision'] for r in rows)),
            'manual_label_comparison_before_overrides':dict(comparison),
            'previous_false_exclusions_rescued':len(rescued),
            'remaining_manual_keeps_proposed_for_exclusion':len(human_keep_excluded),
            'manual_overrides_applied':sum(r['decision_source']=='human_override' for r in rows),
            'raw_images_modified':0,'source_results_modified':0,'model_inference_run':False,
            'status':'reconciled_proposals_not_certified_clean',
            'note':'Manual overrides are not evidence of improved model accuracy. '
                   'Render-only zoom flags are advisory; other zoom-only objections require review, not automatic exclusion. '
                   'Unseen images and first-pass exclusions still require an independent sample audit.'}


def build(first_pass,zoom_results,calibration_labels,output):
    paths=[Path(p).resolve() for p in (first_pass,zoom_results,calibration_labels)]
    output=Path(output).resolve()
    if any(output.is_relative_to(path.parent) for path in paths[:2]) or output==paths[2].parent:
        raise ValueError('Write reconciled results outside the source folders')
    first,first_hash=load_jsonl(paths[0]);zoom,zoom_hash=load_jsonl(paths[1]);labels,label_hash=load_jsonl(paths[2])
    rows=reconcile(first,zoom,labels)
    output.mkdir(parents=True,exist_ok=False)
    (output/'screening.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    # Export candidate metadata only. No raw image payloads are copied or removed.
    for name in ('keep_candidate','exclude_candidate','needs_review'):
        (output/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows if r['decision']==name),encoding='utf-8')
    summary=summarize(rows)
    summary['inputs_sha256']={'first_pass':first_hash,'zoom_results':zoom_hash,'manual_labels':label_hash}
    atomic_json(output/'summary.json',summary)
    print(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('first-pass','zoom-results','calibration-labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    build(**vars(parser.parse_args()))

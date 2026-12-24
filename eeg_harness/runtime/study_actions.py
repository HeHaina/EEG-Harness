"""Operator proposals over a pinned cohort. Only registered measurement tools run here."""
from pathlib import Path
from ..application.cohort_state import get_adopted_slots
from ..core.objects import object_hash, sha256_file
from ..pipeline.reuse import epoch_review_id
from ..tools.registry import available_tools, run_study_tool


MEASURES = {'extract_tfr','extract_spectral','extract_mi','extract_connectivity','summarize_tfr'}


def capabilities():
    return {t.name:t for t in available_tools() if t.handler and t.name in MEASURES | {'export_tables'}}


def inputs(workspace, sid, jobs=None):
    rows = []
    for slot in get_adopted_slots(workspace,sid):
        jid = slot['adopted_job_id']
        if jobs is not None and jid not in jobs:
            continue
        rows.append({'job':jid,'slot':slot['slot_key'],'epochs':workspace.store.active_id(jid,'epochs'),
                     'review':epoch_review_id(workspace.store, jid)})
    if jobs is not None and {r["job"] for r in rows} != set(jobs):
        raise ValueError("reviewed_inputs_changed")
    return rows


def parameter_names(operator):
    import inspect
    from ..measures import tfr, spectral, connectivity, mi
    funcs = {'extract_tfr':tfr.feature, 'extract_spectral':spectral.feature,
             'extract_mi':mi.feature, 'extract_connectivity':connectivity.feature, 'summarize_tfr':tfr.summarize}
    internal = {'values','axes','member','epochs'}
    return {k:p for k,p in inspect.signature(funcs[operator]).parameters.items() if k not in internal}


def validate(action):
    from .guards import GuardError
    caps = capabilities()
    op = action.get('operator')
    spec = action.get('parameters')
    if op not in caps or op not in MEASURES:
        raise GuardError('unknown_operator', allowed=sorted(MEASURES),
                         required_action='search_operators_then_propose')
    if not isinstance(spec, dict) or len(str(spec)) > 8000:
        raise GuardError('missing_parameters', required_action='supply_parameters_object',
                         tool='propose_pipeline', mode='append')
    signature = parameter_names(op)
    unknown = sorted(set(spec) - set(signature))
    if unknown:
        raise GuardError('unknown_parameters', parameters=unknown, allowed=sorted(signature),
                         required_action='use_allowed_parameters')
    if 'export_tables' not in caps or action.get('format') != 'csv':
        raise GuardError('unsupported_output', allowed=['csv'], required_action='use_format_csv')
    if op == 'summarize_tfr' and not action.get('table_id'):
        raise GuardError('source_table_required', required_action='pass_table_id_from_inspect_ledger')


def execute(workspace, sid, action, binding, jobs=None):
    from ..core.study import StudyStore
    validate(action)
    pinned = inputs(workspace,sid,jobs)
    if not pinned or not all(r['epochs'] and r['review'] for r in pinned) or object_hash(pinned) != binding:
        raise ValueError('reviewed_inputs_changed')
    studies = StudyStore(workspace.store)
    members = []
    for row in pinned:
        cfg = workspace.store.load_config(row['job'])
        members.append({'job_id':row['job'],'identity':cfg.get('identity'),'task':cfg.get('task')})
    study = studies.create(members)['id']
    args = {'spec':action['parameters']}
    if action['operator'] == 'summarize_tfr':
        if action['table_id'] not in {r['id'] for r in studies.list(study,'MT')}:
            raise ValueError('unknown_source_table')
        args['table_id'] = action['table_id']
    table = run_study_tool(studies,action['operator'],study,**args)
    export = run_study_tool(studies,'export_tables',study,table_id=table['id'],output_format='csv')
    path = Path(export['directory'])/'MT.csv'
    files = [{'path':str(path),'sha256':sha256_file(path),'kind':'csv'}]
    return {'operator':action['operator'],'table_id':table['id'],'study_id':study,'binding':binding,'files':files,'directory':str(path.parent)}

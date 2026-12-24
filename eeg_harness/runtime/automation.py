"""Version-scoped policies granted explicitly for an enumerated cohort."""
from ..application.ica_spec import ICLABEL_DEFAULT_THRESHOLDS, recommend_from_iclabel_metrics
from ..application.sessions import SessionStore
from ..core.objects import Event, new_id, now_iso
from .coordinator import SessionCoordinator


def grant(workspace, sid, jobs):
    from ..application.cohort_state import get_adopted_job_ids
    if not jobs or jobs != get_adopted_job_ids(workspace, sid):
        raise ValueError('cohort_changed')
    policy = dict(id=new_id('POL'), enabled=True, job_ids=jobs, granted_via='explicit_ui_confirm',
                  scope='session_cohort', allow_gates=['review_ica','review_epochs'],
                  iclabel_thresholds=dict(ICLABEL_DEFAULT_THRESHOLDS), epoch_uv=200., granted_at=now_iso())
    SessionCoordinator(workspace,sid).change('automation.granted',lambda state,_:state.update(automation_policy=policy))


def revoke(workspace, sid):
    def cancel(state, _):
        state.setdefault('automation_policy', {}).update(enabled=False, revoked_at=now_iso())
    SessionCoordinator(workspace,sid).change('automation.revoked',cancel)


def apply(runner, sid, review):
    if not sid or review.gate not in {'review_ica','review_epochs'}:
        return False
    sessions = SessionStore(runner.store.root/'_sessions')
    if not sessions._path(sid).is_file():
        return False
    policy = sessions.get(sid)['draft'].get('runtime_state',{}).get('automation_policy',{})
    if not policy.get('enabled') or review.job_id not in policy['job_ids'] or review.gate not in policy['allow_gates']:
        return False
    evidence = review.evidence
    stamp = {'policy_id':policy['id'], 'review_level':'policy_automated'}
    if review.gate == 'review_ica':
        rows = evidence.get('components',[])
        if not evidence.get('fit_artifact') or not rows or not all(r.get('iclabel_probs') for r in rows):
            return False
        removed, _ = recommend_from_iclabel_metrics(rows,policy['iclabel_thresholds'])
        review.decide('accept','policy',applied={**stamp,'remove':removed,'fit_artifact':evidence['fit_artifact']})
        runner.store.save_review(review)
    else:
        for row in [evidence, *evidence.get('branch_details',{}).values()]:
            if (row.get('epoch_qc_mode') != 'fixed' or row.get('epoch_qc_uv') != policy['epoch_uv']
                    or not row.get('artifact_id') or not row.get('n_epochs')):
                return False
        selections = {'rejected_uids':review.proposal['suggested_rejected_uids'], 'branches':{
            k:{'rejected_uids':v} for k,v in review.proposal.get('branches',{}).items()}}
        runner.confirm_epochs(review.job_id,actor='policy',selections=selections,policy_id=policy['id'])
        review = runner.store.load_review(review.job_id,review.gate)
    receipt = {**stamp,'decision':'accept','gate':review.gate,'applied':review.applied}
    sessions.set_card(sid,dict(card_id=review.review_id,job_id=review.job_id,gate=review.gate,status='acted',receipt=receipt))
    runner.store.append_event(Event(now_iso(),review.job_id,'policy','gate.approved',review.gate,receipt))
    return True

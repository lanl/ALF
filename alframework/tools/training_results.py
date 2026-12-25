"""What the coordinator does with a finished training: use its models, or say why it can't.

An ML task returns ``(completed, training_id)``, with one Boolean per ensemble member. Samplers get the new models only
if every member completed. A training that raised, or that lost a member, leaves them with the older models, so it is
reported and counted in the status file's ``lifetime_failed_ML_tasks``.

A run without a label budget makes up for it at its next retraining. A run that has met its budget has no next one, so
:func:`newest_training_has_no_model` tells it that its last labels never reached a model.
"""


def failed_members(completed):
    """A sentence part that names the ensemble members that didn't complete."""
    failed = [str(member) for member, done in enumerate(completed) if not done]
    return f"{'member' if len(failed) == 1 else 'members'} {', '.join(failed)} of {len(completed)} did not complete"


def collect_trainings(queue, status):
    """Take the finished trainings from ``queue``, promote a complete ensemble in ``status``, and report the others.

    Only one training runs at a time, so one that raised was the newest. Returns the number that gave no model.
    """
    results, raised = queue.get_task_results()
    failures = [(status['current_training_id'] - 1, 'its task raised the error logged above')] * raised
    for completed, training_id in results:
        if training_id <= status['current_model_id']:
            continue
        if all(completed):
            print(f'New Model: {training_id:04d}')
            status['current_model_id'] = training_id
            # Molecule IDs count from 0 again for each model. A builder that hands out a finite set of structures
            # needs the number used before that.
            status['earlier_molecule_ids'] = status.get('earlier_molecule_ids', 0) + status['current_molecule_id']
            status['current_molecule_id'] = 0
        else:
            failures.append((training_id, 'ensemble ' + failed_members(completed)))
    status['lifetime_failed_ML_tasks'] += len(failures)
    model = status['current_model_id']
    kept = f'Sampling keeps model {model:04d}' if model >= 0 else 'There is no model yet'
    for training_id, reason in failures:
        print(f"Training {training_id:04d} failed: {reason}. {kept}. "
              f"Failed trainings so far: {status['lifetime_failed_ML_tasks']}.", flush=True)
    return len(failures)


def newest_training_has_no_model(status):
    """Whether the newest training that started gave no model: it failed, or the run stopped while it ran."""
    return status['current_model_id'] < status['current_training_id'] - 1

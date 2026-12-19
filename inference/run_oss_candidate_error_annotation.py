"""Reference-assisted silver annotation with independent inspection and adjudication."""
from inference.candidate_error_generation import check_items, run_requests
from inference.oss_candidate_error_prompts import build_annotation_prompt
from utils.candidate_error_protocol import digest, identity


def annotate(items, model_path, *, prompt_variant='legacy', model=None,
             temperature=None, top_p=1.0, max_tokens=4096, retry=2,
             reasoning_effort='medium', vllm_kwargs=None, base_url=None, workers=8,
             format_feedback=False):
    check_items(items)
    options = dict(top_p=top_p, max_tokens=max_tokens,
                   retry=retry, reasoning_effort=reasoning_effort, vllm_kwargs=vllm_kwargs,
                   base_url=base_url, workers=workers, format_feedback=format_feedback)
    # Preserve the generator's default temperature and independent-stage override
    # when the caller does not explicitly choose a temperature.
    if temperature is not None:
        options['temperature'] = temperature
    if retry < 0:
        raise ValueError('retry must be nonnegative')
    if reasoning_effort not in ('low', 'medium', 'high'):
        raise ValueError('reasoning_effort must be low, medium, or high')
    original = items
    history = {}
    if prompt_variant != 'legacy':
        raise ValueError(f'Unknown annotation prompt variant: {prompt_variant!r}. Choose legacy')

    missing = [dict(id=identity(item), item=item, status='failed', result=None,
                    silver=True, error='Missing candidate translation')
               for item in items if not isinstance(item.get('candidate'), str)]
    items = [item for item in items if isinstance(item.get('candidate'), str)]

    def stage(name, selected, prompts, **changes):
        nonlocal model
        if selected and not base_url and model is None:
            # Reject unserializable trace metadata before loading the shared model.
            digest([selected, prompts, options, changes])
            from inference.run_oss_SQM import init_oss_model
            model = init_oss_model(model_path, **(vllm_kwargs or {}))
        rows = run_requests(selected, prompts, model_path=model_path,
                            backend='oss', model=model, **dict(options, **changes))
        history[name] = {row['id']: row for row in rows}
        return rows

    prompts = [build_annotation_prompt(item) for item in items]
    initial = stage('initial', items, prompts)
    independent = stage('independent', items, prompts,
                        temperature=max(0.3, options.get('temperature', 0.1)))

    def review_prompt(i, previous_review=None):
        return build_annotation_prompt(items[i], initial=initial[i]['result'],
                                       independent=independent[i]['result'],
                                       previous_review=previous_review)

    eligible = [i for i in range(len(items)) if initial[i]['status'] == independent[i]['status'] == 'ok']
    reviewed = stage('review', [items[i] for i in eligible],
                     [review_prompt(i) for i in eligible])
    reviews = {r['id']: r for r in reviewed}

    # Changes in position/severity/type are substantive; explain-only changes are not.
    def signature(row):
        return sorted((s['source_start'] if s['source_start'] is not None else -1,
                       s['source_end'] if s['source_end'] is not None else -1,
                       s['severity'], s['error_type'])
                      for s in (row['result'] or {}).get('spans', []))
    disputed = [i for i in eligible if signature(initial[i]) != signature(independent[i])]
    adjudicated = stage('adjudication', [items[i] for i in disputed],
                        [review_prompt(i, reviews[initial[i]['id']]['result']) for i in disputed])
    adjudications = {r['id']: r for r in adjudicated}
    final = []
    for i, row in enumerate(initial):
        chosen = adjudications.get(row['id'], reviews.get(row['id']))
        if chosen is None:
            chosen = dict(row, status='failed', result=None)
        final.append(dict(chosen, silver=True, disputed=i in disputed,
                          annotation_method='independent_review_adjudication'))
    by_id = {
        row['id']: dict(row, silver=True, annotation_prompt=prompt_variant,
                        annotation_stages={name: values[row['id']] for name, values in history.items()
                                           if row['id'] in values})
        for row in final + missing
    }
    return [by_id[identity(item)] for item in original]

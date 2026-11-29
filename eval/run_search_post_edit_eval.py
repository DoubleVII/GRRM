"""Offline paired SQM analysis with candidate fallback for unedited/failed rows."""
import sys
import statistics
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.candidate_error_protocol import SOURCE_KEYS, identity, write_json
from utils.jsonl import read_jsonl, write_jsonl
from utils.search_post_edit_cache import score_values, scoring_config
from utils.search_post_edit_eval_io import input_files, unique_rows, valid_score


def load_scores(path):
    return unique_rows(row for file in input_files(path, '*/scores.jsonl') for row in read_jsonl(file))


def metrics(rows):
    n = len(rows)
    successful = [r for r in rows if r['action'] == 'post_edited']
    return dict(n=n, candidate_mean=sum(r['candidate_score'] for r in rows) / n if n else None,
        system_mean=sum(r['system_score'] for r in rows) / n if n else None,
        candidate_score_std_mean=sum(r.get('candidate_score_std', 0) for r in rows)/n if n else None,
        system_score_std_mean=sum(r.get('post_edit_score_std', 0) for r in rows)/n if n else None,
        mean_gain=sum(r['gain'] for r in rows) / n if n else None,
        improved=sum(r['gain'] > 0 for r in rows) / n if n else None,
        tied=sum(r['gain'] == 0 for r in rows) / n if n else None,
        degraded=sum(r['gain'] < 0 for r in rows) / n if n else None,
        post_edit_attempts=sum(r['action'] != 'unchanged' for r in rows),
        post_edit_successes=len(successful), failed_fallbacks=sum(r['action'] == 'failed_fallback' for r in rows),
        post_edit_coverage=len(successful) / n if n else None,
        modified_count=sum(r['modified'] for r in rows),
        modification_rate=sum(r['modified'] for r in rows) / n if n else None,
        improved_count=sum(r['gain'] > 0 for r in rows),
        tied_count=sum(r['gain'] == 0 for r in rows), degraded_count=sum(r['gain'] < 0 for r in rows),
        search_calls=sum(r['search_calls'] for r in rows), search_rounds=sum(r['search_rounds'] for r in rows))


def paired_metrics(rows):
    result = metrics(rows)
    attempted = [r for r in rows if r['action'] != 'unchanged']
    result['attempted_post_edit_subset'] = metrics(attempted)
    result['successful_post_edit_subset'] = metrics([r for r in rows if r['action'] == 'post_edited'])
    result['modified_post_edit_subset'] = metrics([r for r in rows if r['modified']])
    total_calls = sum(r['search_calls'] for r in attempted)
    total_rounds = sum(r['search_rounds'] for r in attempted)
    count = len(attempted)
    searched = sum(r['search_calls'] > 0 for r in attempted)
    known_attempts = [r for r in attempted if r['generation_attempts'] is not None]
    known_cost = [r for r in attempted if r.get('execution_cost') is not None]
    result['new_execution_cost'] = dict(known_samples=len(known_cost),
        new_generation_tasks=sum(r['execution_cost']['new_generation_tasks'] for r in known_cost) if known_cost else None,
        new_search_calls=sum(r['execution_cost']['new_search_calls'] for r in known_cost) if known_cost else None,
        new_search_rounds=sum(r['execution_cost']['new_search_rounds'] for r in known_cost) if known_cost else None,
        cached_samples=sum(r.get('cache_hit') is True for r in attempted))
    result['tool_cost'] = dict(
        attempted_samples=count, searched_samples=searched, zero_search_samples=count-searched,
        searched_rate=searched / count if count else None,
        query_count=total_calls, batch_call_count=total_rounds,
        queries_per_attempted_sample=total_calls / count if count else None,
        rounds_per_attempted_sample=total_rounds / count if count else None,
        final_attempt_query_count=sum(r['final_search_calls'] for r in attempted),
        final_attempt_round_count=sum(r['final_search_rounds'] for r in attempted),
        final_round_distribution=dict(sorted(Counter(str(r['final_search_rounds']) for r in attempted).items(), key=lambda x: int(x[0]))),
        total_round_distribution=dict(sorted(Counter(str(r['search_rounds']) for r in attempted).items(), key=lambda x: int(x[0]))),
        final_query_distribution=dict(sorted(Counter(str(r['final_search_calls']) for r in attempted).items(), key=lambda x: int(x[0]))),
        generation_attempts_known_samples=len(known_attempts),
        generation_attempt_count=sum(r['generation_attempts'] for r in known_attempts) if known_attempts else None,
        retry_count=sum(r['generation_attempts']-1 for r in known_attempts) if known_attempts else None)
    return result


def render_report(summary):
    """Readable report; all ratios show the population used as denominator."""
    def number(value):
        return '—' if value is None else f'{value:.3f}'
    def percent(value):
        return '—' if value is None else f'{100 * value:.1f}%'
    entries = [('ALL', summary['overall']), *summary['by_data_id'].items()]
    lines = ['# Search post-edit SQM evaluation', '',
        '全量指标以固定 candidate 集合为分母；未触发后编辑和生成失败回退原 candidate。',
        '后编辑范围包括已尝试的样本（失败按回退计入）；成功子集包括译文未改变的成功输出。',
        '改善/持平/退化按 SQM 分差 >0 / =0 / <0 严格划分；相同译文独立评分也可能产生分差。', '',
        '## 全量候选质量', '',
        '| Dataset | N | Candidate | System | Gain | 改善 | 持平 | 退化 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def quality_row(name, data):
        return f"| {name} | {data['n']} | {number(data['candidate_mean'])} | {number(data['system_mean'])} | {number(data['mean_gain'])} | {percent(data['improved'])} | {percent(data['tied'])} | {percent(data['degraded'])} |"
    lines.extend(quality_row(name, data) for name, data in entries)
    macro = summary['dataset_equal_weight']
    lines.extend(['', f"数据集等权：Candidate {number(macro['candidate_mean'])}，System {number(macro['system_mean'])}，Gain {number(macro['mean_gain'])}。", '',
        '## 后编辑覆盖与执行结果', '',
        '| Dataset | 尝试数 | 尝试覆盖率 | 成功数 | 成功率/尝试 | 失败回退 | 译文修改数 | 修改率/成功 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for name, data in entries:
        attempted, ok = data['post_edit_attempts'], data['post_edit_successes']
        lines.append(f"| {name} | {attempted} | {percent(attempted / data['n'] if data['n'] else None)} | {ok} | {percent(ok / attempted if attempted else None)} | {data['failed_fallbacks']} | {data['modified_count']} | {percent(data['modified_count'] / ok if ok else None)} |")
    for title, key in [('后编辑范围内质量（含失败回退）', 'attempted_post_edit_subset'),
                       ('成功后编辑子集质量', 'successful_post_edit_subset'),
                       ('实际修改译文子集质量', 'modified_post_edit_subset')]:
        lines.extend(['', '## ' + title, '',
            '| Dataset | N | Candidate | Post-edit | Gain | 改善 | 持平 | 退化 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        lines.extend(quality_row(name, data[key]) for name, data in entries)
    lines.extend(['', '## 工具调用开销与实际搜索轮数', '',
        '每个 query 计一次逻辑搜索；一轮 batch 可包含多个 query。总开销包含本次生成内部重试和失败尝试；最终尝试轮数单独统计。',
        '这些次数不等于搜索后端的实际付费请求数（可能命中缓存）。不包含另行 retry_failed_from 前次运行的开销。', '',
        '| Dataset | 搜索样本 | 零搜索样本 | 总 query | 总 batch/轮数 | query/尝试样本 | 轮数/尝试样本 | 最终尝试 query | 最终尝试轮数 | 生成重试次数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for name, data in entries:
        cost = data['tool_cost']
        retries = '—' if cost['retry_count'] is None else str(cost['retry_count'])
        lines.append(f"| {name} | {cost['searched_samples']} | {cost['zero_search_samples']} | {cost['query_count']} | {cost['batch_call_count']} | {number(cost['queries_per_attempted_sample'])} | {number(cost['rounds_per_attempted_sample'])} | {cost['final_attempt_query_count']} | {cost['final_attempt_round_count']} | {retries} |")
    lines.extend(['', '旧评分文件未保存生成尝试次数时，重试次数显示 —，不会把 SQM 自身的 attempts 当作后编辑重试。', '',
        '### 轮数与 query 分布', '',
        '分布格式为“轮数或次数: 样本数”；分母为尝试后编辑样本。总轮数可因重试超过单次配置预算。', '',
        '| Dataset | 最终尝试搜索轮数 | 含重试总搜索轮数 | 最终尝试 query 数 |',
        '| --- | --- | --- | --- |'])
    for name, data in entries:
        cost = data['tool_cost']
        def distribution(key):
            return ', '.join(f'{k}: {v}' for k, v in cost[key].items()) or '—'
        lines.append(f"| {name} | {distribution('final_round_distribution')} | {distribution('total_round_distribution')} | {distribution('final_query_distribution')} |")
    lines.extend(['', '## 多次评分与缓存执行', '',
        f"每候选评分次数：{summary['scoring_config'].get('runs', 1)}；质量指标基于每候选的逐次评分均值。", '',
        '| Dataset | Candidate 分数标准差均值 | System 分数标准差均值 | 缓存命中样本 | 本次新增生成任务 | 本次新增 query | 本次新增搜索轮数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for name, data in entries:
        cost = data['new_execution_cost']
        def count(key):
            return '—' if cost[key] is None else str(cost[key])
        lines.append(f"| {name} | {number(data['candidate_score_std_mean'])} | {number(data['system_score_std_mean'])} | {cost['cached_samples']} | {count('new_generation_tasks')} | {count('new_search_calls')} | {count('new_search_rounds')} |")
    lines.extend(['', '本次新增开销仅覆盖已记录 execution_cost 的样本；旧文件缺失时为 —。不统计 SQM 成本。', '', '更多语言方向、候选模型分组和计数见 summary.json；逐样本分数、增益、执行决策与开销见 evaluation_rows.jsonl。', ''])
    return '\n'.join(lines)


def evaluate(candidate_scores: str, post_edit_scores: str, output_dir: str):
    candidates, edits = load_scores(candidate_scores), load_scores(post_edit_scores)
    if not candidates:
        raise ValueError('Candidate scores must not be empty')
    if set(edits) - candidates.keys():
        raise ValueError('Post-edit identities must be a subset of candidate identities')
    rows, baseline_config = [], None
    for key, before in candidates.items():
        before = dict(before)
        before_values = score_values(before)
        before['score'] = sum(before_values) / len(before_values)
        item = before['item']
        if identity(item) != key or before.get('status') != 'ok' or before.get('upstream_status') != 'ok' or not valid_score(before.get('score')):
            raise ValueError(f'Invalid candidate score: {key}')
        if before.get('translation') != item['candidate']:
            raise ValueError(f'Candidate scoring input does not match original candidate: {key}')
        config = scoring_config(before.get('config', {}))
        if not isinstance(config, dict) or config.get('schema') != 'oss-sqm-eval-v1':
            raise ValueError(f'Invalid SQM configuration: {key}')
        if baseline_config is None:
            baseline_config = config
        if config != baseline_config:
            raise ValueError('Candidate SQM configurations differ')
        after = edits.get(key)
        system_score, system_text, action = before['score'], item['candidate'], 'unchanged'
        if after is not None:
            if identity(after['item']) != key or scoring_config(after.get('config', {})) != config:
                raise ValueError(f'Post-edit identity/scoring configuration mismatch: {key}')
            for name in (*SOURCE_KEYS, 'ref_text', 'comment'):
                if after['item'].get(name) != item.get(name):
                    raise ValueError(f'Post-edit context mismatch ({name}): {key}')
            if after.get('status') == 'upstream_failed' and after.get('upstream_status') == 'failed':
                action = 'failed_fallback'
            elif after.get('status') == 'ok' and after.get('upstream_status') == 'ok' and valid_score(after.get('score')):
                after_values = score_values(after)
                system_score, system_text, action = sum(after_values)/len(after_values), after.get('translation'), 'post_edited'
                if not isinstance(system_text, str) or not system_text.strip():
                    raise ValueError(f'Missing post-edit translation: {key}')
            else:
                raise ValueError(f'Post-edit scoring failed or missing score: {key}')
        after = after or {}
        row = dict(id=key, data_id=item['data_id'], candidate_model=item['candidate_model'],
            language_direction=f"{item['src_lang']} → {item['trg_lang']}",
            candidate=item['candidate'], translation=system_text, candidate_score=before['score'],
            system_score=system_score, gain=system_score-before['score'], action=action,
            modified=system_text != item['candidate'],
            search_calls=after.get('total_search_calls', after.get('search_calls', 0)),
            search_rounds=after.get('total_search_rounds', after.get('search_rounds', 0)),
            final_search_calls=after.get('search_calls', 0),
            final_search_rounds=after.get('search_rounds', 0),
            generation_attempts=after.get('generation_attempts'),
            candidate_score_std=statistics.pstdev(before_values),
            post_edit_score_std=statistics.pstdev(after_values) if action == 'post_edited' else statistics.pstdev(before_values),
            execution_cost=after.get('execution_cost'),
            cache_hit=after.get('cache', {}).get('hit'),
            max_search_rounds=after.get('item', {}).get('max_search_rounds'),
            generation_error=after.get('error') if action == 'failed_fallback' else None,
            span_prediction_model=after.get('item', {}).get('span_prediction_model'),
            post_edit_model=after.get('item', {}).get('post_edit_model_name') or after.get('item', {}).get('post_edit_model'))
        rows.append(row)
    summary = dict(scoring_config=baseline_config, overall=paired_metrics(rows),
        denominators='Overall ratios use all candidates; subset ratios use successful post-edits. Failed post-edits fall back to candidate.',
        model_sources=dict(candidate_models=sorted({r['candidate_model'] for r in rows}),
            span_prediction_models=sorted({r['span_prediction_model'] for r in rows if r['span_prediction_model']}),
            post_edit_models=sorted({r['post_edit_model'] for r in rows if r['post_edit_model']})))
    for name in ('data_id', 'candidate_model', 'language_direction'):
        groups = defaultdict(list)
        for row in rows:
            groups[row[name]].append(row)
        summary['by_' + name] = {k: paired_metrics(v) for k, v in sorted(groups.items())}
    datasets = list(summary['by_data_id'].values())
    summary['dataset_equal_weight'] = {key: sum(d[key] for d in datasets) / len(datasets)
        for key in ('candidate_mean', 'system_mean', 'mean_gain', 'improved', 'tied', 'degraded')}
    target = Path(output_dir)
    write_json(target / 'summary.json', summary)
    write_jsonl(target / 'evaluation_rows.jsonl', rows)
    (target / 'report.md').write_text(render_report(summary), encoding='utf-8')
    return summary


if __name__ == '__main__':
    import fire
    fire.Fire(evaluate, serialize=lambda result: None)

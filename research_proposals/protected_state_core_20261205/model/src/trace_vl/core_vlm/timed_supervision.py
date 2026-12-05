"""Training-only auxiliary caption QA from explicit timed activity annotations.

Questions name their target interval. This is weak, time-indexed supervision,
not verified historical QA and not a model-quality evaluation population.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

AUDIO_OR_META = re.compile(
    r'\b(talk(?:s|ing)?|said|says?|speak(?:s|ing)?|explain(?:s|ing)?|discuss(?:es|ing)?|'
    r'introduc\w*|narrat\w*|welcom\w*|question(?:s|ing)?|answer(?:s|ing)?|'
    r'mention(?:s|ing)?|advocat\w*|argu\w*|respond\w*|points? out|pointing out|'
    r'topic|music|song|audio|voice|sound|'
    r'subscribe|credits|outro|intro|logo|title|apparently|possibly|probably)\b', re.I)
BINS = (('current_0_8', 0., 8.), ('history_60_180', 60., 180.),
        ('history_180_300', 180., 300.), ('history_ge300', 300., math.inf))
SOURCE_FIELDS = ('source_id', 'source_group_id', 'video', 'video_sha256', 'metadata', 'metadata_sha256',
                 'query_time', 'split')


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _key(seed, source_id, item):
    payload = repr((seed, source_id, item['scene_id'], item['index'], item['evidence_interval'],
                    item['annotation_text']))
    return hashlib.sha256(payload.encode()).hexdigest()


def build_activity_aux(records, *, allow_weak_labels=False, seed='TRACEVL_TIMED_ACTIVITY_AUX_V1_20261129'):
    """Return deterministic source-preserving candidates and an aggregate report.

    One activity per age bin/source; no choice uses a model score. Intervals
    are validated rather than clipped. Keep all input source IDs, including
    sources without an eligible activity, in the report's coverage accounting.
    A lexical filter is only a candidate filter, not grounding verification.
    """
    if not allow_weak_labels:
        raise ValueError('timed annotations require explicit weak-label acknowledgement')
    if not records:
        raise ValueError('nonempty training annotations required')
    rows, exclusions = [], Counter()
    source_ids, owners, ids = set(), {}, set()
    with_aux, with_history = set(), set()
    for record in records:
        if record.get('split') != 'candidate_train_scale':
            raise ValueError('only the preselected training partition is permitted')
        if any(k not in record for k in SOURCE_FIELDS):
            raise ValueError('source identity/media/endpoint fields required')
        source, group, endpoint = record['source_id'], record['source_group_id'], record['query_time']
        if (not isinstance(source, str) or not source or source in source_ids
                or not isinstance(group, str) or not group or group in owners
                or not _finite(endpoint) or endpoint <= 0):
            raise ValueError('unique source/group and finite positive endpoint required')
        source_ids.add(source)
        owners[group] = source
        eligible = {name: [] for name, _, _ in BINS}
        for item in record.get('timed_annotations', []):
            if item.get('kind') != 'activities':
                continue
            interval = item.get('evidence_interval')
            if (not isinstance(interval, list) or len(interval) != 2
                    or not all(_finite(v) for v in interval)
                    or not 0 <= interval[0] < interval[1] <= endpoint):
                raise ValueError('annotation has invalid or future evidence interval')
            gap = endpoint - interval[1]
            if (not _finite(item.get('gap_to_endpoint'))
                    or abs(gap - item['gap_to_endpoint']) > 1e-6):
                raise ValueError('annotation evidence gap disagrees with endpoint')
            if item.get('visual_grounding_verified') is not False:
                raise ValueError('this builder accepts timestamp-only weak annotations')
            text = item.get('annotation_text')
            if not isinstance(text, str) or not 5 <= len(text.strip()) <= 400:
                exclusions['caption_length_or_type'] += 1
                continue
            if not 2 <= interval[1] - interval[0] <= 30:
                exclusions['duration_outside_2_30s'] += 1
                continue
            if AUDIO_OR_META.search(text):
                exclusions['audio_meta_or_uncertainty_cue'] += 1
                continue
            found = False
            for name, lower, upper in BINS:
                # Current includes exactly8s; historical bins are disjoint.
                if lower <= gap < upper or name == 'current_0_8' and gap == upper:
                    eligible[name].append(item)
                    found = True
                    break
            if not found:
                exclusions['gap_outside_declared_bins'] += 1
        for name, _, _ in BINS:
            if not eligible[name]:
                continue
            item = min(eligible[name], key=lambda value: _key(seed, source, value))
            key = _key(seed, source, item)
            identity = f'finevideo-{source}-activity-aux-{name}-{key[:16]}'
            if identity in ids:
                raise ValueError('derived QA identity collision')
            ids.add(identity)
            start, end = item['evidence_interval']
            question = f'Describe the visible activity between {start:.3f} and {end:.3f} seconds in the video.'
            rows.append({**{k: record[k] for k in SOURCE_FIELDS}, 'id': identity,
                         'question': question, 'answer': item['annotation_text'].strip(),
                         'endpoint_rule': 'actual_full_video_container_end',
                         'evidence_intervals': [[start, end]], 'evidence_status': 'annotation_interval_only',
                         'memory_necessity_verified': False, 'visual_grounding_verified': False,
                         'label_provenance': 'FineVideo timed activity caption, derived auxiliary question',
                         'supervision_type': 'timed_activity_caption_auxiliary', 'age_bin': name,
                         'question_has_target_interval': True,
                         'annotation': {'scene_id': item['scene_id'], 'activity_index': item['index']}})
            with_aux.add(source)
            if name.startswith('history_'):
                with_history.add(source)
    return rows, {'input_sources': len(source_ids), 'sources_with_aux': len(with_aux),
                  'sources_with_historical_aux': len(with_history), 'derived_QA': len(rows),
                  'by_age_bin': dict(Counter(row['age_bin'] for row in rows)), 'exclusions': dict(exclusions),
                  'seed': seed, 'filter_version': 'v2_visual_review8',
                  'maximum_QA_per_source': len(BINS), 'selection_uses_model_scores': False,
                  'memory_necessity_verified': False, 'visual_grounding_verified': False,
                  'scope': 'Time-indexed weak caption auxiliary supervision; not official or verified historical QA.'}


def mixed_training_sources(rows):
    """Validate an explicitly mixed native/weak-activity manifest, preserving metadata.

    This is a separate profile: the original native-only parser continues to
    refuse evidence-labelled rows. Source ordering matches the original reader.
    """
    groups, owners, identities = {}, {}, set()
    for row in rows:
        if (row.get('split') != 'candidate_train_scale'
                or row.get('endpoint_rule') != 'actual_full_video_container_end'
                or row.get('memory_necessity_verified') is not False or 'options' in row):
            raise ValueError('mixed profile requires declared weak training endpoint QA')
        if (any(k not in row for k in SOURCE_FIELDS)
                or not _finite(row['query_time']) or row['query_time'] <= 0
                or any(not isinstance(row.get(k), str) or not row[k].strip()
                       for k in ('id', 'question', 'answer', 'source_id', 'source_group_id',
                                 'video', 'video_sha256', 'metadata', 'metadata_sha256'))):
            raise ValueError('valid source identity, endpoint and free-text QA required')
        if row['id'] in identities:
            raise ValueError('duplicate QA identity')
        identities.add(row['id'])
        if row.get('supervision_type') == 'timed_activity_caption_auxiliary':
            intervals = row.get('evidence_intervals')
            if (not isinstance(intervals, list) or len(intervals) != 1
                    or not isinstance(intervals[0], list) or len(intervals[0]) != 2
                    or not all(_finite(x) for x in intervals[0])
                    or not 0 <= intervals[0][0] < intervals[0][1] <= row['query_time']):
                raise ValueError('auxiliary row has invalid/future evidence')
            if (row.get('visual_grounding_verified') is not False
                    or row.get('evidence_status') != 'annotation_interval_only'
                    or row.get('question_has_target_interval') is not True
                    or row.get('label_provenance') != 'FineVideo timed activity caption, derived auxiliary question'):
                raise ValueError('auxiliary row must retain weak time-indexed provenance')
            start, end = intervals[0]
            expected = f'Describe the visible activity between {start:.3f} and {end:.3f} seconds in the video.'
            if row['question'] != expected:
                raise ValueError('unexpected auxiliary question template')
            age = row['query_time'] - end
            allowed = [name for name, low, high in BINS if low <= age < high
                       or name == 'current_0_8' and age == high]
            if row.get('age_bin') not in allowed:
                raise ValueError('declared evidence age differs')
            steps = row.get('evidence_sampled_steps')
            if (not isinstance(steps, list) or not steps or any(type(v) is not int or v < 0 for v in steps)
                    or steps != sorted(set(steps))):
                raise ValueError('explicit sampled evidence coverage required')
        elif (row.get('supervision_type') is not None or row.get('evidence_intervals') is not None
              or row.get('label_provenance') != 'FineVideo native qAndA'):
            raise ValueError('unrecognized native/auxiliary supervision provenance')
        source, group = row['source_id'], row['source_group_id']
        if group in owners and owners[group] != source:
            raise ValueError('one source per metadata group required')
        owners[group] = source
        siblings = groups.setdefault(source, [])
        if siblings and any(row[k] != siblings[0][k] for k in SOURCE_FIELDS):
            raise ValueError('source media/endpoint differs between questions')
        siblings.append(row)
    if len(groups) < 2:
        raise ValueError('at least two source groups required')
    ordered = sorted(groups, key=lambda key: (groups[key][0]['query_time'], key))
    first, last = ordered[0], ordered[-1]
    remainder = sorted(set(ordered) - {first, last}, key=lambda key: hashlib.sha256(
        ('TRACEVL_ENDPOINT_READER_ORDER_V1_20261127:' + key).encode()).hexdigest())
    return [sorted(groups[key], key=lambda row: row['id']) for key in [first, last, *remainder]]

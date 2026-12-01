"""Lossless score-array references for completed experiment prediction archives.

Schema ``prediction-npz-v2-score-reference`` keeps every original NPY member
except score_pmf.npy byte-for-byte. Three reserved scalar-string NPY members add:
  __archive_schema__: schema name;
  __array_sha256__: JSON mapping of ORIGINAL logical array keys to SHA256 of
      their complete original NPY member bytes (including dtype/shape header);
  __score_pmf_reference__: JSON {archive: relative filename, array: "pmf",
      npy_sha256: original score_pmf.npy hash}.
The referenced PMF must be in the same prediction directory, and its complete
NPY bytes must equal the removed score member. A randomized archive normally
references its own PMF; deterministic duplicates may reference its randomized
partner. Thus every original array reconstructs exactly, including dtype/shape.

Use ``with load_prediction_archive(path) as archive`` in place of np.load for
score-aware consumers. archive.files exposes the original logical array keys;
access verifies member hashes, and archive.verify() verifies every logical array.
Legacy np.load still reads unchanged pmf/y/z/metadata arrays, but must use this
loader to access a compacted score_pmf. No executable/pickled objects are loaded.

CLI defaults to a dry run and only considers completed per-job CSVs with valid
checkpoint manifests. Example, from rebuttal_experiments:
  python -m paperrepro.revised.prediction_archives --roots results/rr9t_revision \
      results/rr9t_author_comparison --apply --only-if-free-below-gib 12
Training/evaluation code is not changed. Existing CSV/archive paths are retained.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone
import zipfile

import numpy as np
import pandas as pd

SCHEMA = 'prediction-npz-v2-score-reference'
RESERVED = {'__archive_schema__', '__array_sha256__', '__score_pmf_reference__'}
BASE = Path(__file__).resolve().parents[2]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for data in iter(lambda: source.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def npy_bytes(value):
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=False)
    return stream.getvalue()


def read_npy(raw):
    return np.load(io.BytesIO(raw), allow_pickle=False)


def resolve_path(value):
    path = Path(value)
    return path.resolve() if path.exists() else (BASE / path).resolve()


class PredictionArchive:
    """Lazy original-array view with integrity-checked score-reference resolution."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._zip = zipfile.ZipFile(self.path)
        self._cache = {}
        keys = [name[:-4] for name in self._zip.namelist() if name.endswith('.npy')]
        self._hashes, self._reference = {}, None
        try:
            if '__archive_schema__' in keys:
                schema = str(read_npy(self._zip.read('__archive_schema__.npy')))
                if schema != SCHEMA:
                    raise ValueError(f'Unknown prediction archive schema: {schema}')
                self._hashes = json.loads(str(read_npy(self._zip.read('__array_sha256__.npy'))))
                self._reference = json.loads(str(read_npy(self._zip.read('__score_pmf_reference__.npy'))))
                if 'score_pmf' in keys or 'score_pmf' not in self._hashes:
                    raise ValueError('Invalid score-reference member inventory')
                self.files = list(self._hashes)
                if set(keys) != (set(self.files) - {'score_pmf'}) | RESERVED:
                    raise ValueError('Prediction archive member inventory differs from integrity manifest')
            elif RESERVED.intersection(keys):
                raise ValueError('Incomplete prediction archive schema metadata')
            else:
                self.files = keys
        except Exception:
            self._zip.close()
            raise

    def _raw(self, key):
        if key not in self.files:
            raise KeyError(key)
        if key == 'score_pmf' and self._reference is not None:
            ref = self._reference
            name = Path(ref['archive'])
            if name.is_absolute() or len(name.parts) != 1 or name.name in ('.', '..') or ref.get('array') != 'pmf':
                raise ValueError('Score reference must name a same-directory PMF archive')
            target = self.path.parent / name
            if target.resolve().parent != self.path.parent:
                raise ValueError('Score reference escapes the prediction directory')
            if target.resolve() == self.path:
                raw = self._zip.read('pmf.npy')
            else:
                with zipfile.ZipFile(target) as referenced:
                    raw = referenced.read('pmf.npy')
            if sha256(raw) != ref['npy_sha256']:
                raise ValueError(f'Score reference hash mismatch: {target}')
        else:
            raw = self._zip.read(key + '.npy')
        if self._hashes and sha256(raw) != self._hashes[key]:
            raise ValueError(f'Prediction member hash mismatch: {self.path}:{key}')
        return raw

    def __getitem__(self, key):
        if key not in self._cache:
            self._cache[key] = read_npy(self._raw(key))
        return self._cache[key]

    def __contains__(self, key):
        return key in self.files

    def verify(self):
        for key in self.files:
            self[key]
        return {key: sha256(self._raw(key)) for key in self.files}

    def close(self):
        self._zip.close()
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load_prediction_archive(path):
    return PredictionArchive(path)


def compact_archive(path, reference_path, *, apply=False, before_replace=None):
    """Replace score_pmf only after exact NPY/array equality, then verify all arrays.

    The CLI caller additionally establishes that the owning job is complete.
    Replacement is atomic and cancelled if the archive/job changes during checks.
    Multiply-linked files are skipped: replacement would retain the old inode
    through another link and could increase total disk usage.
    """
    path, reference_path = Path(path).resolve(), Path(reference_path).resolve()
    if path.parent != reference_path.parent:
        raise ValueError('Reference must be in the same predictions directory')

    def linked_archive_skip():
        links = path.stat().st_nlink
        if links > 1:
            return {'path': str(path), 'status': 'skipped_multiple_links',
                    'reason': 'Other hard links would retain the original inode after replacement',
                    'link_count': links, 'saved_bytes': 0}
        return None

    skipped = linked_archive_skip()
    if skipped is not None:
        return skipped
    before = file_hash(path)
    old_size = path.stat().st_size
    with zipfile.ZipFile(path) as source:
        infos = source.infolist()
        names = {item.filename for item in infos}
        if '__archive_schema__.npy' in names:
            with load_prediction_archive(path) as existing:
                existing.verify()
            return {'path': str(path), 'status': 'already_compacted', 'saved_bytes': 0}
        if 'score_pmf.npy' not in names:
            return {'path': str(path), 'status': 'no_score_array', 'saved_bytes': 0}
        raw = {item.filename: source.read(item.filename) for item in infos}
        compressed_score_bytes = source.getinfo('score_pmf.npy').compress_size
    if any(not name.endswith('.npy') or name[:-4] in RESERVED for name in raw):
        raise ValueError('Unexpected original prediction archive members')
    with zipfile.ZipFile(reference_path) as target:
        target_raw = {key: target.read(key + '.npy') for key in ('pmf', 'y', 'z', 'metadata')}
    source_meta = json.loads(str(read_npy(raw['metadata.npy'])))
    target_meta = json.loads(str(read_npy(target_raw['metadata'])))
    if target_meta.get('policy') != 'randomized' or any(source_meta.get(key) != target_meta.get(key)
            for key in ('dataset', 'method', 'lambda', 'fold', 'split')):
        raise ValueError('Reference is not the matching randomized policy archive')
    if raw['y.npy'] != target_raw['y'] or raw['z.npy'] != target_raw['z']:
        raise ValueError('Reference labels/groups differ from the source archive')
    # Byte equality includes dtype, shape and every stored probability bit. It is
    # intentionally stricter than approximate probability equality.
    score = read_npy(raw['score_pmf.npy'])
    target_pmf = read_npy(target_raw['pmf'])
    if raw['score_pmf.npy'] != target_raw['pmf'] or not np.array_equal(score, target_pmf, equal_nan=True):
        return {'path': str(path), 'status': 'score_not_identical', 'saved_bytes': 0}
    original_hashes = {name[:-4]: sha256(data) for name, data in raw.items()}
    ref = {'archive': reference_path.name, 'array': 'pmf', 'npy_sha256': original_hashes['score_pmf']}
    record = {'path': str(path), 'reference': ref, 'schema': SCHEMA,
              'original_file_sha256': before, 'original_bytes': old_size,
              'duplicate_compressed_bytes': compressed_score_bytes,
              'original_array_sha256': original_hashes}
    if not apply:
        return dict(record, status='eligible', saved_bytes=0)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.compact.tmp', dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as dest:
            for item in infos:
                if item.filename != 'score_pmf.npy':
                    dest.writestr(item, raw[item.filename])
            additions = {'__archive_schema__': SCHEMA,
                         '__array_sha256__': json.dumps(original_hashes, sort_keys=True),
                         '__score_pmf_reference__': json.dumps(ref, sort_keys=True)}
            for key, value in additions.items():
                dest.writestr(key + '.npy', npy_bytes(np.asarray(value)))
        with load_prediction_archive(temp) as reconstructed:
            if set(reconstructed.files) != set(original_hashes):
                raise ValueError('Compaction changes the logical array inventory')
            if reconstructed.verify() != original_hashes:
                raise ValueError('Reconstructed array hashes differ after compaction')
            for key in reconstructed.files:
                original = read_npy(raw[key + '.npy'])
                actual = reconstructed[key]
                if original.dtype != actual.dtype or original.shape != actual.shape or not np.array_equal(original, actual, equal_nan=True if original.dtype.kind in 'fc' else False):
                    raise ValueError(f'Reconstructed array differs after compaction: {key}')
        with zipfile.ZipFile(temp) as verified:
            for key in ('pmf', 'y', 'z', 'metadata'):
                if verified.read(key + '.npy') != raw[key + '.npy']:
                    raise ValueError(f'Primary NPY member changed: {key}')
        if temp.stat().st_size >= old_size:
            return dict(record, status='no_net_savings', saved_bytes=0)
        if before_replace:
            before_replace()
        if file_hash(path) != before:
            raise ValueError('Source archive changed during compaction')
        with zipfile.ZipFile(reference_path) as target:
            if sha256(target.read('pmf.npy')) != ref['npy_sha256']:
                raise ValueError('Referenced PMF changed during compaction')
        final_hash = file_hash(temp)
        final_size = temp.stat().st_size
        # A publisher may have added a staging link since the initial check.
        skipped = linked_archive_skip()
        if skipped is not None:
            return skipped
        os.replace(temp, path)
        return dict(record, status='compacted', compacted_file_sha256=final_hash,
                    compacted_bytes=final_size, saved_bytes=old_size-final_size)
    finally:
        temp.unlink(missing_ok=True)


def checkpoint_complete(path, seen=None):
    """Require completed fitted models (or a valid alias/constant), never load them."""
    path = Path(path).resolve()
    seen = set() if seen is None else set(seen)
    if path in seen:
        raise ValueError('Checkpoint alias cycle')
    seen.add(path)
    payload = json.loads(path.read_text())
    models = payload.get('models', [])
    for model in models:
        for field, checksum in [('pickle', 'pickle_sha256'), ('parameter_csv', 'csv_sha256')]:
            artifact = path.parent / model[field]
            if file_hash(artifact) != model[checksum]:
                raise ValueError(f'Checkpoint file is incomplete or changed: {artifact}')
    if not models:
        if payload.get('alias_checkpoint'):
            checkpoint_complete(path.parent / payload['alias_checkpoint'], seen)
        elif payload.get('constant_probabilities'):
            values = np.asarray(payload['constant_probabilities'], dtype=float)
            if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1):
                raise ValueError('Invalid constant policy')
        else:
            raise ValueError('No completed inference checkpoint')


def job_archives(csv_path):
    frame = pd.read_csv(csv_path)
    required = {'dataset', 'method', 'lambda', 'fold', 'policy', 'split', 'prediction_archive', 'checkpoint_manifest'}
    if not len(frame) or not required <= set(frame.columns) or frame.prediction_archive.isna().any():
        raise ValueError('Incomplete job result CSV')
    expected = (csv_path.parent / 'checkpoints' / csv_path.stem / 'manifest.json').resolve()
    if set(frame.checkpoint_manifest.map(resolve_path)) != {expected}:
        raise ValueError('Job checkpoint manifest does not match its CSV')
    for _, group in frame.groupby(['dataset', 'method', 'lambda', 'fold', 'policy'], dropna=False):
        if len(group) != 2 or set(group.split) != {'val', 'test'}:
            raise ValueError('Job has unpaired validation/test rows')
    if not all(resolve_path(value).exists() for value in frame.prediction_archive):
        raise ValueError('Job has missing prediction archives')
    checkpoint_complete(expected)
    stamps = {path: (path.stat().st_mtime_ns, path.stat().st_size, file_hash(path)) for path in (csv_path, expected)}
    def unchanged():
        for path, (mtime, size, sha) in stamps.items():
            stat = path.stat()
            if stat.st_mtime_ns != mtime or stat.st_size != size or file_hash(path) != sha:
                raise ValueError('Completed job changed while compaction was being prepared')
    candidates = []
    for _, row in frame.iterrows():
        source = resolve_path(row.prediction_archive)
        with zipfile.ZipFile(source) as archive:
            if 'score_pmf.npy' not in archive.namelist():
                continue
        if row.policy == 'randomized':
            reference = source
        else:
            method = 'ThresholdOptimizer' if row.method == 'ThresholdOptimizer (deterministic)' else row.method
            match = frame[(frame.policy == 'randomized') & (frame.method == method)
                          & (frame['fold'] == row['fold']) & (frame['split'] == row['split'])]
            match = match[match['lambda'].isna()] if pd.isna(row['lambda']) else match[match['lambda'] == row['lambda']]
            if len(match) != 1:
                continue
            reference = resolve_path(match.prediction_archive.iloc[0])
        candidates.append((source, reference, unchanged))
    return candidates


def _compact_completed_jobs(roots, *, apply=False, only_if_free_below_gib=None, max_archives=None, output_dir=None, datasets=None):
    roots = [Path(path).resolve() for path in roots]
    output = Path(output_dir).resolve() if output_dir else roots[0] / 'archive_compaction'
    output.mkdir(parents=True, exist_ok=True)
    free_before = shutil.disk_usage(roots[0]).free
    if only_if_free_below_gib is not None and free_before >= only_if_free_below_gib * 2**30:
        result = {'status': 'not_needed', 'free_bytes': free_before, 'threshold_gib': only_if_free_below_gib}
        print(json.dumps(result), flush=True)
        return result
    counts, saved, eligible_bytes, failures, count = {}, 0, 0, [], 0
    events = output / ('events.jsonl' if apply else 'dry_run_events.jsonl')
    with events.open('a') as log:
        for root in roots:
            jobs = sorted(root.glob('*/runs/*/fold*/*.csv'))
            if datasets:
                jobs = [job for job in jobs if job.relative_to(root).parts[0] in datasets]
            for job in jobs:
                try:
                    candidates = job_archives(job)
                    for source, reference, unchanged in candidates:
                        result = compact_archive(source, reference, apply=apply, before_replace=unchanged)
                        result.update(job_csv=str(job), utc=datetime.now(timezone.utc).isoformat())
                        log.write(json.dumps(result, sort_keys=True) + '\n'); log.flush()
                        counts[result['status']] = counts.get(result['status'], 0) + 1
                        saved += result.get('saved_bytes', 0)
                        eligible_bytes += result.get('duplicate_compressed_bytes', 0)
                        count += 1
                        if max_archives is not None and count >= max_archives:
                            break
                    if max_archives is not None and count >= max_archives:
                        break
                except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                    failures.append({'job_csv': str(job), 'reason': f'{type(exc).__name__}: {exc}'})
            if max_archives is not None and count >= max_archives:
                break
    summary = {'status': 'complete', 'apply': apply, 'schema': SCHEMA, 'counts': counts,
               'saved_bytes': saved, 'eligible_duplicate_compressed_bytes': eligible_bytes,
               'free_before_bytes': free_before, 'free_after_bytes': shutil.disk_usage(roots[0]).free,
               'skipped_incomplete_or_changed_jobs': failures, 'events': str(events),
               'finished_utc': datetime.now(timezone.utc).isoformat()}
    (output / 'latest_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return summary


def compact_completed_jobs(roots, **kwargs):
    """Serialize periodic compaction attempts; training never acquires this lock."""
    roots = list(roots)
    output = Path(kwargs.get('output_dir') or (Path(roots[0]) / 'archive_compaction')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.compaction.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'already_running'}
        return _compact_completed_jobs(roots, **kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--roots', nargs='+', default=['results/rr9t_revision', 'results/rr9t_author_comparison'])
    parser.add_argument('--apply', action='store_true', help='Atomically replace verified duplicate archives; default is dry-run')
    parser.add_argument('--only-if-free-below-gib', type=float)
    parser.add_argument('--max-archives', type=int)
    parser.add_argument('--output-dir')
    parser.add_argument('--datasets', nargs='+', help='Optionally restrict to these dataset directory names')
    args = parser.parse_args()
    compact_completed_jobs(args.roots, apply=args.apply, only_if_free_below_gib=args.only_if_free_below_gib,
                           max_archives=args.max_archives, output_dir=args.output_dir, datasets=args.datasets)

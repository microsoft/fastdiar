# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import heapq
from array import array
from collections.abc import Iterator

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    from fastdiar._median_kernel import add_heap as _add_heap
except ImportError:
    _add_heap = None


class _RunningMedian:
    """Exact per-dimension median of a growing set of vectors.

    Every dimension keeps its lower half in a max-heap and its upper half in a
    min-heap, so adding a vector costs O(d log n) instead of a new median over
    all n vectors (O(d n), which makes a whole stream quadratic). :meth:`value`
    equals ``np.median(vectors, axis=0)`` exactly.

    When the optional Cython kernel is built and ``dtype`` is ``float32``,
    heaps are stored in contiguous ``float32`` arrays rather than Python floats.
    """

    def __init__(self, dim: int, dtype) -> None:
        self.dtype = np.dtype(dtype)
        self._dim = int(dim)
        self._native = _add_heap is not None and self.dtype == np.float32
        if self._native:
            self._lower = np.empty((8, self._dim), dtype=np.float32)
            self._upper = np.empty((8, self._dim), dtype=np.float32)
        else:
            self._lower = [[] for _ in range(self._dim)]  # negated values: max-heaps
            self._upper = [[] for _ in range(self._dim)]
        self.count = 0

    def add(self, vec: np.ndarray) -> None:
        if self._native:
            row = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(-1))
            if row.size != self._dim:
                raise ValueError("median vector dimension changed")
            if not np.isfinite(row).all():
                raise ValueError("median vector must be finite")
            half = self.count // 2
            if half == len(self._lower):
                lower = np.empty((half * 2, self._dim), dtype=np.float32)
                upper = np.empty_like(lower)
                lower[:half] = self._lower
                upper[:half] = self._upper
                self._lower, self._upper = lower, upper
            _add_heap(self._lower, self._upper, row, self.count)
            self.count += 1
            return

        for x, lower, upper in zip(vec.tolist(), self._lower, self._upper, strict=True):
            if not lower or x <= -lower[0]:
                heapq.heappush(lower, -x)
            else:
                heapq.heappush(upper, x)
            if len(lower) > len(upper) + 1:
                heapq.heappush(upper, -heapq.heappop(lower))
            elif len(upper) > len(lower):
                heapq.heappush(lower, -heapq.heappop(upper))
        self.count += 1

    def value(self) -> np.ndarray:
        if self.count <= 0:
            return np.zeros(self._dim, dtype=self.dtype)
        if self._native:
            if self.count % 2:
                return self._lower[0].astype(self.dtype)
            median = np.mean(np.stack([self._lower[0], self._upper[0]]), axis=0)
            return np.asarray(median, dtype=self.dtype)
        lower = np.array([-heap[0] for heap in self._lower], dtype=self.dtype)
        if self.count % 2:
            return lower
        upper = np.array([heap[0] for heap in self._upper], dtype=self.dtype)
        return np.mean(np.stack([lower, upper]), axis=0)  # np.median's arithmetic


class OnlineClustering:
    """Confidence-gated online clustering of per-frame speaker embeddings.

    A speech frame is confident once its look-back similarity ``e_t . e_{t-delay_frames}``
    reaches ``confidence``; confident frames become cluster anchors and label
    the pending frames that are leaving the window. The output lags the input
    by a *fixed* ``max_delay_sec``: frame ``t`` is emitted when frame
    ``t + max_delay_frames`` arrives, no earlier and no later. The frames in
    between are the self-correction window -- while they wait they can still
    inherit the label of a later confident frame or be relabeled by an online
    cluster merge, and only the label they hold when they leave the window is
    emitted.

    A frame that reaches the end of the window still unassigned has run out of
    context, so a decision is forced for it: non-speech (per the VAD label) is
    emitted as silence, and speech goes to the closest cluster by cosine
    similarity to the cluster medians, with no threshold to pass. Forced frames
    stay out of ``medians``, so they never become cluster anchors and a wrong
    guess does not drag a centroid along.
    """

    def __init__(
        self,
        delay_frames: int = 10,
        clust_th: float = 0.4,
        merge_th: float = 0.8,
        confidence: float = 0.8,
        sec_per_frame: float = 0.08,
        min_speech_sec: float = 2.0,
        post_process: bool = False,
        online_merge: bool = True,
        max_delay_sec: float = 0.96,
    ):
        self.delay_frames = delay_frames
        self.clust_th = clust_th
        self.merge_th = merge_th
        self.confidence = confidence
        self.sec_per_frame = sec_per_frame
        self.min_speech_sec = min_speech_sec
        self.post_process = post_process
        self.online_merge = online_merge
        # fixed output lag, in frames
        self.max_delay_frames = round(max_delay_sec / sec_per_frame)

        self.embeddings = np.empty((0, 0), dtype=np.float32)
        self.vad_labels = _BoolList()
        self.clusters = _IndexLists()
        self.speech_clusters = _IndexLists()
        self.frame_labels = _FrameLabels()  # frame id -> cluster id, None for silence
        self.medians = _AnchorLists()  # per cluster: anchor frame ids, None once merged away
        self.unprocessed = []
        self.next_frame = 0  # next frame id to emit
        self._buffer = None  # growing backing store of `embeddings`
        self._median_cache = {}  # cluster id -> [running median of its anchors, unit median]

    def process_file(self, embs, vad_labels):
        starts = np.arange(0, len(embs) * self.sec_per_frame, self.sec_per_frame)
        ends = starts + self.sec_per_frame
        for emb, vad_label in zip(embs, vad_labels, strict=True):
            for _ in self.fit(emb, vad_label):
                pass
        for _ in self.finalize():
            pass

        if not self.speech_clusters:
            return []

        # merge subclusters
        if self.post_process and len(self.speech_clusters) > 1:
            self.merge_subclusters()

        blocks = []
        # clusters to time segments
        for lbl, indices in self.speech_clusters.items():
            idx = np.array(indices)
            if len(idx) == 0:
                continue

            speech_starts = starts[idx]
            speech_ends = ends[idx]
            speech_duration = sum(speech_ends - speech_starts)

            if self.post_process and speech_duration < self.min_speech_sec:
                continue

            blocks.append(
                np.stack([speech_starts, speech_ends, np.full(len(speech_starts), lbl)], axis=1)
            )

        return blocks

    def merge_subclusters(self):
        """Offline pass: merge similar speech clusters and relabel their frames."""
        groups = self._similar_speech_groups()
        if not groups:
            return

        merged_speech_clusters = _IndexLists()
        for lbl, group in groups.items():
            merged_speech_clusters[int(lbl)] = [
                idx for cur_lbl in group for idx in self.speech_clusters[cur_lbl]
            ]
        self.speech_clusters = merged_speech_clusters

        for lbl, indices in merged_speech_clusters.items():
            for idx in indices:
                self.frame_labels[idx] = lbl

    def labels(self) -> Iterator[tuple[int, int | None]]:
        """Current label of every already assigned frame, in frame order."""
        for idx in range(len(self.embeddings)):
            if idx in self.frame_labels:
                yield idx, self.frame_labels[idx]

    def similarity(self, idx: int, cluster: int) -> float:
        """Cosine similarity of frame ``idx`` to the median of ``cluster`` (NaN once merged)."""
        ids, medians = self._cluster_medians()
        if cluster not in ids:
            return float("nan")
        return float(self.embeddings[idx] @ medians[ids.index(cluster)])

    def fit(self, emb, vad_label) -> Iterator[tuple[int, int | None]]:
        """Consume one frame, yield ``(frame_id, cluster_id)`` for finalized frames.

        Output lags the input by exactly ``max_delay_frames``: every frame is
        held for the full window, which is what makes the self-corrections
        inside it possible. Silence frames are yielded as ``(frame_id, None)``.
        """
        i = len(self.embeddings)
        self._append(emb)
        self.vad_labels.append(vad_label)

        self._assign(i)
        self._force_assign(i)
        yield from self._emit(i - self.max_delay_frames)

    def finalize(self) -> Iterator[tuple[int, int | None]]:
        """Flush the frames still pending at end-of-stream.

        Remaining speech frames go to their most similar cluster (silence is
        dropped); if no cluster exists yet the frames are ignored.
        """
        pending = self.unprocessed
        self.unprocessed = []

        ids, medians = self._cluster_medians()
        if pending and ids:
            for idx in pending:
                if not self.vad_labels[idx]:
                    self.frame_labels[idx] = None
                    continue
                c = ids[int(np.argmax(self.embeddings[idx] @ medians.T))]
                self.clusters[c].append(idx)
                self.speech_clusters.setdefault(c, []).append(idx)
                self.frame_labels[idx] = c

        yield from self._emit(len(self.embeddings) - 1)

    def _assign(self, i):
        # warm-up: no look-back available yet
        if i < self.delay_frames:
            self.unprocessed.append(i)
            return

        # silence is never an anchor: it would open, or pull, a cluster with no speaker
        emb = self.embeddings[i]
        if not self.vad_labels[i] or emb @ self.embeddings[i - self.delay_frames] < self.confidence:
            self.unprocessed.append(i)
            return

        # compare with current clusters
        c = len(self.medians)  # default: open a new cluster
        ids, medians = self._cluster_medians()
        if ids:
            sims = emb @ medians.T
            best = int(np.argmax(sims))
            if sims[best] >= self.clust_th:
                c = ids[best]

        # delayed assignment: frames inside the window always stay pending
        cutoff = i - self.max_delay_frames
        ready = [idx for idx in self.unprocessed if idx <= cutoff]
        self.unprocessed = [idx for idx in self.unprocessed if idx > cutoff]
        self.unprocessed.append(i)

        if c == len(self.medians):
            # new cluster
            self.clusters[c] = ready
            self.medians.append([i])
        else:
            # existing cluster
            self.clusters[c].extend(ready)
            self.medians[c].append(i)

        # vad filtering
        speech_indices = []
        for idx in ready:
            if self.vad_labels[idx]:
                speech_indices.append(idx)
                self.frame_labels[idx] = c
            else:
                self.frame_labels[idx] = None

        new_speech_cluster = False
        if len(speech_indices) > 0:
            if c in self.speech_clusters:
                self.speech_clusters[c].extend(speech_indices)
            else:
                self.speech_clusters[c] = speech_indices
                new_speech_cluster = True

        # merge speech clusters
        if self.online_merge and not self.post_process and new_speech_cluster:
            self._merge_speech_clusters()

    def _force_assign(self, i):
        """Empty the self-correction window: decide the frames leaving it.

        Whatever is still pending ``max_delay_frames`` back never passed the
        confidence gate and has no context left to wait for, so a label is
        forced (see the class docstring). Forced frames join ``clusters`` and
        ``speech_clusters`` but never ``medians``, so they do not become anchors
        of the cluster they were guessed into.
        """
        cutoff = i - self.max_delay_frames
        if cutoff < 0 or not self.unprocessed:
            return
        ready = [idx for idx in self.unprocessed if idx <= cutoff]
        if not ready:
            return
        self.unprocessed = [idx for idx in self.unprocessed if idx > cutoff]

        new_speech_cluster = False
        for idx in ready:
            # vad filtering: no speech, no speaker
            if not self.vad_labels[idx]:
                self.frame_labels[idx] = None
                continue

            c = self._nearest_cluster(idx)
            self.clusters[c].append(idx)
            if c in self.speech_clusters:
                self.speech_clusters[c].append(idx)
            else:
                self.speech_clusters[c] = [idx]
                new_speech_cluster = True
            self.frame_labels[idx] = c

        # merge speech clusters
        if self.online_merge and not self.post_process and new_speech_cluster:
            self._merge_speech_clusters()

    def _nearest_cluster(self, idx):
        """Closest cluster to frame ``idx``, opening one when there is none."""
        # unconditionally: no clust_th to pass
        ids, medians = self._cluster_medians()
        if ids:
            return ids[int(np.argmax(self.embeddings[idx] @ medians.T))]

        c = len(self.medians)
        self.clusters[c] = []
        self.medians.append([idx])
        return c

    def _merge_speech_clusters(self):
        for group in self._similar_speech_groups().values():
            if len(group) == 1:
                continue
            new_lbl = min(group)
            for lbl in group:
                if lbl == new_lbl:
                    continue
                # relabel the moved frames: already emitted ones keep the old id,
                # pending ones are emitted with the merged id
                for idx in self.speech_clusters[lbl]:
                    self.frame_labels[idx] = new_lbl
                self.speech_clusters[new_lbl].extend(self.speech_clusters[lbl])
                self.speech_clusters[lbl] = []

                # fuse the cluster state, otherwise the merged id keeps attracting
                # frames and the merge has no effect downstream
                self.clusters[new_lbl].extend(self.clusters[lbl])
                self.clusters[lbl] = []
                self.medians[new_lbl].extend(self.medians[lbl])
                self.medians[lbl] = None
                self._median_cache.pop(lbl, None)

    def _similar_speech_groups(self):
        """Group non-empty speech clusters whose medians exceed ``merge_th``.

        Returns ``{component id: [cluster ids]}``, or ``{}`` when no pair is
        similar enough to merge.
        """
        clust_ids, speech_medians = [], []
        for lbl, indices in self.speech_clusters.items():
            if len(indices) == 0:
                continue
            clust_ids.append(lbl)
            speech_medians.append(
                np.median(self.embeddings[np.asarray(indices, dtype=np.int32)], axis=0)
            )
        if len(clust_ids) < 2:
            return {}

        speech_medians = np.asarray(speech_medians)
        speech_medians /= np.linalg.norm(speech_medians, axis=1, keepdims=True)
        sims = speech_medians @ speech_medians.T

        rows, cols = np.where(np.tril(sims, k=-1) > self.merge_th)
        if len(rows) == 0:
            return {}

        n = sims.shape[0]
        adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        _, labels = connected_components(adj, directed=False)

        groups = {}
        for cur_lbl, new_lbl in zip(clust_ids, labels, strict=True):
            groups.setdefault(new_lbl, []).append(cur_lbl)
        return groups

    def _append(self, emb):
        emb = np.asarray(emb)
        n = len(self.embeddings)
        if self._buffer is None:
            self._buffer = np.empty((16, emb.shape[0]), dtype=emb.dtype)
        elif n == len(self._buffer):
            grown = np.empty((2 * n, self._buffer.shape[1]), dtype=self._buffer.dtype)
            grown[:n] = self._buffer
            self._buffer = grown
        self._buffer[n] = emb
        self.embeddings = self._buffer[: n + 1]

    def _cluster_medians(self):
        """``(cluster ids, unit medians)`` of the clusters still alive."""
        ids, medians = [], []
        for c, idx in enumerate(self.medians):
            if idx is None:  # merged into another cluster
                continue
            cached = self._median_cache.get(c)
            if cached is None:
                running = _RunningMedian(self.embeddings.shape[1], self.embeddings.dtype)
                cached = self._median_cache[c] = [running, None]
            running = cached[0]
            if running.count != len(idx):
                # anchor lists only grow at the end (a merge extends them too)
                for i in idx[running.count :]:
                    running.add(self.embeddings[i])
                median = running.value()
                cached[1] = median / np.linalg.norm(median)
            ids.append(c)
            medians.append(cached[1])
        return ids, np.stack(medians) if medians else None

    def _emit(self, last_frame) -> Iterator[tuple[int, int | None]]:
        while self.next_frame <= last_frame and self.next_frame in self.frame_labels:
            yield self.next_frame, self.frame_labels[self.next_frame]
            self.next_frame += 1


class _BoolList:
    """Speech mask with list indexing. Storage is one bool per frame."""

    def __init__(self) -> None:
        self._values = np.zeros(0, dtype=np.bool_)
        self._size = 0

    def append(self, value) -> None:
        if len(self._values) == 0:
            self._values = np.empty(16, dtype=np.bool_)
        elif self._size == len(self._values):
            grown = np.empty(self._size * 2, dtype=np.bool_)
            grown[: self._size] = self._values[: self._size]
            self._values = grown
        self._values[self._size] = bool(value)
        self._size += 1

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index):
        view = self._values[: self._size]
        if isinstance(index, slice):
            return [bool(v) for v in view[index]]
        return bool(view[index])


class _FrameLabels:
    """Assigned frame labels. ``None`` is silence; missing frames are absent."""

    _ABSENT = np.int32(-2)
    _SILENCE = np.int32(-1)

    def __init__(self) -> None:
        self._values = np.full(0, self._ABSENT, dtype=np.int32)
        self._assigned = 0

    def _ensure(self, index: int) -> None:
        if index < 0:
            raise IndexError("frame index must be non-negative")
        if index < len(self._values):
            return
        grown = np.full(
            max(index + 1, max(16, len(self._values) * 2)),
            self._ABSENT,
            dtype=np.int32,
        )
        if self._values.size:
            grown[: len(self._values)] = self._values
        self._values = grown

    def __setitem__(self, index: int, value: int | None) -> None:
        idx = int(index)
        self._ensure(idx)
        previous = int(self._values[idx])
        stored = self._SILENCE if value is None else np.int32(value)
        if previous == int(self._ABSENT):
            self._assigned += 1
        self._values[idx] = stored

    def __getitem__(self, index: int) -> int | None:
        idx = int(index)
        if idx < 0 or idx >= len(self._values):
            raise KeyError(index)
        stored = int(self._values[idx])
        if stored == int(self._ABSENT):
            raise KeyError(index)
        return None if stored < 0 else stored

    def __contains__(self, index: object) -> bool:
        if not isinstance(index, int | np.integer):
            return False
        idx = int(index)
        return 0 <= idx < len(self._values) and int(self._values[idx]) != int(self._ABSENT)

    def get(self, index: int, default=None):
        return self[index] if index in self else default

    def __len__(self) -> int:
        return self._assigned

    def __iter__(self) -> Iterator[int]:
        absent = int(self._ABSENT)
        for idx in range(len(self._values)):
            if int(self._values[idx]) != absent:
                yield idx

    def keys(self) -> Iterator[int]:
        return iter(self)

    def values(self) -> Iterator[int | None]:
        absent = int(self._ABSENT)
        for idx in range(len(self._values)):
            stored = int(self._values[idx])
            if stored != absent:
                yield None if stored < 0 else stored

    def items(self) -> Iterator[tuple[int, int | None]]:
        absent = int(self._ABSENT)
        for idx in range(len(self._values)):
            stored = int(self._values[idx])
            if stored != absent:
                yield idx, (None if stored < 0 else stored)


class _Int32List:
    """Compact member ids with amortized append and zero-copy NumPy reads."""

    def __init__(self, values=()) -> None:
        self._values = array("i", (int(item) for item in values))

    def append(self, value: int) -> None:
        self._values.append(int(value))

    def extend(self, values) -> None:
        if isinstance(values, _Int32List):
            self._values.extend(values._values)
        else:
            self._values.extend(int(item) for item in values)

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index):
        value = self._values[index]
        if isinstance(index, slice):
            return list(value)
        return int(value)

    def __bool__(self) -> bool:
        return bool(self._values)

    def __array__(self, dtype=None, copy=None):
        values = np.frombuffer(self._values, dtype=np.int32)
        if dtype is not None and np.dtype(dtype) != values.dtype:
            if copy is False:
                raise ValueError("dtype conversion requires a copy")
            return values.astype(dtype)
        return values.copy() if copy else values


class _IndexLists(dict):
    """Dict of cluster id to int32 member lists, including empty lists."""

    def __setitem__(self, key, value) -> None:
        if not isinstance(value, _Int32List):
            value = _Int32List(value)
        super().__setitem__(key, value)

    def setdefault(self, key, default=()):
        if key not in self:
            self[key] = default
        return self[key]


class _AnchorLists(list):
    """Anchor ids per cluster. ``None`` means the cluster was merged away."""

    def __setitem__(self, index, value) -> None:
        if value is not None and not isinstance(value, _Int32List):
            value = _Int32List(value)
        super().__setitem__(index, value)

    def append(self, value) -> None:
        if value is not None and not isinstance(value, _Int32List):
            value = _Int32List(value)
        super().append(value)

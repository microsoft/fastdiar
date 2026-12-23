import math

import numpy as np

from fastdiar.clustering import OnlineClustering
from fastdiar.diarizer import StreamingDiarizer


def _make_diarizer() -> StreamingDiarizer:
    diarizer = object.__new__(StreamingDiarizer)
    diarizer.frame_shift = 0.08
    diarizer.post_process = False
    diarizer.on_frame = None
    diarizer.online = OnlineClustering(
        delay_frames=1,
        clust_th=0.9,
        merge_th=0.7,
        confidence=0.9,
        sec_per_frame=0.08,
        online_merge=True,
        post_process=False,
        max_delay_sec=0.08,
    )
    diarizer._open = None
    diarizer._open_frame = -1
    diarizer._speaker_of = {}
    diarizer._cluster_of = {}
    return diarizer


def test_similarity_uses_merged_frame_cluster_instead_of_stale_cluster_map():
    diarizer = _make_diarizer()
    vec_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)

    finalized: list[tuple[float, float, int]] = []
    # Cluster 0 anchors on vec_a, then cluster 1 opens on vec_b and merges into 0.
    for vec in (vec_a, vec_a, vec_a, vec_b, vec_b):
        for frame, cluster in diarizer.online.fit(vec, True):
            diarizer._emit_frame(frame, cluster, finalized)
    for frame, cluster in diarizer.online.finalize():
        diarizer._emit_frame(frame, cluster, finalized)

    assert diarizer.online.medians[1] is None
    # Emulate a stale speaker-to-cluster entry pointing at the merged cluster.
    diarizer._cluster_of[2] = 1

    sim = diarizer.similarity(3, 2)
    assert math.isfinite(sim)
    assert math.isclose(sim, float(vec_b @ vec_a), rel_tol=1e-5, abs_tol=1e-5)


def test_similarity_returns_nan_for_unknown_speaker_or_silence():
    diarizer = _make_diarizer()
    vec_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    list(diarizer.online.fit(vec_a, False))
    list(diarizer.online.finalize())

    assert math.isnan(diarizer.similarity(0, 99))
    assert math.isnan(diarizer.similarity(0, None))

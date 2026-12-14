import numpy as np
import pytest

from fastdiar.clustering import (
    OnlineClustering,
    _AnchorLists,
    _BoolList,
    _IndexLists,
    _Int32List,
)


def test_bool_list_indexing_slicing_and_growth():
    masks = _BoolList()
    expected = [bool(i % 3) for i in range(40)]
    for item in expected:
        masks.append(item)

    assert len(masks) == len(expected)
    assert list(masks) == expected
    assert masks[-1] is expected[-1]
    assert masks[5:12] == expected[5:12]
    with pytest.raises(IndexError):
        _ = masks[len(expected)]


def test_frame_labels_match_dict_contract():
    labels = OnlineClustering().frame_labels
    labels[0] = 3
    labels[2] = None
    labels[5] = 1

    assert len(labels) == 3
    assert 0 in labels and 1 not in labels and 99 not in labels and "0" not in labels
    assert labels[0] == 3
    assert labels[2] is None
    assert labels.get(1, "missing") == "missing"
    assert list(labels) == [0, 2, 5]
    assert list(labels.keys()) == [0, 2, 5]
    assert list(labels.values()) == [3, None, 1]
    assert dict(labels.items()) == {0: 3, 2: None, 5: 1}

    for missing in (-1, 1, 99):
        with pytest.raises(KeyError):
            _ = labels[missing]


def test_compact_indices_keep_merge_slice_and_zero_copy_numpy():
    values = _Int32List(range(65537))
    assert len(values) == 65537
    assert values[-1] == 65536
    assert values[-3:] == [65534, 65535, 65536]

    other = _Int32List([7, 8])
    other.extend(other)
    values.extend(other)
    assert values[-4:] == [7, 8, 7, 8]

    arr = np.asarray(other)
    assert arr.dtype == np.int32
    np.testing.assert_array_equal(arr, [7, 8, 7, 8])
    assert np.shares_memory(arr, np.asarray(other))
    assert not np.shares_memory(np.array(other, copy=True), arr)

    indices = _IndexLists()
    indices.setdefault(4, []).append(12)
    assert isinstance(indices[4], _Int32List)
    assert list(indices.setdefault(4, [99])) == [12]

    anchors = _AnchorLists()
    anchors.append([1, 2])
    anchors.append(None)
    assert isinstance(anchors[0], _Int32List)
    assert anchors[1] is None


@pytest.mark.parametrize("online_merge", [False, True])
@pytest.mark.parametrize("post_process", [False, True])
def test_online_clustering_end_to_end_preserves_invariants(online_merge, post_process):
    rng = np.random.default_rng(42)
    speakers = rng.standard_normal((3, 192)).astype(np.float32)
    speakers /= np.linalg.norm(speakers, axis=1, keepdims=True)

    embs = []
    vad = []
    for spk in (0, 1, 0, 2, 1):
        for _ in range(12):
            vec = speakers[spk] + 0.05 * rng.standard_normal(192).astype(np.float32)
            vec /= np.linalg.norm(vec)
            embs.append(vec)
            vad.append(True)
        for _ in range(3):
            embs.append(rng.standard_normal(192).astype(np.float32))
            vad.append(False)

    cluster = OnlineClustering(
        delay_frames=2,
        clust_th=0.45,
        merge_th=0.75,
        confidence=0.6,
        online_merge=online_merge,
        post_process=post_process,
    )
    blocks = cluster.process_file(embs, vad)
    assert blocks
    assert isinstance(cluster.speech_clusters, _IndexLists)
    assert len(cluster.vad_labels) == len(embs)
    assert len(cluster.frame_labels) == len(embs)
    for idx, is_speech in enumerate(vad):
        if not is_speech:
            assert cluster.frame_labels[idx] is None


def test_running_median_matches_numpy_in_native_and_fallback_modes(monkeypatch):
    import fastdiar.clustering as clustering_mod
    from fastdiar.clustering import _RunningMedian

    assert clustering_mod._add_heap is not None

    for use_native in (True, False):
        if not use_native:
            monkeypatch.setattr(clustering_mod, "_add_heap", None)
        for dim in (1, 7, 192):
            for order in ("random", "ascending", "descending", "ties"):
                rng = np.random.default_rng(91)
                vectors = rng.standard_normal((130, dim)).astype(np.float32)
                if order == "ascending":
                    vectors.sort(axis=0)
                elif order == "descending":
                    vectors = np.sort(vectors, axis=0)[::-1]
                elif order == "ties":
                    vectors = np.round(vectors)

                running = _RunningMedian(dim, np.float32)
                assert running._native is use_native
                assert np.array_equal(running.value(), np.zeros(dim, dtype=np.float32))
                for index, vector in enumerate(vectors, 1):
                    running.add(vector)
                    if index < 20 or index in (31, 32, 33, 63, 64, 65, 128, 129, 130):
                        np.testing.assert_array_equal(
                            running.value(), np.median(vectors[:index], axis=0)
                        )


def test_running_median_invalid_input_is_atomic_and_float64_uses_fallback():
    from fastdiar.clustering import _RunningMedian

    running = _RunningMedian(3, np.float32)
    running.add(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    snapshot = running.value()
    for invalid in ([1.0, 2.0], [np.nan, 2.0, 3.0], [1.0, np.inf, 3.0]):
        with pytest.raises(ValueError):
            running.add(invalid)
        assert running.count == 1
        np.testing.assert_array_equal(running.value(), snapshot)

    # Noncontiguous input works without mutating previous snapshots.
    running.add(np.arange(6, dtype=np.float32)[::2])
    np.testing.assert_array_equal(running.value(), [0.5, 2.0, 3.5])
    np.testing.assert_array_equal(snapshot, [1.0, 2.0, 3.0])

    # Non-float32 dtypes fall back to exact Python heapq without truncation.
    f64 = _RunningMedian(2, np.float64)
    assert not f64._native
    v = np.array([1.0 + 1e-12, 2.0 - 1e-12], dtype=np.float64)
    f64.add(v)
    np.testing.assert_array_equal(f64.value(), v)

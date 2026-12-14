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

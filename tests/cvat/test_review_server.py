"""Local review server: document storage and the dump handed to the sync."""

import importlib.util
import json

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("review_server", PROJECT_ROOT / "cvat" / "scripts" / "review" / "review_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


def test_put_then_list_round_trips_documents(tmp_path):
    store = server.DocStore(tmp_path)
    store.put("answers", "f3", {"frame_id": "f3", "done": True})
    store.put("answers", "f3", {"frame_id": "f3", "done": False})
    store.put("answers", "f10", {"frame_id": "f10", "done": True})
    docs = {d["id"]: d["data"] for d in store.list("answers")}
    assert docs == {"f3": {"frame_id": "f3", "done": False}, "f10": {"frame_id": "f10", "done": True}}
    assert store.list("overlaps") == []


@pytest.mark.parametrize("collection, doc_id", [("answers", "../x"), ("answers", "a/b"), ("other", "f1"), ("answers", "")])
def test_rejects_unknown_collections_and_unsafe_ids(tmp_path, collection, doc_id):
    with pytest.raises(ValueError):
        server.DocStore(tmp_path).put(collection, doc_id, {})


def test_concurrent_puts_of_one_document_do_not_fail(tmp_path):
    # The page can save one frame twice at once (debounced save + "done"); both writes must succeed.
    import threading
    store, errors = server.DocStore(tmp_path), []

    def writer(value: int) -> None:
        for _ in range(200):
            try:
                store.put("answers", "f0", {"v": value})
            except OSError as error:
                errors.append(error)

    threads = [threading.Thread(target=writer, args=(v,)) for v in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert store.list("answers")[0]["data"]["v"] in range(4)


def test_dump_has_the_sync_plan_shape(tmp_path):
    store = server.DocStore(tmp_path)
    store.put("answers", "f1", {"frame_id": "f1", "done": True, "boxes": {}})
    store.put("overlaps", "f1", {"frame_id": "f1", "choices": {"0-2": "a"}})
    store.put("sync", "request", {"at": 1.0, "done_frames": 1})
    dump = server.build_dump(store)
    assert dump == {"answers": {"f1": {"frame_id": "f1", "done": True, "boxes": {}}}, "overlaps": {"f1": {"0-2": "a"}}}
    json.dumps(dump)

from concurrent.futures import ThreadPoolExecutor

import pytest

from arena_assets.impl import fetch
from arena_assets.impl.fetch import Bucket, StoreError, fetch_database
from arena_assets.utils.logging import initialize


@pytest.fixture
def bucket(store):
    initialize(silent=True)
    store.buckets["bkt"] = {}
    return store


def downloads(store) -> list[str]:
    return [path.removeprefix("/bkt/") for method, path, _ in store.requests if method == "GET" and path != "/bkt/index.json"]


def test_files_land_under_destination(bucket, tmp_path):
    bucket.put("bkt", "assets/a/annotation.yaml", b"a: 1")
    bucket.put("bkt", "assets/a/model.obj", b"obj-data")
    fetch_database("bkt", ["assets/a"], str(tmp_path))
    assert (tmp_path / "assets/a/annotation.yaml").read_bytes() == b"a: 1"
    assert (tmp_path / "assets/a/model.obj").read_bytes() == b"obj-data"


def test_a_silent_store_fails_the_download(bucket, tmp_path, monkeypatch):
    bucket.put("bkt", "assets/a/model.obj", b"obj-data")
    bucket.silent.add("assets/a/model.obj")
    monkeypatch.setattr(fetch, "READ_TIMEOUT_S", 0.2)
    with pytest.raises(StoreError, match="sent nothing"):
        fetch_database("bkt", ["assets/a"], str(tmp_path))
    assert not (tmp_path / "assets/a/model.obj").exists()


def test_parallel_downloads_of_a_file_transfer_it_once(bucket, tmp_path):
    data = bytes(range(256)) * 4096
    bucket.put("bkt", "assets/a/model.obj", data)
    with ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(Bucket("bkt").download, "assets/a/model.obj", str(tmp_path / "model.obj")) for _ in range(8)]:
            future.result()
    assert (tmp_path / "model.obj").read_bytes() == data
    assert downloads(bucket) == ["assets/a/model.obj"]
    assert [path.name for path in tmp_path.glob("model.obj*")] == ["model.obj"]


def test_parallel_downloads_survive_each_other_finishing(bucket, tmp_path):
    names = [f"assets/a/{i}.obj" for i in range(60)]
    for name in names:
        bucket.put("bkt", name, b"x" * 64)
    with ThreadPoolExecutor(8) as pool:
        for name in names:
            for future in [pool.submit(Bucket("bkt").download, name, str(tmp_path / name)) for _ in range(8)]:
                future.result()
    assert sorted(downloads(bucket)) == sorted(names)
    assert sorted(path.name for path in (tmp_path / "assets/a").iterdir()) == sorted(name.rsplit("/", 1)[1] for name in names)


def test_folder_source_download_lands_without_the_folder(store, tmp_path):
    initialize(silent=True)
    store.put("arena-public", "worlds/w1/world.yaml", b"w")
    fetch_database("arena-public/worlds", ["w1"], str(tmp_path))
    assert (tmp_path / "w1/world.yaml").read_bytes() == b"w"


def test_absolute_blob_name_stays_contained(bucket, tmp_path):
    bucket.put("bkt", "/etc/passwd", b"pwned")
    fetch_database("bkt", [""], str(tmp_path))
    assert (tmp_path / "etc/passwd").read_bytes() == b"pwned"


@pytest.mark.parametrize(("name", "asked"), [("a/../../escaped", "a"), ("a/../b/x.obj", "a"), ("../escaped", ".."), ("/../escaped", "")])
def test_a_name_that_leaves_its_folder_downloads_nothing(bucket, tmp_path, name, asked):
    bucket.put("bkt", name, b"bad")
    bucket.put("bkt", "a/good.obj", b"good")
    with pytest.raises(StoreError, match="refusing a name that leaves its folder"):
        fetch_database("bkt", [asked], str(tmp_path / "cache"))
    assert not [path for path in tmp_path.rglob("*") if path.is_file() and path.parent.name != ".index"]


def test_format_filter(bucket, tmp_path):
    bucket.put("bkt", "a/model.obj", b"1")
    bucket.put("bkt", "a/model.fbx", b"2")
    fetch_database("bkt", ["a"], str(tmp_path), model_formats=["obj"])
    assert downloads(bucket) == ["a/model.obj"]


def test_no_annotations(bucket, tmp_path):
    bucket.put("bkt", "a/annotation.yaml", b"a: 1")
    bucket.put("bkt", "a/model.obj", b"1")
    fetch_database("bkt", ["a"], str(tmp_path), annotations=False)
    assert downloads(bucket) == ["a/model.obj"]


def test_skip_existing_with_same_content(bucket, tmp_path):
    bucket.put("bkt", "a/model.obj", b"12345")
    target = tmp_path / "a/model.obj"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"12345")
    fetch_database("bkt", ["a"], str(tmp_path))
    assert downloads(bucket) == []


def test_redownload_on_same_size_other_content(bucket, tmp_path):
    bucket.put("bkt", "a/model.obj", b"12345")
    target = tmp_path / "a/model.obj"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"54321")
    fetch_database("bkt", ["a"], str(tmp_path))
    assert target.read_bytes() == b"12345"


def test_redownload_on_size_mismatch(bucket, tmp_path):
    bucket.put("bkt", "a/model.obj", b"123456")
    target = tmp_path / "a/model.obj"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"12")
    fetch_database("bkt", ["a"], str(tmp_path))
    assert target.read_bytes() == b"123456"


def test_dedup_overlapping_paths(bucket, tmp_path):
    bucket.put("bkt", "a/b/model.obj", b"1")
    fetch_database("bkt", ["a", "a/b"], str(tmp_path))
    assert downloads(bucket) == ["a/b/model.obj"]


def test_missing_path_downloads_nothing(bucket, tmp_path):
    bucket.put("bkt", "a/model.obj", b"1")
    fetch_database("bkt", ["b"], str(tmp_path))
    assert downloads(bucket) == []


def test_download_error_propagates(bucket, tmp_path):
    bucket.put("bkt", "a/x.obj", b"1")
    bucket.put("bkt", "a/y.obj", b"22")
    bucket.failing.add("a/y.obj")
    with pytest.raises(StoreError, match="GET bkt/a/y.obj: 500 broken"):
        fetch_database("bkt", ["a"], str(tmp_path))


def test_unknown_source_raises(store, tmp_path):
    initialize(silent=True)
    with pytest.raises(StoreError):
        fetch_database("arena-models-prod-public", ["a"], str(tmp_path))


def test_object_listed_but_gone_from_the_store_is_skipped(bucket, tmp_path):
    bucket.put("bkt", "a/x.obj", b"1")
    bucket.put("bkt", "a/y.obj", b"22")
    Bucket("bkt").objects()
    del bucket.buckets["bkt"]["a/y.obj"]
    fetch_database("bkt", ["a"], str(tmp_path))
    assert (tmp_path / "a/x.obj").read_bytes() == b"1"
    assert not list((tmp_path / "a").glob("y.obj*"))


def test_a_folder_that_is_already_there_is_fetched_by_the_index_of_the_store(store, tmp_path):
    store.put("arena-public", "a/x.png", b"old")
    fetch_database("arena-public", ["a"], str(tmp_path))
    store.put("arena-public", "a/x.png", b"new")
    fetch_database("arena-public", ["a"], str(tmp_path))
    assert (tmp_path / "a/x.png").read_bytes() == b"new"


def test_new_folders_share_the_cached_index(store, tmp_path):
    for name in ("a", "b"):
        store.put("arena-public", f"{name}/x.png", b"1")
    fetch_database("arena-public", ["a"], str(tmp_path))
    fetch_database("arena-public", ["b"], str(tmp_path))
    assert len(store.seen("GET", "/arena-public/index.json")) == 1


@pytest.mark.parametrize("replacement", ["a/x.obj", "a/y.obj"])
def test_a_new_folder_that_changed_since_the_cached_index_is_fetched_whole(bucket, tmp_path, replacement):
    bucket.put("bkt", "a/x.obj", b"old")
    Bucket("bkt").objects()
    del bucket.buckets["bkt"]["a/x.obj"]
    for name in (replacement, "a/added.obj", "a/added.fbx"):
        bucket.put("bkt", name, b"new")
    fetch_database("bkt", ["a"], str(tmp_path), model_formats=["obj"])
    assert {path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.glob("a/*")} == {replacement: b"new", "a/added.obj": b"new"}


def test_a_folder_that_is_already_there_is_not_confirmed_without_the_store(store, tmp_path, monkeypatch):
    store.put("arena-public", "a/x.png", b"1")
    fetch_database("arena-public", ["a"], str(tmp_path))
    monkeypatch.setenv("ARENA_ASSETS_URL", "http://127.0.0.1:9")
    with pytest.raises(StoreError):
        fetch_database("arena-public", ["a"], str(tmp_path))
    assert (tmp_path / "a/x.png").read_bytes() == b"1"

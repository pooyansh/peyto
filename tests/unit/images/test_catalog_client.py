"""``CatalogClient.list_images``: follows the pages of ``GET /v1/model-images``."""

from __future__ import annotations

import pytest
from image_fakes import FakeCatalog

from peyto.images.api import CatalogClient


def _rows(n: int) -> list[dict[str, object]]:
    return [{"ref": f"r{i}", "plugin": "p", "retired_at": None} for i in range(n)]


def _client(catalog: FakeCatalog) -> CatalogClient:
    return CatalogClient("http://api", "k", transport=catalog.transport())


def test_list_images_collects_every_row_across_pages() -> None:
    catalog = FakeCatalog(_rows(5))
    catalog.page_size = 2

    assert [r["ref"] for r in _client(catalog).list_images()] == [f"r{i}" for i in range(5)]
    assert len(catalog.requests) == 3


def test_list_images_accepts_the_bare_list_of_an_unpaged_api() -> None:
    catalog = FakeCatalog(_rows(3))
    catalog.legacy_list = True

    assert len(_client(catalog).list_images()) == 3
    assert len(catalog.requests) == 1


@pytest.mark.parametrize("n", [0, 2])
def test_list_images_handles_empty_and_exactly_one_page(n: int) -> None:
    catalog = FakeCatalog(_rows(n))
    catalog.page_size = 2

    assert len(_client(catalog).list_images()) == n

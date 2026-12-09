"""Stage-02 smoke test on six known firms. Skipped when the raw SEC files are not on disk.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import pytest

from matk import config, io_sec

pytestmark = pytest.mark.skipif(not (config.RAW / "submissions").exists()
                                and not (config.RAW / "submissions.zip").exists(),
                                reason="raw SEC files not available")


@pytest.fixture(scope="module")
def smoke():
    (meta, fil, val), counts, snap = io_sec.run_extraction(io_sec.SecRaw(), config.SMOKE_CIKS, workers=2)
    return meta, fil, val, counts, snap


def test_universe(smoke):
    meta, *_ = smoke
    assert len(meta) == 6
    assert set(meta["entity_type"]) == {"operating"}


def test_tender_offer_sides(smoke):
    _, fil, *_ = smoke
    rows = fil[fil["accession"] == "0001193125-19-185659"].set_index("cik")
    assert rows.loc[1100412, "file_number"] == "005-60323"  # Array: subject company
    assert rows.loc[78003, "file_number"] == ""             # Pfizer: bidder


def test_apple_revenue(smoke):
    *_, val, _, _ = smoke
    r = val[val["accession"] == "0000320193-26-000026"].iloc[0]
    assert r["RevenueFromContractWithCustomerExcludingAssessedTax"] == 478_834_000_000
    assert str(r["period_end"].date()) == "2026-09-26"


def test_array_public_float(smoke):
    *_, val, _, _ = smoke
    r = val[(val["cik"] == 1100412) & (val["filing_date"] == "2018-08-14")].iloc[0]
    assert r["public_float"] == 2_621_849_216


def test_snapshot_date(smoke):
    *_, snap = smoke
    assert snap >= "2026-11-01"

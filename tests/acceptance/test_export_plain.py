"""
US-3 (export.feature) written as plain pytest, for comparison with Gherkin.

The Gherkin version can be read and agreed by a product owner; this one is
shorter and easier to debug, but only a developer can check it covers the
acceptance criteria. Both run against the real system.
"""
from tests.conftest import make_raw_df


def test_download_matches_the_screen(system):
    """AC-3.1, AC-3.2"""
    user = system.browser()
    content = make_raw_df(n=4, seed=4, missing=False).drop(columns=["num"]).to_csv(index=False)
    user.upload(content.encode())

    shown = {r["id"]: r["risk_level"] for r in user.results()}
    exported = user.export()

    assert len(exported) == 4                                          # AC-3.1
    assert {int(r["id"]): r["risk_level"] for r in exported} == shown  # AC-3.2

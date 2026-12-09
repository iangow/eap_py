from datetime import date
from unittest import TestCase
from unittest.mock import patch

import polars as pl
from polars.testing import assert_frame_equal

from eap_pl import build_bm, link_annual_crsp_compustat


class TestAnnualLinks(TestCase):
    def setUp(self):
        january = date(2001, 1, 1)
        june = date(2001, 6, 30)
        december = date(2001, 12, 31)
        self.securities = pl.DataFrame({"permno": [10, 11, 12, 30, 40, 50], "year": 2001})
        self.firms = pl.DataFrame({
            "gvkey": ["A", "B", "C", "D", "E", "F"],
            "datadate": [june, june, june, june, december, june],
            "cusip": ["000012101", "000010101", "000030101", None, None, "000050101"],
        })
        ccm = pl.DataFrame({
            "gvkey": ["A", "A", "D", "E", "Z"], "lpermno": [10, 11, 40, 40, 50],
            "linktype": ["LC", "LU", "LC", "LC", "LC"],
            "linkdt": [january, january, january, december, january],
            "linkenddt": [None, None, june, None, None],
        }, schema_overrides={"lpermno": pl.Int32})
        names = pl.DataFrame({
            "permno": [12, 10, 30, 50], "ncusip": ["00001210", "00001010", "00003010", "00005010"],
            "namedt": [january] * 4, "nameendt": [june] * 4,
        }, schema_overrides={"permno": pl.Int32})
        tables = {"ccmxpf_lnkhist": ccm.lazy(), "msenames": names.lazy()}
        self.loader = self.enterContext(patch(
            "eap_pl._linking.load_parquet", side_effect=lambda table, schema: tables[table],
        ))

    def matches(self, **options):
        rows = link_annual_crsp_compustat(self.securities, self.firms, **options)
        self.assertEqual(rows.select("permno", "year").n_unique(), rows.height)
        return {permno: (firm, source) for permno, _, firm, source in rows.iter_rows()}

    def test_links_follow_securities_frame_type(self):
        expected = link_annual_crsp_compustat(self.securities, self.firms).sort("permno")
        for securities in (self.securities, self.securities.lazy()):
            for firms in (self.firms, self.firms.lazy()):
                with self.subTest(securities=type(securities), firms=type(firms)):
                    result = link_annual_crsp_compustat(securities, firms)
                    self.assertIsInstance(result, type(securities))
                    assert_frame_equal(result.lazy().sort("permno").collect(), expected)

    def test_book_to_market_follows_sizes_frame_type(self):
        sizes = self.securities.select(
            pl.col("permno").cast(pl.Int32), month=pl.date(2001, 12, 1), cap=pl.lit(10.0),
        )
        funda = self.firms.with_columns(
            indfmt=pl.lit("INDL"), datafmt=pl.lit("STD"), consol=pl.lit("C"), popsrc=pl.lit("D"),
            seq=pl.lit(5.0), txdb=pl.lit(0), itcb=pl.lit(0),
            pstkrv=pl.lit(0), pstkl=pl.lit(0), pstk=pl.lit(0),
        )
        with patch("eap_pl._characteristics.load_parquet", return_value=funda.lazy()):
            eager = build_bm(sizes)
            lazy = build_bm(sizes.lazy())
        self.assertIsInstance(eager, pl.DataFrame)
        self.assertIsInstance(lazy, pl.LazyFrame)
        self.assertEqual(eager["bm"].unique().to_list(), [0.5])
        assert_frame_equal(eager.sort("permno", "month"), lazy.sort("permno", "month").collect())

    def test_fallback_direction_and_share_classes(self):
        matches = self.matches()
        self.assertEqual(matches[10], ("A", "ccm"))
        self.assertEqual(matches[12], ("A", "cusip"))
        self.assertEqual(matches[50], ("Z", "ccm"))  # CCM issuer has no accounts.
        by_firm = self.matches(cusip_fallback="unlinked_gvkeys")
        self.assertNotIn(10, by_firm)  # Unlinked firm B also claims security 10.
        self.assertNotIn(12, by_firm)  # Firm A already has a CCM match.
        self.assertEqual(by_firm[30], ("C", "cusip"))
        single = self.matches(one_security_per_firm=True)
        self.assertEqual(single[10], ("A", "ccm"))
        self.assertNotIn(11, single)
        self.assertNotIn(12, single)

    def test_ccm_date_and_ccm_only(self):
        self.firms = self.firms.drop("cusip")
        december = self.matches(cusip_fallback=None)
        self.assertEqual(december[40], ("E", "ccm"))
        fiscal = self.matches(ccm_date="fiscal_year_end", cusip_fallback=None)
        self.assertNotIn(40, fiscal)  # Both fiscal year-ends qualify for different issuers.
        self.assertNotIn(30, december)
        self.assertTrue(all(call.args[0] == "ccmxpf_lnkhist" for call in self.loader.call_args_list))

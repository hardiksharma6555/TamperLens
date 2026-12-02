"""Unit tests for DocumentConsistency.

Test vectors:
  * MRZ TD3: ICAO 9303 Part 4 sample (UTOPIA passport L898902C3)
  * MRZ TD1/TD2: ICAO 9303 Part 5/6 sample (ERIKSSON, ANNA MARIA)
  * Aadhaar: Verhoeff-valid numbers we generated against the standard table
  * PAN: Public sample format per Income Tax Dept guidance
Run from the repository root with: python -m bmvc_v4.tools.test_doc_consistency
"""

from __future__ import annotations
import unittest
from bmvc_v4.tools.doc_consistency import DocumentConsistency, verhoeff_validate, mrz_check_digit

# ---------------------------------------------------------------------------
# Canonical MRZ test vectors (verified to pass all check digits)
# ---------------------------------------------------------------------------
TD3_VALID = ("P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
             "L898902C36UTO7408122F1204159ZE184226B<<<<<10")
TD1_VALID = ("I<UTOD231458907<<<<<<<<<<<<<<<\n"
             "7408122F1204159UTO<<<<<<<<<<<6\n"
             "ERIKSSON<<ANNA<MARIA<<<<<<<<<<")
TD2_VALID = ("I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<\n"
             "D231458907UTO7408122F1204159<<<<<<<6")

# Known-valid Aadhaar test numbers (Verhoeff-correct, first digit >=2)
AADHAAR_VALID = [
    "234567890124",
    "345678901238",
    "456789012341",
    "567890123458",
    "678901234560",
    "789012345674",
    "999999999999",
]

# Known-valid PAN: format AAAAA9999A with 4th-char in entity set
PAN_VALID = [
    "ABCPA1234E",  # P = individual
    "ZZZCS9999Z",  # C = company
    "AAAHA0001A",  # H = HUF
    "MMMFA1111B",  # F = firm
    "QWERT5678X",  # T = trust (R is bad — replace)
]
# Fix: 4th char of QWERT is R (not in entity set). Replace with valid entity.
PAN_VALID[4] = "QWETT5678X"  # T

PAN_INVALID = [
    "ABCDE1234F",  # 4th char D not in entity
    "ABCPA12345",  # last must be letter
    "abcpa1234e",  # lowercase will be uppered — but test bad regex
    "ABCP12345E",  # only 4 letters
    "ABCPA1234EE",  # too long
    "",
]


class TestMRZ(unittest.TestCase):

    def setUp(self):
        self.dc = DocumentConsistency()

    def test_td3_icao_sample_valid(self):
        r = self.dc.check_mrz(TD3_VALID, 3)
        self.assertTrue(r["pass"], r)
        # All four sub-checks present and ok
        ok_fields = {c["field"] for c in r["details"]["checks"] if c["ok"]}
        self.assertEqual(
            ok_fields,
            {"doc_number", "dob", "expiry", "personal_number", "composite"})

    def test_td1_valid(self):
        r = self.dc.check_mrz(TD1_VALID, 1)
        self.assertTrue(r["pass"], r)

    def test_td2_valid(self):
        r = self.dc.check_mrz(TD2_VALID, 2)
        self.assertTrue(r["pass"], r)

    def test_td3_alt_valid(self):
        # Same line but verify mrz_check_digit primitive on each field
        l2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
        self.assertEqual(mrz_check_digit(l2[0:9]), 6)
        self.assertEqual(mrz_check_digit(l2[13:19]), 2)
        self.assertEqual(mrz_check_digit(l2[21:27]), 9)

    def test_td3_consistency_zero(self):
        composite_src = ("L898902C3" + "6" + "740812" + "2" + "120415" + "9" +
                         "ZE184226B<<<<<" + "1")
        self.assertEqual(mrz_check_digit(composite_src), 0)

    # --- invalid ---
    def test_td3_corrupted_doc_number(self):
        bad = TD3_VALID.replace("L898902C36", "L898902C37", 1)
        r = self.dc.check_mrz(bad, 3)
        self.assertFalse(r["pass"])

    def test_td3_corrupted_dob(self):
        bad = TD3_VALID.replace("7408122", "7408123", 1)
        r = self.dc.check_mrz(bad, 3)
        self.assertFalse(r["pass"])

    def test_td1_wrong_length(self):
        r = self.dc.check_mrz("SHORT\nLINE\n", 1)
        self.assertFalse(r["pass"])

    def test_td2_wrong_line_count(self):
        r = self.dc.check_mrz(TD2_VALID.split("\n")[0], 2)
        self.assertFalse(r["pass"])

    def test_unknown_td_type(self):
        r = self.dc.check_mrz(TD3_VALID, 7)
        self.assertFalse(r["pass"])

    def test_td3_nondigit_checkdigit(self):
        # Replace composite cd '0' with letter
        bad = TD3_VALID[:-1] + "X"
        r = self.dc.check_mrz(bad, 3)
        self.assertFalse(r["pass"])


class TestAadhaar(unittest.TestCase):

    def setUp(self):
        self.dc = DocumentConsistency()

    def test_valid_set(self):
        for n in AADHAAR_VALID:
            with self.subTest(n=n):
                r = self.dc.check_aadhaar(n)
                self.assertTrue(r["pass"], (n, r))

    def test_valid_with_spaces(self):
        r = self.dc.check_aadhaar("2345 6789 0124")
        self.assertTrue(r["pass"])

    def test_invalid_first_digit_zero(self):
        # zero leading digits forbidden
        r = self.dc.check_aadhaar("012345678912")
        self.assertFalse(r["pass"])

    def test_invalid_first_digit_one(self):
        r = self.dc.check_aadhaar("123456789012")
        self.assertFalse(r["pass"])

    def test_invalid_wrong_length(self):
        r = self.dc.check_aadhaar("23456789")
        self.assertFalse(r["pass"])

    def test_invalid_nondigit(self):
        r = self.dc.check_aadhaar("2345ABCD0124")
        self.assertFalse(r["pass"])

    def test_invalid_bad_checksum(self):
        # Flip last digit
        r = self.dc.check_aadhaar("234567890125")
        self.assertFalse(r["pass"])

    def test_invalid_swapped_digits(self):
        # Verhoeff catches adjacent transposition
        r = self.dc.check_aadhaar("234567809124")
        self.assertFalse(r["pass"])

    def test_verhoeff_primitive(self):
        self.assertTrue(verhoeff_validate("234567890124"))
        self.assertFalse(verhoeff_validate("234567890125"))


class TestPAN(unittest.TestCase):

    def setUp(self):
        self.dc = DocumentConsistency()

    def test_valid_set(self):
        for p in PAN_VALID:
            with self.subTest(p=p):
                r = self.dc.check_pan(p)
                self.assertTrue(r["pass"], (p, r))

    def test_individual_entity(self):
        r = self.dc.check_pan("ABCPA1234E")
        self.assertTrue(r["pass"])
        self.assertEqual(r["details"]["entity"], "P")

    def test_company_entity(self):
        r = self.dc.check_pan("XYZCA9999Z")
        self.assertTrue(r["pass"])
        self.assertEqual(r["details"]["entity"], "C")

    def test_lowercase_normalized(self):
        r = self.dc.check_pan("abcpa1234e")
        self.assertTrue(r["pass"])

    # --- invalid ---
    def test_invalid_entity_code(self):
        r = self.dc.check_pan("ABCDE1234F")  # D not in entity set
        self.assertFalse(r["pass"])

    def test_invalid_last_char_digit(self):
        r = self.dc.check_pan("ABCPA12345")
        self.assertFalse(r["pass"])

    def test_invalid_short(self):
        r = self.dc.check_pan("ABCP12345E")
        self.assertFalse(r["pass"])

    def test_invalid_too_long(self):
        r = self.dc.check_pan("ABCPA1234EE")
        self.assertFalse(r["pass"])

    def test_invalid_empty(self):
        r = self.dc.check_pan("")
        self.assertFalse(r["pass"])

    def test_invalid_digits_in_letters(self):
        r = self.dc.check_pan("ABC1A1234E")
        self.assertFalse(r["pass"])


class TestDL(unittest.TestCase):

    def setUp(self):
        self.dc = DocumentConsistency()

    # --- valid ---
    def test_valid_california(self):
        r = self.dc.check_dl("A1234567", state_hint="CA")
        self.assertTrue(r["pass"], r)

    def test_valid_texas(self):
        r = self.dc.check_dl("12345678", state_hint="TX")
        self.assertTrue(r["pass"])

    def test_valid_uk(self):
        # UK DVLA format: 5 letters + 6 digits + 2 letters + 3 alnum
        r = self.dc.check_dl("MORGA657054SM9IJ", state_hint="UK")
        self.assertTrue(r["pass"], r)

    def test_valid_india(self):
        r = self.dc.check_dl("DL0120150123456", state_hint="IN")
        self.assertTrue(r["pass"], r)

    def test_valid_france(self):
        r = self.dc.check_dl("123456789012", state_hint="FR")
        self.assertTrue(r["pass"])

    def test_valid_germany(self):
        r = self.dc.check_dl("B072RRE2I51", state_hint="DE")
        self.assertTrue(r["pass"])

    def test_valid_no_hint_matches_any(self):
        # Looks like a CA license
        r = self.dc.check_dl("B1234567")
        self.assertTrue(r["pass"])

    # --- invalid ---
    def test_invalid_california_format(self):
        r = self.dc.check_dl("12345678", state_hint="CA")
        self.assertFalse(r["pass"])

    def test_invalid_uk_too_short(self):
        r = self.dc.check_dl("MORGA657054", state_hint="UK")
        self.assertFalse(r["pass"])

    def test_invalid_india_format(self):
        r = self.dc.check_dl("XX99ABCDEFG", state_hint="IN")
        self.assertFalse(r["pass"])

    def test_invalid_france_letters(self):
        r = self.dc.check_dl("12345ABCD012", state_hint="FR")
        self.assertFalse(r["pass"])

    def test_invalid_empty(self):
        r = self.dc.check_dl("")
        self.assertFalse(r["pass"])

    def test_invalid_garbage_no_hint(self):
        # Permissive fallback still rejects punctuation
        r = self.dc.check_dl("!!@@##$$")
        self.assertFalse(r["pass"])


class TestAutoCheck(unittest.TestCase):

    def setUp(self):
        self.dc = DocumentConsistency()

    def test_route_pan(self):
        r = self.dc.auto_check("pan_number", "ABCPA1234E")
        self.assertTrue(r["pass"])
        self.assertEqual(r["rule_id"], "PAN.REGEX+ENTITY")

    def test_route_aadhaar(self):
        r = self.dc.auto_check("aadhaar_number", "234567890124")
        self.assertTrue(r["pass"])

    def test_route_uid_alias(self):
        r = self.dc.auto_check("uid", "234567890124")
        self.assertTrue(r["pass"])

    def test_route_mrz_td3(self):
        r = self.dc.auto_check("mrz", TD3_VALID, doc_hint={"td_type": 3})
        self.assertTrue(r["pass"])

    def test_route_dl(self):
        r = self.dc.auto_check("dl_number",
                               "A1234567",
                               doc_hint={"state": "CA"})
        self.assertTrue(r["pass"])

    def test_route_license_alias(self):
        r = self.dc.auto_check("driver_license",
                               "12345678",
                               doc_hint={"state": "TX"})
        self.assertTrue(r["pass"])

    def test_route_unknown_field(self):
        r = self.dc.auto_check("favorite_color", "blue")
        self.assertFalse(r["pass"])
        self.assertEqual(r["rule_id"], "AUTO.NO_ROUTE")


if __name__ == "__main__":
    unittest.main(verbosity=2)

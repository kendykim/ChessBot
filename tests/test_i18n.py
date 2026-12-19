import unittest

from bot.i18n import TRANSLATIONS, translate


class TranslationTests(unittest.TestCase):
    def test_vietnamese_and_english_have_the_same_translation_keys(self):
        self.assertEqual(set(TRANSLATIONS["vi"]), set(TRANSLATIONS["en"]))

    def test_engine_selector_is_fully_translated(self):
        self.assertEqual(translate("vi", "engine_selector_label"), "Engine đang dùng:")
        self.assertEqual(translate("en", "engine_selector_label"), "Active engine:")
        self.assertEqual(translate("en", "engine_maia_name"), "Maia Chess")
        self.assertEqual(translate("en", "engine_lc0_name"), "Lc0")


if __name__ == "__main__":
    unittest.main()

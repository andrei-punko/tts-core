import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tts_core.text.normalize import normalize_text_for_tts  # noqa: E402
from tts_core.text.numbers import normalize_numbers  # noqa: E402
from tts_core.text.silero import (  # noqa: E402
    CHUNK_GAP_MS,
    MAX_TTS_CHUNK_CHARS,
    fix_overrides,
    normalize_for_silero,
    split_for_tts,
)


class PronunciationTests(unittest.TestCase):
    def test_keeps_greetings(self):
        self.assertEqual(normalize_text_for_tts("Добрый день!"), "Добрый день!")
        self.assertEqual(
            normalize_text_for_tts("Всего хорошего, до новых встреч!"),
            "Всего хорошего, до новых встреч!",
        )

    def test_applies_pronunciation_dictionary(self):
        out = normalize_text_for_tts("Работаем по TDD: тесты, стек, хэш-таблица, подстрока, Two Sum, Easy, LeetCode.")
        for expected in ("ти ди ди", "тэсты", "стэк", "хэштаблица", "подстрокА", "ту сам", "Изи", "Литкод"):
            self.assertIn(expected, out)

    def test_solution_and_difficulty(self):
        self.assertEqual(normalize_text_for_tts("В классе Solution", "qwen-clone"), "В классе солЮшн")
        self.assertEqual(
            normalize_text_for_tts("Сложность — Easy, Medium, Hard", "qwen-clone"),
            "Сложность — Изи, Медиум, Хард",
        )

    def test_stress_for_obrabotali_vysota_forms_and_sweepline(self):
        self.assertEqual(
            normalize_text_for_tts(
                "Когда мы обработали все события, в дереве высот лежат высоты всех зданий.", "qwen-clone"
            ),
            "Когда мы обрабОтали всЕ события, в дереве высот лежат высОты всех зданий.",
        )
        self.assertEqual(
            normalize_text_for_tts("одинаковые высоты у соседних зданий", "qwen-clone"),
            "одинаковые высОты у соседних зданий",
        )
        self.assertEqual(
            normalize_text_for_tts("повторяющиеся высоты и активные высоты", "qwen-clone"),
            "повторяющиеся высОты и активные высОты",
        )
        self.assertEqual(
            normalize_text_for_tts("несколько зданий одной высоты", "qwen-clone"),
            "несколько зданий одной высотЫ",
        )
        self.assertEqual(
            normalize_text_for_tts("здания одинаковой высоты", "qwen-clone"),
            "здания одинаковой высотЫ",
        )
        self.assertEqual(
            normalize_text_for_tts("до оставшейся высоты", "qwen-clone"),
            "до оставшейся высотЫ",
        )
        self.assertEqual(
            normalize_text_for_tts("удаление высоты и счётчик высоты", "qwen-clone"),
            "удаление высотЫ и счётчик высотЫ",
        )
        self.assertEqual(
            normalize_text_for_tts("высота, высоте, высоту, высотой, высотами, высотах", "qwen-clone"),
            "высотА, высотЕ, высотУ, высотОй, высОтами, высОтах",
        )
        self.assertEqual(
            normalize_text_for_tts("Заводим дерево активных высот", "qwen-clone"),
            "Заводим дерево активных высот",
        )
        self.assertEqual(
            normalize_text_for_tts("идея: sweepline по событиям", "qwen-clone"),
            "идея: свИплайн по событиям",
        )

    def test_move_zeroes_and_vse_nuli(self):
        self.assertEqual(
            normalize_text_for_tts("задачу Move Zeroes и все нули", "qwen-clone"),
            "задачу Мув зИроус и всЕ нулИ",
        )

    def test_engine_layers_differ(self):
        self.assertEqual(normalize_text_for_tts("HashMap", "qwen-clone"), "хэшмАпа")
        self.assertEqual(normalize_text_for_tts("хэш-мапу", "qwen-clone"), "хэшмАпу")
        self.assertEqual(normalize_text_for_tts("тесты", "qwen-clone"), "тэсты")
        self.assertEqual(normalize_text_for_tts("протестировать", "qwen-clone"), "протестировать")
        self.assertEqual(normalize_text_for_tts("стек", "qwen-clone"), "стэк")
        self.assertEqual(normalize_text_for_tts("подстрока", "qwen-clone"), "подстрокА")

        self.assertEqual(normalize_text_for_tts("HashMap", "silero"), "хэш-мапа")
        self.assertEqual(normalize_text_for_tts("хэш-мапу", "silero"), "хэш-мапу")
        self.assertEqual(normalize_text_for_tts("тесты", "silero"), "тесты")
        self.assertEqual(normalize_text_for_tts("протестировать", "silero"), "протестировать")
        self.assertEqual(normalize_text_for_tts("стек", "silero"), "стек")
        self.assertEqual(normalize_text_for_tts("подстрока", "silero"), "подстрока")
        self.assertEqual(normalize_text_for_tts("TypeScript", "silero"), "Тайпскрипт")
        self.assertEqual(
            normalize_text_for_tts("UnsupportedOperationException", "silero"), "о неподдерживаемой операции"
        )
        self.assertEqual(normalize_text_for_tts("около 3", "silero"), "около трёх")
        self.assertEqual(normalize_text_for_tts("таргет и таргета", "silero"), "таргет и таргета")
        self.assertEqual(normalize_text_for_tts("таргет и таргета", "qwen-clone"), "таргет и таргета")

    def test_oblique_nol(self):
        out = normalize_text_for_tts("работает на нуле, равен нулю, с нуля, нули, нулей, нулям, нулями, нулях")
        for part in ("на нулЕ", "равен нулЮ", "с нулЯ", "нулИ", "нулЕй", "нулЯм", "нулЯми", "нулЯх"):
            self.assertIn(part, out)

    def test_linked_list_cycle_review(self):
        self.assertEqual(
            normalize_text_for_tts("время — о от эн, память — о от одного", "qwen-clone"),
            "время — О от эн, память — О от одного",
        )
        self.assertEqual(
            normalize_text_for_tts("fast проходит все узлы", "qwen-clone"),
            "fast проходит всЕ узлЫ",
        )
        self.assertEqual(
            normalize_text_for_tts("Все 9 тестов падают", "qwen-clone"),
            "ВсЕ девять тэстов падают",
        )
        self.assertEqual(normalize_text_for_tts("всё готово", "qwen-clone"), "всё готово")
        self.assertEqual(
            normalize_text_for_tts("возвращает булево значение", "qwen-clone"),
            "возвращает бУлево значение",
        )
        self.assertEqual(
            normalize_text_for_tts("к среднему узлу длинного списка", "qwen-clone"),
            "к среднему узлУ длинного списка",
        )
        self.assertEqual(
            normalize_text_for_tts("идет к узлу 1, был в узле 2, узлы и узлов", "qwen-clone"),
            "идет к узлУ один, был в узлЕ два, узлЫ и узлОв",
        )
        self.assertEqual(
            normalize_text_for_tts("ожидаем true, иначе false", "qwen-clone"),
            "ожидаем тру, иначе фолс",
        )
        self.assertEqual(
            normalize_text_for_tts("ожидаем true, иначе false", "silero"),
            "ожидаем тру, иначе фолс",
        )
        self.assertEqual(
            normalize_text_for_tts("задачу Linked List Cycle", "qwen-clone"),
            "задачу ЛИнкед Лист САйкл",
        )

    def test_qwen_clone_and_custom_share_text(self):
        text = "Работаем по TDD: тесты, стек, хэш-таблица, подстрока, Two Sum, Easy, LeetCode. 9 тестов."
        self.assertEqual(normalize_text_for_tts(text, "qwen-clone"), normalize_text_for_tts(text, "qwen-custom"))


class NumberTests(unittest.TestCase):
    def test_normalize_numbers_grammar(self):
        cases = {
            "из 1000 элементов": "из тысячи элементов",
            "из 10000 элементов": "из десяти тысяч элементов",
            "около 3": "около трёх",
            "около 2": "около двух",
            "около 50": "около пятидесяти",
            "равен 13": "равен тринадцати",
            "равен 20": "равен двадцати",
            "равен 21": "равен двадцати одному",
            "равно 3": "равно трём",
            "равен 9": "равен девяти",
            "равен 0": "равен нулЮ",
            "на 9 тестах": "на девяти тестах",
            "на 21 тесте": "на двадцати одном тесте",
            "в 2 примерах": "в двух примерах",
            "в 200 строках": "в двухстах строках",
            "на 2 строки": "на два строки",
            "2": "два",
            "1000000": "один миллион",
            "2500": "две тысячи пятьсот",
            "2000000": "два миллиона",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_numbers(text), expected)

    def test_numbers_in_normalized_text(self):
        self.assertEqual(
            normalize_text_for_tts("зелёная фаза на 9 тестах", "qwen-clone"),
            "зелёная фаза на девяти тэстах",
        )
        self.assertEqual(
            normalize_text_for_tts("зелёная фаза на 9 тестах", "silero"),
            "зелёная фаза на девяти тестах",
        )


class SileroTextTests(unittest.TestCase):
    def test_normalize_for_silero(self):
        self.assertEqual(normalize_for_silero("Two Sum 6"), "Ту Сам шесть")
        self.assertEqual(normalize_for_silero("HashMap"), "хэш-мапу")
        self.assertEqual(normalize_for_silero("тесты"), "тэсты")
        self.assertEqual(normalize_for_silero("протестировать"), "протестировать")
        self.assertEqual(normalize_for_silero("стек"), "стэк")
        self.assertEqual(normalize_for_silero("хэш-таблица"), "хэштаблица")
        self.assertEqual(normalize_for_silero("индекс"), "индэкс")
        self.assertEqual(normalize_for_silero("около 3"), "около трёх")
        self.assertEqual(normalize_for_silero("из 1000 элементов"), "из тысячи элементов")
        self.assertEqual(normalize_for_silero("равен 21"), "равен двадцати одному")
        self.assertEqual(normalize_for_silero("на 9 тестах"), "на девяти тэстах")
        self.assertEqual(normalize_for_silero("a b i j"), "а бэ ай джей")

    def test_fix_overrides(self):
        self.assertEqual(fix_overrides("+уже готово"), "уж+е готово")
        self.assertEqual(fix_overrides("Уже готово"), "Уж+е готово")
        self.assertEqual(fix_overrides("т+эсты"), "т+эсты")
        self.assertEqual(fix_overrides("+Индэкс"), "+Индэкс")
        self.assertEqual(fix_overrides("хэштаблица"), "хэштабл+ица")
        self.assertEqual(fix_overrides("+Айланд Периметер"), "+Айланд Пер+иметер")
        self.assertEqual(fix_overrides("Изи"), "+Изи")
        self.assertEqual(fix_overrides("Мув зИроус"), "Мув з+ироус")
        self.assertEqual(fix_overrides("все нули"), "вс+е нул+и")
        self.assertEqual(fix_overrides("небуквенных"), "неб+уквенных")

    def test_split_for_tts(self):
        self.assertEqual(split_for_tts(""), [""])
        self.assertEqual(split_for_tts("  Один.   Два!  "), ["Один. Два!"])
        long_text = ". ".join(["а" * 70] * 3) + "."
        chunks = split_for_tts(long_text)
        self.assertEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), MAX_TTS_CHUNK_CHARS)
        ref = ("Один, два, три. " * 40).strip()
        chunks = split_for_tts(ref)
        self.assertTrue(chunks)
        self.assertEqual(" ".join(chunks).split(), ref.split())
        for chunk in chunks:
            self.assertLessEqual(len(chunk), MAX_TTS_CHUNK_CHARS)
        self.assertEqual(CHUNK_GAP_MS, 55)


if __name__ == "__main__":
    unittest.main()

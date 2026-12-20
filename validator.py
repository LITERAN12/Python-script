import csv
import json
import re
from collections import defaultdict

REQUIRED_SECTIONS = [
    ("definition", r"1\.\s*Строгое определение"),
    ("formal", r"2\.\s*(?:Математическая запись или синтаксис|Математическая запись|Синтаксис)"),
    ("properties", r"3\.\s*Ключевые свойства(?:\s+и\s+теоремы)?"),
    ("example", r"4\.\s*Краткий пример"),
    ("errors", r"5\.\s*Типичные ошибки"),
]


def extract_sections(text: str) -> dict:
    """Извлекает разделы 1–5, проверяет их порядок и непустое содержание."""
    matches = []
    for name, pattern in REQUIRED_SECTIONS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            matches.append((name, match.start(), match.end()))

    positions = [m[1] for m in matches]
    in_order = positions == sorted(positions)

    sorted_matches = sorted(matches, key=lambda x: x[1])
    contents = {}
    for i, (name, start, end) in enumerate(sorted_matches):
        next_start = sorted_matches[i + 1][1] if i + 1 < len(sorted_matches) else len(text)
        body = text[end:next_start].strip()
        contents[name] = body

    return {
        "found_names": [m[0] for m in sorted_matches],
        "in_order": in_order,
        "contents": contents,
    }


def evaluate_summary(text: str, min_words: int = 250, max_words: int = 350, min_section_words: int = 10) -> dict:
    """Проверяет структуру, порядок разделов, непустоту, объем и лексическое разнообразие."""
    words = re.findall(r"\b[а-яА-ЯёЁa-zA-Z0-9_-]+\b", text)
    word_count = len(words)
    unique_words = len(set(w.lower() for w in words))
    lexical_diversity = round(unique_words / word_count, 3) if word_count > 0 else 0.0

    sec_info = extract_sections(text)
    non_empty_sections = []
    empty_sections = []
    for name, body in sec_info["contents"].items():
        body_words = re.findall(r"\b[а-яА-ЯёЁa-zA-Z0-9_-]+\b", body)
        if len(body_words) >= min_section_words:
            non_empty_sections.append(name)
        else:
            empty_sections.append(name)

    found_count = len(non_empty_sections)
    order_penalty = 0.0 if sec_info["in_order"] else 0.5
    raw_struct_score = (found_count / len(REQUIRED_SECTIONS)) * 2.0
    structure_score = round(max(0.0, raw_struct_score - order_penalty), 2)

    length_ok = min_words <= word_count <= max_words
    length_score = 2.0 if length_ok else (1.0 if abs(word_count - 300) <= 100 else 0.0)

    return {
        "word_count": word_count,
        "lexical_diversity": lexical_diversity,
        "sections_found": f"{len(sec_info['found_names'])}/{len(REQUIRED_SECTIONS)}",
        "non_empty_sections": f"{found_count}/{len(REQUIRED_SECTIONS)}",
        "empty_sections": empty_sections,
        "in_order": sec_info["in_order"],
        "structure_score": structure_score,
        "length_score": length_score,
    }


def load_results(filepath: str) -> list[dict]:
    """Загружает протокол эксперимента из JSON или CSV."""
    if filepath.endswith(".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            for key in ("word_count", "k1_struct", "k2_facts", "k3_terms", "k4_length", "k5_format", "total_score"):
                if key in r and r[key] != "":
                    r[key] = float(r[key])
            rows.append(r)
    return rows


def compute_total_score(row: dict) -> float:
    """Вычисляет общий балл Q = К1 + К2 + К3 + К4 + К5."""
    return round(
        float(row["k1_struct"])
        + float(row["k2_facts"])
        + float(row["k3_terms"])
        + float(row["k4_length"])
        + float(row["k5_format"]),
        2,
    )


def compare_models(results: list[dict]) -> dict:
    """Агрегирует средние баллы Q, К1 и % попадания в объем 250–350 слов по парам (модель, промпт)."""
    summary = defaultdict(lambda: {"q": [], "k1": [], "in_range": []})
    for item in results:
        score = item.get("total_score", compute_total_score(item))
        k1 = float(item["k1_struct"])
        k4 = float(item["k4_length"])
        key = (item["model"], item["prompt_type"])
        summary[key]["q"].append(score)
        summary[key]["k1"].append(k1)
        summary[key]["in_range"].append(1.0 if k4 == 2.0 else 0.0)

    out = {}
    for key, vals in summary.items():
        n = len(vals["q"])
        out[key] = {
            "avg_q": round(sum(vals["q"]) / n, 2),
            "avg_k1": round(sum(vals["k1"]) / n, 2),
            "pct_in_range": round(100.0 * sum(vals["in_range"]) / n, 1),
        }
    return out


def format_comparison_table(results: list[dict]) -> str:
    """Формирует текстовую сравнительную таблицу аналогично таблице 2."""
    agg = compare_models(results)
    prompts = sorted({item["prompt_type"] for item in results})
    lines = [
        "Промпт | DeepSeek (Q) | DeepSeek (K1) | YandexGPT (Q) | YandexGPT (K1) | В объеме 250-350 (%)"
    ]
    lines.append("-" * 92)
    for p in prompts:
        ds = agg.get(("DeepSeek-V3.2", p), {"avg_q": 0.0, "avg_k1": 0.0, "pct_in_range": 0.0})
        yg = agg.get(("YandexGPT 5.1 Pro", p), {"avg_q": 0.0, "avg_k1": 0.0, "pct_in_range": 0.0})
        pct_both = round((ds["pct_in_range"] + yg["pct_in_range"]) / 2.0, 1)
        lines.append(
            f"{p:<6} | {ds['avg_q']:>12.2f} | {ds['avg_k1']:>13.2f} | "
            f"{yg['avg_q']:>13.2f} | {yg['avg_k1']:>14.2f} | {pct_both:>19.1f}%"
        )
    return "\n".join(lines)


def run_unit_tests():
    """Базовые тесты на корректный, пустой и нарушенный по порядку ответы."""
    valid_text = """
1. Строгое определение
Пределом числовой последовательности называется такое действительное число A, что для любого сколь угодно малого положительного числа эпсилон найдется номер N, начиная с которого все члены последовательности отличаются от числа A меньше чем на эпсилон.
2. Математическая запись
Запись lim (n -> inf) x_n = A означает, что для любого eps > 0 существует N(eps) такое, что при n > N выполняется неравенство |x_n - A| < eps. Геометрически это окрестность точки A.
3. Ключевые свойства и теоремы
Сходящаяся последовательность имеет единственный предел и является ограниченной. Выполняются арифметические свойства предела суммы, произведения и частного, а также теорема о трех последовательностях.
4. Краткий пример
Для последовательности x_n = 2 + 1/n при стремлении n к бесконечности дробь 1/n стремится к нулю, следовательно, предел равен 2. При eps = 0.01 достаточно выбрать N = 100.
5. Типичные ошибки
Ошибочно считать, что всякая ограниченная последовательность сходится. Например, последовательность x_n = (-1)^n ограничена, но не имеет конечного предела.
"""
    empty_headers = """
1. Строгое определение
2. Математическая запись
3. Ключевые свойства
4. Краткий пример
5. Типичные ошибки
"""
    wrong_order = """
2. Математическая запись
Текст про математическую запись и формулы с достаточным количеством слов для проверки порядка.
1. Строгое определение
Текст про строгое определение предела последовательности с достаточным количеством слов для проверки.
3. Ключевые свойства
Текст про основные свойства и теоремы о пределах с достаточным количеством слов.
4. Краткий пример
Текст примера вычисления предела простой последовательности с достаточным числом слов.
5. Типичные ошибки
Текст разбора типичных ошибок студентов при работе с пределами последовательностей.
"""
    r_valid = evaluate_summary(valid_text)
    r_empty = evaluate_summary(empty_headers)
    r_order = evaluate_summary(wrong_order)
    assert r_empty["structure_score"] == 0.0, "Пустые заголовки не должны получать балл!"
    assert r_order["in_order"] is False, "Нарушенный порядок разделов должен фиксироваться!"
    print("Тест 1 (корректный):", r_valid)
    print("Тест 2 (пустые заголовки):", r_empty)
    print("Тест 3 (нарушен порядок):", r_order)


if __name__ == "__main__":
    run_unit_tests()
    try:
        rows = load_results("results.csv")
        print(f"\nЗагружено записей из results.csv: {len(rows)}")
        print(format_comparison_table(rows))
    except FileNotFoundError:
        pass

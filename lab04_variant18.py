"""Лабораторная работа 4. Семантическое сходство. Вариант 18 — Спортзал."""

import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


def cosine_similarity(a, b):
    """Вычисляет косинусное сходство двух векторов."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Векторы должны иметь одинаковую размерность")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Косинусное сходство не определено для нулевого вектора")

    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_distance(a, b):
    """Косинусное расстояние: 1 - косинусное сходство."""
    return 1.0 - cosine_similarity(a, b)


def embed(client, model, texts):
    """Получает эмбеддинги текстов одним API-запросом и возвращает их по порядку."""
    response = client.embeddings.create(
        model=model,
        input=texts,
    )

    # Поле index указывает исходное положение текста в запросе.
    data = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in data]


def save_vectors(filename, texts, vectors):
    """Сохраняет тексты и соответствующие им векторы в JSON."""
    records = [
        {"text": text, "embedding": np.asarray(vector, dtype=float).tolist()}
        for text, vector in zip(texts, vectors)
    ]

    with open(filename, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)


def print_vector_info(text, vector):
    """Выводит текст, размерность, первые три координаты и норму вектора."""
    vector = np.asarray(vector, dtype=float)
    print(f"\nТекст: {text}")
    print(f"Размерность вектора: {len(vector)}")
    print(f"Первые 3 координаты: {vector[:3].tolist()}")
    print(f"Норма вектора: {np.linalg.norm(vector):.6f}")


# ========================= Задание 1 =========================
# Вариант 18: спортзал. Векторы заданы в условии.

vectors_task1 = [
    np.array([1, -1, 0], dtype=float),
    np.array([2, -2, 0], dtype=float),
    np.array([0, -1, -1], dtype=float),
]

texts_task1 = ["Вектор 1", "Вектор 2", "Вектор 3"]
save_vectors("task1_vectors.json", texts_task1, vectors_task1)

print("ЗАДАНИЕ 1")
for i, vector in enumerate(vectors_task1, start=1):
    print(f"Норма вектора {i}: {np.linalg.norm(vector):.6f}")

cosine_similarities = [
    cosine_similarity(vectors_task1[0], vectors_task1[1]),
    cosine_similarity(vectors_task1[0], vectors_task1[2]),
]
cosine_distances = [1.0 - value for value in cosine_similarities]
euclidean_distances = [
    float(np.linalg.norm(vectors_task1[0] - vectors_task1[1])),
    float(np.linalg.norm(vectors_task1[0] - vectors_task1[2])),
]

print(f"Косинусное сходство вектора 1 с вектором 2: {cosine_similarities[0]:.3f}")
print(f"Косинусное сходство вектора 1 с вектором 3: {cosine_similarities[1]:.3f}")
print(f"Косинусное расстояние до вектора 2: {cosine_distances[0]:.3f}")
print(f"Косинусное расстояние до вектора 3: {cosine_distances[1]:.3f}")
print(f"Евклидово расстояние до вектора 2: {euclidean_distances[0]:.3f}")
print(f"Евклидово расстояние до вектора 3: {euclidean_distances[1]:.3f}")

closest_cosine = 2 if cosine_distances[0] < cosine_distances[1] else 3
print(f"Ближе по косинусному расстоянию: вектор {closest_cosine}")

min_euclidean = min(euclidean_distances)
closest_euclidean = [
    number
    for number, distance in zip((2, 3), euclidean_distances)
    if np.isclose(distance, min_euclidean)
]
print(
    "Ближе по евклидову расстоянию: векторы "
    + " и ".join(map(str, closest_euclidean))
)

# Ответы на вопросы задания 1:
# 1. По косинусному расстоянию вектор 2 ближе к вектору 1.
# 2. По евклидову расстоянию векторы 2 и 3 равноудалены от вектора 1.
# 3. Косинусное расстояние учитывает направление векторов, а евклидово —
#    расстояние между их концами в пространстве.


# ========================= Настройка API =========================

load_dotenv()
API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

if not API_KEY or not BASE_URL or not EMBEDDING_MODEL:
    raise ValueError(
        "Проверьте .env: должны быть заданы LLM_API_KEY, "
        "LLM_BASE_URL и EMBEDDING_MODEL"
    )

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ========================= Задание 2 =========================
# Получаем эмбеддинги трёх фраз одним вызовом API.

texts_task2 = [
    "Зал закрыт по понедельникам",
    "В понедельник спортзал не работает",
    "Зал открыт по понедельникам",
]

vectors_task2 = embed(client, EMBEDDING_MODEL, texts_task2)
save_vectors("task2_vectors.json", texts_task2, vectors_task2)

print("\nЗАДАНИЕ 2")
for text, vector in zip(texts_task2, vectors_task2):
    print_vector_info(text, vector)

# Ответы на вопросы задания 2:
# Размерность эмбеддинга и его координаты выводятся программой выше.
# Норма вектора показывает его длину в векторном пространстве.


# ========================= Задание 3 =========================
# Используем уже полученные в задании 2 векторы; повторно API не вызываем.

print("\nЗАДАНИЕ 3")
reference_vector = vectors_task2[0]

for i in range(1, len(texts_task2)):
    similarity = cosine_similarity(reference_vector, vectors_task2[i])
    distance = cosine_distance(reference_vector, vectors_task2[i])
    print(f"Сравнение фразы 1 с фразой {i + 1}:")
    print(f"  Косинусное сходство: {similarity:.6f}")
    print(f"  Косинусное расстояние: {distance:.6f}")

# Ответы на вопросы задания 3:
# Фраза 2 по смыслу близка к фразе 1, но модель показала
# большее сходство с противоположным утверждением — фразой 3.
# Сходство с фразой 2: 0.750806.
# Сходство с фразой 3: 0.896141.
# Это показывает, что эмбеддинги не всегда корректно учитывают отрицание.


# ========================= Задание 4 =========================
# Сравниваем запрос с тремя текстами. Эмбеддинги получаем одним API-вызовом.

query_task4 = "Как записаться на тренировку в спортзале?"
texts_task4 = [
    "Откройте приложение спортзала, выберите тренировку и подходящее время. "
    "После нажатия кнопки записи занятие появится в вашем расписании. "
    "Перед подтверждением проверьте дату и наличие свободных мест. "
    "Если не получится прийти, отмените запись в приложении.",
    "Тренировкой модели называют процесс изменения её параметров на примерах "
    "данных. Это вычислительный процесс, а не запись человека на занятие "
    "в спортзале. Во время обучения качество модели проверяют на отдельных "
    "примерах. Полученные оценки помогают понять, как она работает "
    "с новыми данными.",
    "В библиотеке организовали полку новых поступлений. Посетители могут "
    "найти там недавно полученные книги. Книги на полке регулярно обновляют. "
    "Каждую из них можно найти в каталоге по названию или автору.",
]

all_texts_task4 = [query_task4] + texts_task4
all_vectors_task4 = embed(client, EMBEDDING_MODEL, all_texts_task4)
query_vector = all_vectors_task4[0]
text_vectors_task4 = all_vectors_task4[1:]

save_vectors("task4_vectors.json", all_texts_task4, all_vectors_task4)

results_task4 = []
for number, (text, vector) in enumerate(zip(texts_task4, text_vectors_task4), start=1):
    similarity = cosine_similarity(query_vector, vector)
    distance = cosine_distance(query_vector, vector)
    results_task4.append(
        {
            "number": number,
            "text": text,
            "similarity": similarity,
            "distance": distance,
        }
    )

results_task4.sort(key=lambda result: result["similarity"], reverse=True)

print("\nЗАДАНИЕ 4")
for rank, result in enumerate(results_task4, start=1):
    print(f"\nМесто {rank}: текст {result['number']}")
    print(f"Косинусное сходство: {result['similarity']:.6f}")
    print(f"Косинусное расстояние: {result['distance']:.6f}")
    print(f"Текст: {result['text']}")

# Ответ на вопрос задания 4:
# Предполагается, что текст 1 окажется наиболее близким к запросу:
# он описывает запись на тренировку через приложение спортзала.
# Окончательный вывод сделайте по фактическому ранжированию выше.


# ========================= Дополнительное задание 1 =========================
# Поиск возможных дубликатов вопросов.
# Сначала определяем, какие вопросы могут требовать одного и того же ответа,
# затем сравниваем их эмбеддинги с эмбеддингом исходного вопроса.

questions_extra = [
    "Как вернуть билет?",
    "Можно ли сдать купленный билет?",
    "Когда вернут деньги за сданный билет?",
]

question_vectors_extra = embed(client, EMBEDDING_MODEL, questions_extra)
save_vectors(
    "extra1_question_vectors.json",
    questions_extra,
    question_vectors_extra,
)

print("\nДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 1: ПОИСК ПОХОЖИХ ВОПРОСОВ")
for question, vector in zip(questions_extra[1:], question_vectors_extra[1:]):
    similarity = cosine_similarity(question_vectors_extra[0], vector)
    distance = cosine_distance(question_vectors_extra[0], vector)
    print(f"Косинусное сходство: {similarity:.6f}")
    print(f"Косинусное расстояние: {distance:.6f}")
    print(f"Вопрос: {question}\n")

# Предполагаемый смысловой вывод:
# вопросы «Как вернуть билет?» и «Можно ли сдать купленный билет?»
# могут иметь один и тот же ответ. Вопрос о сроках возврата денег требует
# отдельной информации, поэтому его нельзя автоматически считать дубликатом,
# даже если модель покажет высокое сходство.


# ========================= Дополнительное задание 2 =========================
# Поиск товара по описанию потребности.
# Сначала применяем обязательные фильтры (тип, город, самовывоз),
# и только затем ранжируем оставшиеся товары по семантическому сходству.

query_extra = "Нужны гантели для домашних тренировок с самовывозом в Ростове"
records_extra = [
    (
        "Набор разборных гантелей для домашних тренировок",
        "товар",
        "Ростов-на-Дону",
        True,
    ),
    (
        "Гантели для силовых тренировок с регулируемым весом",
        "товар",
        "Ростов-на-Дону",
        True,
    ),
    (
        "Набор разборных гантелей для домашних тренировок",
        "товар",
        "Краснодар",
        True,
    ),
    (
        "Как подобрать гантели для домашних тренировок",
        "статья",
        None,
        False,
    ),
]

filtered_records_extra = [
    record
    for record in records_extra
    if record[1] == "товар"
    and record[2] == "Ростов-на-Дону"
    and record[3]
]

print("\nДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 2: ПОИСК ТОВАРА")
if filtered_records_extra:
    descriptions_extra = [record[0] for record in filtered_records_extra]
    texts_extra = [query_extra] + descriptions_extra
    vectors_extra = embed(client, EMBEDDING_MODEL, texts_extra)
    query_vector_extra = vectors_extra[0]
    product_vectors_extra = vectors_extra[1:]

    save_vectors("extra2_product_vectors.json", texts_extra, vectors_extra)

    product_results_extra = []
    for description, vector in zip(descriptions_extra, product_vectors_extra):
        similarity = cosine_similarity(query_vector_extra, vector)
        product_results_extra.append((similarity, description))

    product_results_extra.sort(key=lambda item: item[0], reverse=True)
    for similarity, description in product_results_extra:
        print(f"Сходство: {similarity:.6f} | {description}")
else:
    print("Подходящих товаров нет")

# Фильтрация выполняется до сравнения эмбеддингов: статья не является товаром,
# а товар из другого города не подходит под условие самовывоза в Ростове.


# ========================= Мини-проверка =========================

# 1. При неизменных настройках модели и токенизатора длина входа в токенах
#    может измениться при передаче другого текста. Размер словаря и размерность
#    эмбеддинга от конкретного текста не меняются.
#
# 2. Косинусное расстояние равно 1 - сходство:
#    для сходства 0.7 расстояние равно 0.3;
#    для сходства 0.4 расстояние равно 0.6.
#    Ближе первая пара, потому что её косинусное расстояние меньше.
#
# 3. Сортировка response.data по полю index сохраняет соответствие между
#    исходным текстом и его эмбеддингом. Без этого можно сравнить запрос
#    не с тем фрагментом или вывести неверный результат для текста.
#
# 4. Ниже добавляем английский перевод к примеру с кошкой и выводим его
#    положение относительно двух русских формулировок.

texts_check4 = [
    "Кошка спит на диване.",
    "На софе дремлет кот.",
    "Кошка не спит на диване.",
    "The cat is sleeping on the sofa.",
]
vectors_check4 = embed(client, EMBEDDING_MODEL, texts_check4)
save_vectors("mini_check_cat_vectors.json", texts_check4, vectors_check4)

cat_results_check4 = [
    (cosine_similarity(vectors_check4[0], vector), text)
    for text, vector in zip(texts_check4[1:], vectors_check4[1:])
]
cat_results_check4.sort(key=lambda item: item[0], reverse=True)

print("\nМИНИ-ПРОВЕРКА 4: СРАВНЕНИЕ РУССКИХ И АНГЛИЙСКОЙ ФРАЗ")
for similarity, text in cat_results_check4:
    print(f"{similarity:.6f} | {text}")

# 5. Да, близкие векторы могут представлять тексты, требующие разных ответов.
#    Например, «Кошка спит на диване» и «Кошка не спит на диване» отличаются
#    отрицанием. Поэтому высокая близость эмбеддингов сама по себе не доказывает,
#    что на эти тексты нужно дать одинаковый ответ.
#
# 6. В учебном примере евклидово расстояние ставит ближе вектор c,
#    а косинусное сходство — вектор a: евклидова мера учитывает и длину,
#    и направление, а косинусная — только угол между векторами.
#    После нормировки всех векторов до единичной длины порядок совпадёт,
#    поскольку для единичных векторов d_E^2 = 2 * (1 - cosine_similarity).

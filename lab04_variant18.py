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
# По фактическим значениям косинусного сходства фраза 3 оказалась
# ближе к фразе 1 (0.896141), чем фраза 2 (0.750806).
# Однако по смыслу фраза 2 ближе к фразе 1, поскольку обе сообщают,
# что спортзал не работает по понедельникам.
# Этот результат показывает, что эмбеддинги не всегда корректно
# учитывают отрицание и противоположный смысл фраз.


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

import pandas as pd
import matplotlib.pyplot as plt
import os

data = {
    "text": [
        "Отличный сервис, всё работает быстро и без сбоев",
        "Ужасное приложение, постоянно зависает и вылетает",
        "Поддержка ответила быстро, проблему решили за час",
        "Не рекомендую, потратил деньги зря",
        "Функционал удобный, интерфейс приятный, всё нравится",
        "Дизайн хороший, но тормозит на старом телефоне",
        "Полное разочарование, ничего не работает как надо",
        "Лучшее обновление за год, спасибо разработчикам",
        "Всё супер, приложение стало заметно быстрее",
        "Служба поддержки на высоте, отвечает за пять минут",
    ]
}
df = pd.DataFrame(data)
print("Задание 1: DataFrame с отзывами")
print(df)

labels = [1, 0, 1, 0, 1, 1, 0, 1, 1, 1]
df["label"] = labels
print("\nЗадание 2: Ручная разметка")
print(df[["text", "label"]])

df["text_length"] = df["text"].str.len()
print("\nЗадание 3: Длина текста")
print(df[["text", "text_length"]])

df["word_count"] = df["text"].str.split().str.len()
print("\nЗадание 4: Количество слов")
print(df[["text", "text_length", "word_count"]])

print("\nЗадание 5: Баланс классов")
balance = df["label"].value_counts()
print(balance)
total = len(df)
print(f"Позитивных: {int((df['label'] == 1).sum())} из {total} ({(df['label'] == 1).mean() * 100:.1f}%)")
print(f"Негативных: {int((df['label'] == 0).sum())} из {total} ({(df['label'] == 0).mean() * 100:.1f}%)")

print("\nЗадание 6: Итоговый датасет для ИИ")
final = df[["text_length", "word_count", "label"]].copy()
final.to_csv("labeled_dataset.csv", index=False, encoding="utf-8-sig")
print(final.head(10))

df["has_exclamation"] = df["text"].str.contains("!").astype(int)
print("\nЗадание 7 (бонус): Признак наличия восклицательного знака")
print(df[["text", "has_exclamation"]])

print("\nЗадание 8 (бонус): График классов")
os.makedirs("images", exist_ok=True)
balance.plot(kind="bar", color=["#4C72B0", "#C44E52"])
plt.title("Баланс классов")
plt.xlabel("Метка")
plt.ylabel("Количество отзывов")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("images/classes.png", dpi=150)
print("График сохранен в images/classes.png")
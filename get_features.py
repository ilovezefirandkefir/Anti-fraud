"""Russian speech features. A phrase is counted once per category and position."""
import re
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[а-яa-z0-9]+")
PATTERNS = {
    "authority": r"мвд|полиц.*|следоват.*|центробанк.*|прокуратур.*|безопасност.*|фсб|ведомств.*|правоохранител.*|управлени.*|госуслуг.*",
    "operation": r"операци.*|транзакц.*|перевод.*|перевест.*|списан.*|списать|заявк.*|сняти.*|получател.*|реквизит.*",
    "secret": r"код(?:а|ом|у|ы|ов)?|кодово.*|парол.*|смс|sms|cvv|cvc|пин|логин.*",
    "request": r"назов.*|продикт.*|сообщит.*|укажит.*|подтвер.*|отмен.*|введит.*|установит.*|скачайт.*",
    "danger": r"мошен.*|подозрит.*|несанкцион.*|заблок.*|взлом.*|уголовн.*|хищен.*|утечк.*|доверенност.*",
    "urgency": r"срочн.*|незамедлит.*|немедлен.*|иначе|быстрее",
    "repayment": r"задолж.*|просроч.*|погаш.*|должник.*|взыск.*|оплат.*|договор.*|коллектор.*",
    "account": r"банк.*|сбербанк.*|счет(?:а|у|ом|ов|ах)?|карт(?:а|ы|ой|е|у)?|кредит.*",
}
RULES = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}
PAIRS = [
    ("secret", "request"), ("authority", "danger"), ("operation", "request"),
    ("operation", "danger"), ("account", "repayment"), ("urgency", "request"),
]


def normalize(text):
    return " ".join(TOKEN.findall(text.lower().replace("ё", "е")))


def signals(text):
    words = normalize(text).split()
    hits = {key: [] for key in RULES}
    for position, word in enumerate(words):
        for key, rule in RULES.items():
            if rule.fullmatch(word):
                hits[key].append(position)
    counts = Counter({key: len(indices) for key, indices in hits.items()})
    for left, right in PAIRS:
        # Count each left-hand marker once within a distance of 12 words.
        counts[f"{left}+{right}"] = sum(
            any(abs(i - j) <= 12 for j in hits[right]) for i in hits[left]
        )
    return counts


def numeric_features(texts):
    rows = []
    for text in texts:
        words = normalize(text).split()
        size = max(len(words), 1)
        counts = signals(text)
        rows.append([np.log1p(size), len(set(words)) / size,
                     sum(map(len, words)) / size,
                     *np.log1p(list(counts.values()))])
    return np.asarray(rows)

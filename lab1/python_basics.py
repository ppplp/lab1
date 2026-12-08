from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    text = data.value
    return sum(char.lower() in "aeiou" for char in text)


def has_unique_characters(data: TextInput) -> bool:
    text = data.value
    return len(text) == len(set(text))


def count_one_bits(data: PositiveIntegerInput) -> int:
    number = data.value
    return number.bit_count()


def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    steps = 0
    while number >= 10:
        product = 1
        for digit in str(number):
            product *= int(digit)
        number = product
        steps += 1
    return steps


def mse(data: VectorPairInput) -> float:
    predicted, expected = data.predicted, data.expected
    if len(predicted) != len(expected):
        raise ValueError("Векторы должны иметь одинаковую длину")
    if len(predicted) == 0:
        raise ValueError("Векторы не должны быть пустыми")
    return sum((a - b) ** 2 for a, b in zip(predicted, expected)) / len(predicted)


def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    if number < 1:
        raise ValueError("Число должно быть положительным")
    if number == 1:
        return ""

    factors = []
    divisor = 2
    while divisor * divisor <= number:
        power = 0
        while number % divisor == 0:
            number //= divisor
            power += 1
        if power:
            factors.append(f"({divisor}**{power})" if power > 1 else f"({divisor})")
        divisor = 3 if divisor == 2 else divisor + 2

    if number > 1:
        factors.append(f"({number})")
    return "".join(factors)


def pyramid(data: PositiveIntegerInput) -> int | str:
    cube_count = data.value
    total = 0
    level = 0
    while total < cube_count:
        level += 1
        total += level * level
    return level if total == cube_count else "It is impossible"


def is_balanced_number(data: PositiveIntegerInput) -> bool:
    number = str(data.value)
    middle = len(number) // 2
    if len(number) % 2:
        left, right = number[:middle], number[middle + 1:]
    else:
        left, right = number[:middle - 1], number[middle + 1:]
    return sum(map(int, left)) == sum(map(int, right))

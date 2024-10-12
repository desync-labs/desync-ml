import math

def is_valid_number(num):
    return isinstance(num, (int, float)) and not math.isnan(num)
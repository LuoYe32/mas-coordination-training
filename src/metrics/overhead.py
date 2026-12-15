def overhead(step):
    counts = [step[key] for key in ('input_tokens', 'output_tokens', 'search_calls')]
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError('Invalid overhead')
    return counts[0] + counts[1], counts[2]

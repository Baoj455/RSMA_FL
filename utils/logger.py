from tqdm import tqdm
from time import time
from termcolor import colored

def elapsed(func, *args, **kwargs):
    start = time()
    result = func(*args, **kwargs)
    elapsed = time() - start
    tqdm.write(
        colored(f'{f"[{func.__name__}]":>24s}', 'cyan', attrs=['bold']) +
        colored(' completed in ', 'white') +
        colored(f'{elapsed:.2f}s', 'green', attrs=['bold'])
    )
    return result
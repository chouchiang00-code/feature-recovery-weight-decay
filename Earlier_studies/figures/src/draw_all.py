"""Render the sixteen figures using the archived plotting tables and expanded checks."""
from importlib import import_module

if __name__ == '__main__':
    for group in ('fig', 'bench'):
        for n in range(1, 7):
            import_module(group+str(n)).draw()
    import_module('supplement').draw()

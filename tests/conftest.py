"""Pytest fixtures and global setup for ACM-SNN tests.

Без этого файла тесты, использующие matplotlib, открывают GUI-окно через
`plt.show()` и блокируют прогон до закрытия (особенно болезненно в CI и
на машинах без переменной MPLBACKEND=Agg).

Использование `matplotlib.use("Agg", force=True)` до первого импорта
matplotlib.pyplot гарантирует, что графики строятся в неинтерактивный
backend, и `plt.show()` становится no-op.
"""
import matplotlib

matplotlib.use("Agg", force=True)

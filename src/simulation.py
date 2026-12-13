import numpy as np


def parabola(
    x: np.typing.ArrayLike, a: float = 0, b: float = 0, c: float = 0
) -> np.ndarray:
    x = np.asarray(x)
    return a * x**2 + b * x + c


def cobweb_path(populations: np.typing.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(populations)
    x = np.repeat(p, 2)[:-1]
    y = np.concatenate([[0], np.repeat(p[1:], 2)])
    return x, y


def logistic_simulation(
    alpha1: float, alpha2: float, ngens: int, x0: float
) -> np.ndarray:
    """Iterate the logistic map for `ngens` generations from `x0`."""
    output = np.zeros(ngens)
    output[0] = x0
    for n in range(ngens - 1):
        output[n + 1] = parabola(output[n], -alpha2, alpha1)
    return output


def pred_prey_simulation(
    *,
    a1: float,
    a2: float,
    b: float,
    c: float,
    d: float,
    ngens: int,
    x0: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Iterate a predator-prey simulation for `ngens` generations from `x0`."""
    prey = np.zeros(ngens)
    pred = np.zeros(ngens)
    prey[0], pred[0] = x0

    for n in range(ngens - 1):
        x, y = prey[n], pred[n]
        prey[n + 1] = a1 * x - a2 * x**2 - b * x * y
        pred[n + 1] = -c * y + d * x * y
    return prey, pred

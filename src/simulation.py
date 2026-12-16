import numpy as np


def cobweb_path(populations: np.typing.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(populations)
    x = np.repeat(p, 2)[:-1]
    y = np.concatenate([[0], np.repeat(p[1:], 2)])
    return x, y


def logistic_map(
    x: np.typing.ArrayLike, alpha1: np.typing.ArrayLike, alpha2: np.typing.ArrayLike
) -> np.ndarray:
    """One step of the logistic map: alpha1*x - alpha2*x**2."""
    x, alpha1, alpha2 = (np.asarray(v) for v in (x, alpha1, alpha2))
    return alpha1 * x - alpha2 * x**2


def logistic_simulation(
    alpha1: np.typing.ArrayLike,
    alpha2: np.typing.ArrayLike,
    ngens: int,
    x0: np.typing.ArrayLike,
) -> np.ndarray:
    """Iterate the logistic map for `ngens` generations from `x0`.

    Scalar alphas give shape (ngens,).

    Arrays of alphas are run together, giving shape (ngens, len(alpha1)).
    Row n is generation n for every alpha
    """
    a1, a2 = np.broadcast_arrays(np.asarray(alpha1), np.asarray(alpha2))
    output = np.empty((ngens, *a1.shape))
    output[0] = x0
    for n in range(ngens - 1):
        output[n + 1] = logistic_map(output[n], a1, a2)
    return output


def settled_populations(
    alpha1: np.typing.ArrayLike,
    alpha2: np.typing.ArrayLike,
    ngens: int,
    nkeep: int,
    x0: np.typing.ArrayLike,
) -> np.ndarray:
    """The last `nkeep` of `ngens` generations.

    Arrays of alphas give shape (nkeep, len(alpha1)).
    """
    return logistic_simulation(alpha1, alpha2, ngens, x0)[-nkeep:]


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

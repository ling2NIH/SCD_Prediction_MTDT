"""Seeded dropout draws shared by the mortality and trajectory bands."""
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from time import monotonic

import numpy as np
import paddle


# The sampling model changes its dropout settings. Concurrent graph callbacks
# must share completed draws and cannot change that model while it is sampling.
_sampling_lock = Lock()
_draw_cache = OrderedDict()


def dropout_draws(model, x, mask, count, probability, scope, progress):
    key = None
    if scope and x.shape[0] == 1:
        fingerprint = sha256(x.numpy().tobytes() + mask.numpy().tobytes()).digest()
        key = (scope, model, fingerprint, count, probability)
    with _sampling_lock:
        if key in _draw_cache:
            _draw_cache.move_to_end(key)
            return _draw_cache[key]

        layers = [(layer, layer.p) for layer in model.sublayers() if isinstance(layer, paddle.nn.Dropout)]
        old_probability, was_training = model.keep_prob, model.training
        started = monotonic()
        progress.update(current=0, total=count, running=True, eta='', label='Mortality and trajectories')
        try:
            paddle.seed(42)
            model.train()
            for layer, _ in layers:
                layer.p = probability
            model.keep_prob = probability
            predictions, coefficients = [], []
            with paddle.no_grad():
                # All dropout is downstream of this deterministic encoder.
                features = model.encode_features(x, mask)
                for i in range(1, count + 1):
                    risk, coeff = model.forward_encoded(features)
                    predictions.append(risk[:, 0, :].numpy())
                    coefficients.append(paddle.stack(coeff, axis=1).numpy())
                    if i % 10 == 0:
                        remaining = (count - i) * (monotonic() - started) / i
                        progress.update(current=i, eta=f'{remaining:.1f}s')
        finally:
            for layer, previous in layers:
                layer.p = previous
            model.keep_prob = old_probability
            if was_training:
                model.train()
            else:
                model.eval()
            progress.update(running=False, eta='', label='')
        mortality = np.cumsum(np.stack(predictions), axis=-1)
        mortality[..., -1] = 1
        result = mortality, np.stack(coefficients)
        if key is not None:
            _draw_cache[key] = result
            if len(_draw_cache) > 8:
                _draw_cache.popitem(last=False)
        return result

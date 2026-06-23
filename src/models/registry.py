_MODELS = {}


def register_model(name: str):
    def decorator(cls):
        if name in _MODELS:
            raise ValueError(f"Model '{name}' is already registered!")
        _MODELS[name] = cls
        return cls

    return decorator


def build_model(cfg):
    """
    Factory function to instantiate the correct model based on the config.
    """
    model_name = getattr(cfg.model, "name", None)

    if not model_name:
        raise ValueError(
            "Model name must be specified in the config (e.g., cfg.model.name = 'qpu_v1')"
        )

    if model_name not in _MODELS:
        raise KeyError(
            f"Model '{model_name}' not found. Available models: {list(_MODELS.keys())}"
        )

    model_cls = _MODELS[model_name]
    return model_cls(cfg)

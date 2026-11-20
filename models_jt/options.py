def require_options(cfg, defaults):
    for key, value in cfg.items():
        if key not in defaults or value != defaults[key]:
            raise ValueError(f'Unsupported FCOS option {key}={value!r}')
